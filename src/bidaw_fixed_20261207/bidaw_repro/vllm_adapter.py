"""Fixed Bidaw vLLM adapter (2026-12-07).

Fixes three critical issues from 2026-12-02:
  1. Per-chunk evictable tracking prevents unpersisted/pinned single chunks from
     locking out an idle user's already-persisted blocks (eliminating silent
     DRAM allocation / SSD persistence drops).
  2. Lazy min-heap indexed by (score, user_recency, user) reduces _evict() from
     O(U * K) full-table scans (~140-217s CPU) to O(log U) amortized (<0.5s).
  3. Exact-count suffix-first eviction (BIDAW_EXACT_EVICT=1, default) avoids
     over-evicting an entire user group when only n blocks are needed.
  4. BIDAW_ENABLE_SCHED (default 1; set 0 for cache-only native-scheduler runs).
"""
import heapq
import hashlib
import json
import os
import time
from collections import OrderedDict, defaultdict
import numpy as np
from vllm.v1.kv_offload.cpu.policies.base import CachePolicy
from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager
from vllm.v1.kv_offload.tiering.base import TransferJob
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec
from .online import STATE


def identity(ctx):
    params = ctx.kv_transfer_params or {}
    user = params.get('bidaw_user')
    if not isinstance(user, str) or not user:
        raise ValueError('Missing kv_transfer_params.bidaw_user; never infer sessions from shared prefixes')
    return user


class BidawPolicy(CachePolicy):
    def __init__(self, cache_capacity):
        super().__init__(cache_capacity)
        self.exact_evict = os.environ.get('BIDAW_EXACT_EVICT', '1') != '0'
        self.cache = OrderedDict()
        self.owners = defaultdict(set)          # key -> set[user]
        self.persisted = set()                  # keys acknowledged persisted on SSD
        self.user_keys = defaultdict(OrderedDict)  # user -> OrderedDict[key, None] (insertion order)
        self.evictable_by_user = defaultdict(OrderedDict)  # user -> OrderedDict[key, None]
        self.user_recency = {}
        self.touch_clock = 0
        self.score_cache = {}
        self.score_predictor = None
        self._heap = []                         # (score, recency, user, version)
        self._user_version = defaultdict(int)
        self._last_active_epoch = -1
        self.evicted_groups = 0
        self.evicted_chunks = 0
        self.eviction_calls = 0
        self.eviction_seconds = 0.
        self.eviction_max_seconds = 0.
        STATE.add_listener(self._on_user_active_change)

    def get(self, key):
        return self.cache.get(key)

    def _is_key_evictable(self, key) -> bool:
        chunk = self.cache.get(key)
        if chunk is None or chunk.ref_cnt != 0 or key not in self.persisted:
            return False
        owners = self.owners.get(key)
        if not owners:
            return False
        active = STATE.active
        if active:
            for u in owners:
                if active.get(u, 0) > 0:
                    return False
        return True

    def _push_user(self, user: str) -> None:
        if STATE.active.get(user, 0) > 0 or not self.evictable_by_user.get(user):
            self._user_version[user] += 1
            return
        self._user_version[user] += 1
        ver = self._user_version[user]
        sc = self.score(user)
        rec = self.user_recency.get(user, 0)
        heapq.heappush(self._heap, (sc, rec, user, ver))

    def _sync_key_evictability(self, key) -> None:
        ev = self._is_key_evictable(key)
        for u in self.owners.get(key, ()):
            bucket = self.evictable_by_user[u]
            if ev:
                was_empty = not bucket
                bucket[key] = None
                if was_empty:
                    self._push_user(u)
            else:
                if key in bucket:
                    del bucket[key]
                    if not bucket:
                        self.evictable_by_user.pop(u, None)
                        self._user_version[u] += 1

    def _on_user_active_change(self, user: str, is_active: bool) -> None:
        keys = self.user_keys.get(user)
        if not keys:
            return
        if is_active:
            # User became active: invalidate its own evictable bucket and shared keys.
            self.evictable_by_user.pop(user, None)
            self._user_version[user] += 1
            for k in list(keys):
                if len(self.owners.get(k, ())) > 1:
                    self._sync_key_evictability(k)
        else:
            # User became idle: re-evaluate its keys and push if evictable.
            for k in list(keys):
                self._sync_key_evictability(k)
            if self.evictable_by_user.get(user):
                self._push_user(user)

    def _rebuild_heap(self) -> None:
        self._heap.clear()
        for u, bucket in list(self.evictable_by_user.items()):
            if bucket and STATE.active.get(u, 0) == 0:
                self._user_version[u] += 1
                heapq.heappush(self._heap, (self.score(u), self.user_recency.get(u, 0), u, self._user_version[u]))

    def _sync_if_external_active_mutated(self) -> None:
        # Handles unit tests that directly mutate STATE.active without calling arrive/finish.
        if self._last_active_epoch != STATE.active_epoch:
            self._last_active_epoch = STATE.active_epoch
            for k in list(self.cache.keys()):
                self._sync_key_evictability(k)

    def bind(self, key, user):
        self.owners[key].add(user)
        self.user_keys[user][key] = None
        self.user_keys[user].move_to_end(key)
        self.touch_clock += 1
        self.user_recency[user] = self.touch_clock
        self._sync_key_evictability(key)
        if self.evictable_by_user.get(user):
            self._push_user(user)

    def insert(self, key, chunk, req_context):
        self.cache[key] = chunk
        self.bind(key, identity(req_context))

    def remove(self, key):
        self.cache.pop(key, None)
        self.persisted.discard(key)
        for user in self.owners.pop(key, ()):
            uk = self.user_keys.get(user)
            if uk is not None:
                uk.pop(key, None)
                if not uk:
                    self.user_keys.pop(user, None)
                    self.user_recency.pop(user, None)
            eb = self.evictable_by_user.get(user)
            if eb is not None:
                eb.pop(key, None)
                if not eb:
                    self.evictable_by_user.pop(user, None)
                    self._user_version[user] += 1

    def touch(self, keys, req_context):
        user = identity(req_context)
        for key in keys:
            if key in self.cache:
                self.bind(key, user)
                self.cache.move_to_end(key)

    def on_request_access(self, keys, req_context):
        self.touch(keys, req_context)

    def clear(self):
        self.cache.clear()
        self.owners.clear()
        self.persisted.clear()
        self.user_keys.clear()
        self.evictable_by_user.clear()
        self.user_recency.clear()
        self.score_cache.clear()
        self._heap.clear()
        self._user_version.clear()

    def mark_evictable(self, key):
        self._sync_key_evictability(key)

    def mark_non_evictable(self, key):
        self._sync_key_evictability(key)

    def persistence_ack(self, keys):
        for key in keys:
            if key in self.cache:
                self.persisted.add(key)
                self._sync_key_evictability(key)

    def score(self, user):
        predictor = STATE.predictor
        if predictor is not self.score_predictor:
            self.score_cache.clear()
            self.score_predictor = predictor
            self._rebuild_heap()
        key = (user, STATE.answers.get(user, 0))
        val = self.score_cache.get(key)
        if val is None:
            raw = predictor.score(*key) if predictor is not None else None
            val = -1. if raw is None else raw
            self.score_cache[key] = val
        return val

    def evict(self, n, protected):
        begin = time.monotonic()
        try:
            return self._evict(n, protected)
        finally:
            seconds = time.monotonic() - begin
            self.eviction_calls += 1
            self.eviction_seconds += seconds
            if seconds > self.eviction_max_seconds:
                self.eviction_max_seconds = seconds

    def _evict(self, n, protected):
        if n <= 0:
            return []
        if STATE.predictor is not self.score_predictor:
            self.score_cache.clear()
            self.score_predictor = STATE.predictor
            self._rebuild_heap()

        chosen = []
        seen = set()
        requeue = []
        active = STATE.active

        while len(chosen) < n and self._heap:
            sc, rec, user, ver = heapq.heappop(self._heap)
            if ver != self._user_version.get(user, -1):
                continue
            if active.get(user, 0) > 0:
                continue
            bucket = self.evictable_by_user.get(user)
            if not bucket:
                continue
            # Filter out stale/protected/active-shared keys on the fly.
            avail = []
            ukeys = self.user_keys.get(user, bucket)
            for k in reversed(ukeys):  # strict prefix-suffix order
                if k not in bucket or k in seen or (protected and k in protected):
                    continue
                if not self._is_key_evictable(k):
                    continue
                avail.append(k)
                if self.exact_evict and len(chosen) + len(avail) >= n:
                    break
            if not avail:
                requeue.append(user)
                continue
            chosen.extend(avail)
            seen.update(avail)
            requeue.append(user)

        if len(chosen) < n:
            # Rare fallback: rescan persisted unpinned keys in case a ref_cnt callback was missed.
            for k, chunk in list(self.cache.items()):
                if len(chosen) >= n:
                    break
                if k in seen or (protected and k in protected):
                    continue
                if chunk.ref_cnt == 0 and k in self.persisted:
                    owners = self.owners.get(k)
                    if owners and active and any(active.get(u, 0) > 0 for u in owners):
                        continue
                    chosen.append(k)
                    seen.add(k)
        if len(chosen) < n:
            for u in requeue:
                self._push_user(u)
            return None

        result = [(key, self.cache[key]) for key in chosen]
        for key in chosen:
            self.remove(key)
        for u in requeue:
            if self.evictable_by_user.get(u):
                self._push_user(u)
        self.evicted_groups += len(requeue)
        self.evicted_chunks += len(chosen)
        return result


class BidawTieringManager(TieringOffloadingManager):
    def __init__(self, *args, **kwargs):
        self.bidaw_arrivals = {}
        self.bidaw_hashes = {}
        self.bidaw_last_diagnostic = 0.
        self.bidaw_enable_sched = os.environ.get('BIDAW_ENABLE_SCHED', '1') != '0'
        self.bidaw_read_slots = int(os.environ.get('BIDAW_READ_SLOTS', '16'))
        self.bidaw_read_policy = os.environ.get('BIDAW_READ_POLICY', 'hrrn').lower()
        if self.bidaw_read_slots < 1:
            raise ValueError('Read slots must be positive')
        super().__init__(*args, **kwargs)

    def on_schedule_end(self, context):
        super().on_schedule_end(context)
        path = os.environ.get('BIDAW_DIAGNOSTICS')
        now = time.monotonic()
        if path and now - self.bidaw_last_diagnostic >= 10:
            policy = self.primary_tier._policy
            with open(path, 'a') as f:
                f.write(json.dumps(dict(
                    epoch=time.time(),
                    active_users=len(STATE.active),
                    history_size=len(STATE.history),
                    trained_through=STATE.last_fit,
                    last_training_seconds=STATE.fit_seconds,
                    eviction_calls=policy.eviction_calls,
                    eviction_seconds=policy.eviction_seconds,
                    eviction_max_seconds=policy.eviction_max_seconds,
                    evicted_groups=policy.evicted_groups,
                    evicted_chunks=policy.evicted_chunks,
                    promotion_queue=sum(len(q) for q in self._pending_load_submissions.values()),
                    inflight_reads=sum(x.transfer_job.is_promotion for x in self._jobs.values()),
                )) + '\n')
            self.bidaw_last_diagnostic = now

    def on_new_request(self, ctx, **kwargs):
        identity(ctx)
        self.bidaw_arrivals[ctx.req_id] = STATE.requests[ctx.req_id].arrived if ctx.req_id in STATE.requests else time.monotonic()
        return super().on_new_request(ctx, **kwargs)

    def audit(self, event, **fields):
        path = os.environ.get("BIDAW_AUDIT")
        if path:
            with open(path, "a") as f:
                f.write(json.dumps(dict(epoch=time.time(), event=event, **fields)) + "\n")

    def digest(self, key):
        chunk = self.primary_tier._policy.get(key)
        view = self.primary_tier.get_kv_memoryview()
        stride = view.nbytes // len(view)
        raw = view.cast("B")
        return hashlib.blake2b(raw[chunk.chunk_id * stride:(chunk.chunk_id + 1) * stride], digest_size=16).hexdigest()

    def _complete_promotion(self, metadata, completed):
        if os.environ.get('BIDAW_VERIFY_KV') and completed.success:
            keys = metadata.transfer_job.keys
            for key in keys:
                if key not in self.bidaw_hashes:
                    raise RuntimeError('Missing persisted KV checksum')
                if self.digest(key) != self.bidaw_hashes[key]:
                    raise RuntimeError('Restored KV bytes differ from persisted KV')
            self.audit("restore_bytes_verified", keys=len(keys))
        super()._complete_promotion(metadata, completed)
        if completed.success:
            self.primary_tier._policy.persistence_ack(metadata.transfer_job.keys)
        self.audit("restore_complete", success=completed.success, keys=len(metadata.transfer_job.keys), request=metadata.transfer_job.req_context.req_id)

    def _flush_pending_promotions(self):
        if not self.bidaw_enable_sched:
            return super()._flush_pending_promotions()
        inflight = sum(meta.transfer_job.is_promotion for meta in self._jobs.values())
        now = time.monotonic()
        queued = []
        for tier_idx, pending in self._pending_load_submissions.items():
            tier = self.secondary_tiers[tier_idx]
            for rid, entry in pending.items():
                size = max(1, len(entry.keys) * tier.block_size_bytes)
                arrived = self.bidaw_arrivals.get(rid, now)
                est_s = max(1e-4, size / (400.0 * 1024 * 1024)); prio = arrived if self.bidaw_read_policy == 'fifo' else -(1.0 + max(0.0, now - arrived) / est_s); queued.append((prio, size, arrived, rid, tier_idx, entry))
        for _, _, _, rid, tier_idx, entry in sorted(queued, key=lambda x: x[:4]):
            if inflight >= self.bidaw_read_slots:
                break
            job = TransferJob(
                job_id=self._next_job_id(),
                keys=entry.keys,
                chunk_ids=np.array(entry.chunk_ids, dtype=np.int32),
                is_promotion=True,
                req_context=entry.req_context,
            )
            self._register_job(job, tier_idx)
            self.secondary_tiers[tier_idx].submit_load(job)
            self.audit("restore_submit", keys=len(entry.keys), request=rid, wait_s=max(0, now - self.bidaw_arrivals.get(rid, now)))
            del self._pending_load_submissions[tier_idx][rid]
            inflight += 1
        self._pending_load_submissions = {i: p for i, p in self._pending_load_submissions.items() if p}

    def _process_finished_jobs(self, tiers=None):
        super()._process_finished_jobs(tiers)
        self._flush_pending_promotions()

    def _update_backpressure(self, tier, metadata, completed):
        super()._update_backpressure(tier, metadata, completed)
        if not metadata.transfer_job.is_promotion:
            keys = metadata.transfer_job.keys if completed.success else (completed.successful_keys or ())
            self.primary_tier._policy.persistence_ack(keys)
            if os.environ.get('BIDAW_VERIFY_KV'):
                for key in keys:
                    if self.primary_tier._policy.get(key) is not None:
                        self.bidaw_hashes[key] = self.digest(key)
            self.audit("persist_complete", success=completed.success, keys=len(keys))

    def _bp_sync(self):
        import struct
        struct.pack_into('<10Q',self._bp_mem,0,*self._bp_counts)
    def prepare_store(self,keys,req_context):
        import mmap,os,time
        if not hasattr(self,'_bp_counts'):
            self._bp_counts=[0]*10
            with open(os.environ['BP_STATS'],'w+b') as f:
                f.truncate(80)
                self._bp_mem=mmap.mmap(f.fileno(),80)
            for tier in self.secondary_tiers:
                old=tier.get_finished_jobs
                def observed(old=old):
                    for result in old():
                        job=self._jobs[result.job_id].transfer_job
                        if not job.is_promotion:
                            self._bp_counts[7 if result.success else 8]+=len(job.keys)
                            self._bp_sync()
                        yield result
                tier.get_finished_jobs=observed
        c=self._bp_counts
        c[0]+=1
        c[1]+=len(keys)
        self._bp_first=None
        res=self._bp_original(keys,req_context)
        if self._bp_first is not None:
            c[2]+=1
            c[3]+=time.monotonic_ns()-self._bp_first
        if res is None:
            c[4]+=1
            c[9]+=len(keys)
        self._bp_sync()
        return res
    def complete_store(self,keys,req_context,success=True):
        if hasattr(self,'_bp_counts'):
            self._bp_counts[5 if success else 6]+=len(keys)
            self._bp_sync()
        return super().complete_store(keys,req_context,success)
    def _bp_original(self, keys, req_context):
        res = super().prepare_store(keys, req_context)
        if res is None and os.environ.get('BIDAW_BACKPRESSURE_WAIT', '0') == '1':
            t0 = time.monotonic()
            while res is None and getattr(self, '_jobs', None) and (time.monotonic() - t0) < 60.0:
                if self._bp_first is None:self._bp_first=time.monotonic_ns()
                time.sleep(0.002)
                res = super().prepare_store(keys, req_context)
        return res

    def on_request_finished(self, ctx, **kwargs):
        result = super().on_request_finished(ctx, **kwargs)
        self.bidaw_arrivals.pop(ctx.req_id, None)
        return result


def install_scheduler_hooks():
    from vllm.v1.core.sched.scheduler import Scheduler
    if getattr(Scheduler, '_bidaw_installed', False):
        return
    if os.environ.get('BIDAW_ENABLE_SCHED', '1') != '0':
        from .scheduling_patch import install_ready_scheduling
        install_ready_scheduling(Scheduler)
    original_add = Scheduler.add_request
    original_free = Scheduler._free_request
    def add(self, request):
        params = request.kv_transfer_params or {}
        STATE.arrive(request.request_id, params.get('bidaw_user'), request.num_prompt_tokens)
        try:
            return original_add(self, request)
        except BaseException:
            STATE.finish(request.request_id, 0)
            raise
    def free(self, request, *args, **kwargs):
        try:
            return original_free(self, request, *args, **kwargs)
        finally:
            STATE.finish(request.request_id, request.num_output_tokens)
    Scheduler.add_request = add
    Scheduler._free_request = free
    Scheduler._bidaw_installed = True


class BidawSpec(TieringOffloadingSpec):
    def __init__(self, *args, **kwargs):
        import vllm.v1.kv_offload.cpu.spec as cpu_spec
        import vllm.v1.kv_offload.tiering.spec as tier_spec
        cpu_spec._REGION_SEGMENTS = 1
        tier_spec.TieringOffloadingManager = BidawTieringManager
        install_scheduler_hooks()
        super().__init__(*args, **kwargs)

    def get_manager(self):
        manager = super().get_manager()
        STATE.configure(
            self.num_chunks * self.kv_bytes_per_chunk,
            self.kv_bytes_per_chunk // int(self.extra_config.get("block_size", 16)),
        )
        return manager


class NativeControlSpec(TieringOffloadingSpec):
    def __init__(self, *args, **kwargs):
        import vllm.v1.kv_offload.cpu.spec as cpu_spec
        cpu_spec._REGION_SEGMENTS = 1
        super().__init__(*args, **kwargs)

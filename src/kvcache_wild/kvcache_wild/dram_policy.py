"""DRAM Workload-Aware CachePolicy & TieringOffloadingSpec (ATC 2025: KVCache Cache in the Wild).

FIX 2026-12-07b (offset-aware ordering):
  The previous version kept each workload queue as an insertion/touch-ordered
  OrderedDict. Keys of one request are inserted/touched head->tail, so the
  *prefix head* became the least-recent entry and was evicted first, while the
  paper's priority (ReuseProb_w(now - last_access), -offset) evicts the
  *largest offset* first among blocks with the same access time.  The -offset
  term was only used to compare the heads of different workload queues and
  was therefore almost never effective; within a queue the order was the
  opposite of the paper.  The previous eviction was also not atomic (it could
  return fewer than n chunks, violating the CachePolicy contract).

  Now every workload keeps a lazy min-heap ordered by
  (request_access_time, -offset): all blocks touched by one request share the
  request's access time, so tails precede heads, exactly as the paper's
  tie-break demands.  Across workloads the heads are compared by the paper's
  full priority (ReuseProb_w(idle), -offset, last_access).  Eviction is atomic.
  Persistence semantics are unchanged: only ref_cnt==0 chunks (i.e. store to
  SSD finished, no in-flight read) are eligible, identical to vLLM LRU.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
import heapq
import itertools
import json
import os
import time
from vllm.v1.kv_offload.cpu.policies.base import CachePolicy
from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec
from .profiler import DRAM_PROFILER, HBM_PROFILER, REQ_WORKLOAD
from .hbm_queue import install_hbm_hooks, wa_hbm_stats


def _req_workload(req_context) -> str:
    if req_context is None:
        return "text"
    params = getattr(req_context, "kv_transfer_params", None) or {}
    if "wa_workload" in params:
        return str(params["wa_workload"])
    rid = getattr(req_context, "req_id", None)
    return REQ_WORKLOAD.get(rid, "text")


@dataclass(slots=True)
class _ReqStamp:
    owner: object
    ts: float


class WorkloadAwareDramPolicy(CachePolicy):
    def __init__(self, cache_capacity: int):
        super().__init__(cache_capacity)
        self.cache = {}          # key -> chunk
        self.meta = {}           # key -> [workload, last_ts, offset, version]
        self.evictable = set()
        self.heaps = defaultdict(list)  # w -> [(last_ts, -offset, seq, key, version)]
        self._seq = itertools.count()
        self.eviction_calls = 0
        self.eviction_seconds = 0.0
        self.eviction_failures = 0
        self.evicted_by_w = Counter()

    # ---- helpers -------------------------------------------------------
    def _request_ts(self, req_context, now):
        if req_context is None or not hasattr(req_context, "get_state"):
            return now
        st = req_context.get_state(_ReqStamp)
        if st is None or st.owner is not self:
            st = _ReqStamp(self, now)
            req_context.set_state(st)
        return st.ts

    @staticmethod
    def _offset(req_context, key, default=0):
        if req_context is not None and hasattr(req_context, "get_offload_key_position"):
            pos = req_context.get_offload_key_position(key)
            if pos is not None:
                return int(pos)
        return default

    def _push(self, key):
        m = self.meta[key]
        m[3] += 1
        heapq.heappush(self.heaps[m[0]], (m[1], -m[2], next(self._seq), key, m[3]))
        h = self.heaps[m[0]]
        if len(h) > 64 and len(h) > 4 * max(1, len(self.evictable)):
            self._compact()

    def _compact(self):
        new = defaultdict(list)
        for k in self.evictable:
            m = self.meta[k]
            new[m[0]].append((m[1], -m[2], next(self._seq), k, m[3]))
        for h in new.values():
            heapq.heapify(h)
        self.heaps = new

    # ---- CachePolicy API ----------------------------------------------
    def get(self, key):
        return self.cache.get(key)

    def insert(self, key, chunk, req_context):
        w = _req_workload(req_context)
        now = time.monotonic()
        ts = self._request_ts(req_context, now)
        self.cache[key] = chunk
        self.meta[key] = [w, ts, self._offset(req_context, key), 0]
        DRAM_PROFILER.observe(key, w, now, req_id=getattr(req_context, 'req_id', None))
        if chunk.ref_cnt == 0:
            self.evictable.add(key)
            self._push(key)

    def remove(self, key):
        chunk = self.cache.pop(key, None)
        self.meta.pop(key, None)
        self.evictable.discard(key)
        return chunk

    def touch(self, keys, req_context):
        now = time.monotonic()
        ts = self._request_ts(req_context, now)
        w_req = _req_workload(req_context)
        rid = getattr(req_context, 'req_id', None)
        for key in keys:
            if key not in self.cache:
                continue
            m = self.meta.get(key)
            if m is None:
                m = self.meta[key] = [w_req, ts, self._offset(req_context, key), 0]
            else:
                m[1] = ts
                m[2] = self._offset(req_context, key, m[2])
            if key in self.evictable:
                self._push(key)
            DRAM_PROFILER.observe(key, m[0], now, req_id=rid)

    def on_request_access(self, keys, req_context):
        self.touch(keys, req_context)

    def clear(self):
        self.cache.clear()
        self.meta.clear()
        self.evictable.clear()
        self.heaps.clear()

    def mark_evictable(self, key):
        chunk = self.cache.get(key)
        if key in self.meta and chunk is not None and chunk.ref_cnt == 0 and key not in self.evictable:
            self.evictable.add(key)
            self._push(key)

    def mark_non_evictable(self, key):
        self.evictable.discard(key)

    def evict(self, n: int, protected):
        t0 = time.monotonic()
        try:
            return self._evict(n, protected)
        finally:
            self.eviction_calls += 1
            self.eviction_seconds += time.monotonic() - t0

    def _valid_head(self, w, prot, held):
        h = self.heaps[w]
        while h:
            ts, noff, seq, k, ver = h[0]
            m = self.meta.get(k)
            if m is None or m[3] != ver or k not in self.evictable or m[0] != w:
                heapq.heappop(h)
                continue
            if self.cache[k].ref_cnt != 0:
                heapq.heappop(h)
                continue
            if k in prot:
                held.append((w, heapq.heappop(h)))
                continue
            return h[0]
        return None

    def _evict(self, n: int, protected):
        if n <= 0:
            return []
        if n > len(self.evictable):
            self.eviction_failures += 1
            return None
        prot = protected or ()
        now = time.monotonic()
        held, chosen = [], []
        prob_cache = {}
        while len(chosen) < n:
            best = None
            for w in list(self.heaps.keys()):
                e = self._valid_head(w, prot, held)
                if e is None:
                    continue
                ts, noff, _, k, _ = e
                idle = max(0.0, now - ts)
                pk = (w, round(idle, 1))
                p = prob_cache.get(pk)
                if p is None:
                    p = prob_cache[pk] = DRAM_PROFILER.reuse_prob(w, idle)
                # Thrashing guard: freshly inserted/promoted blocks (<5s idle) are never
                # evicted ahead of older idle blocks from other classes (prevents promote->evict loops).
                fresh = 1 if idle < 5.0 else 0
                sc = (fresh, p, noff, ts)
                if best is None or sc < best[0]:
                    best = (sc, w)
            if best is None:
                break
            entry = heapq.heappop(self.heaps[best[1]])
            chosen.append((best[1], entry))
            self.evictable.discard(entry[3])   # tentatively
        if len(chosen) < n:
            for w, entry in chosen:
                self.evictable.add(entry[3])
                heapq.heappush(self.heaps[w], entry)
            for w, entry in held:
                heapq.heappush(self.heaps[w], entry)
            self.eviction_failures += 1
            return None
        for w, entry in held:
            heapq.heappush(self.heaps[w], entry)
        out = []
        for w, entry in chosen:
            k = entry[3]
            out.append((k, self.cache.pop(k)))
            self.meta.pop(k, None)
            self.evicted_by_w[w] += 1
        return out


class WorkloadAwareManager(TieringOffloadingManager):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._wa_last_diag = 0.0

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
        if res is None and os.environ.get("WA_BACKPRESSURE_WAIT", "1") != "0":
            t0 = time.monotonic()
            while res is None and getattr(self, "_jobs", None) and (time.monotonic() - t0) < 60.0:
                if self._bp_first is None:self._bp_first=time.monotonic_ns()
                time.sleep(0.002)
                res = super().prepare_store(keys, req_context)
        return res

    def on_schedule_end(self, context):
        super().on_schedule_end(context)
        path = os.environ.get("WA_DIAGNOSTICS")
        now = time.monotonic()
        if path and now - self._wa_last_diag >= 10.0:
            self._wa_last_diag = now
            pol = self.primary_tier._policy
            rec = {
                "epoch": time.time(),
                "policy_version": "exp_heap_v4_type_strict_20261209",
                "hbm_stats": dict(wa_hbm_stats),
                "hbm_profiler": HBM_PROFILER.stats(),
                "dram_profiler": DRAM_PROFILER.stats(),
                "eviction_calls": getattr(pol, "eviction_calls", 0),
                "eviction_failures": getattr(pol, "eviction_failures", 0),
                "eviction_seconds": round(getattr(pol, "eviction_seconds", 0.0), 4),
                "dram_evicted_by_w": dict(getattr(pol, "evicted_by_w", {})),
            }
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")


class WorkloadAwareSpec(TieringOffloadingSpec):
    def __init__(self, *args, **kwargs):
        import vllm.v1.kv_offload.cpu.spec as cpu_spec
        import vllm.v1.kv_offload.tiering.spec as tier_spec
        cpu_spec._REGION_SEGMENTS = 1
        tier_spec.TieringOffloadingManager = WorkloadAwareManager
        install_hbm_hooks()
        super().__init__(*args, **kwargs)

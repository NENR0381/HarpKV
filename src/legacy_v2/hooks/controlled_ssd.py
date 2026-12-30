"""Frozen four-arm experiment, Official 0.11.2 lifecycle and one block LRU.

No scheduler/HBM order changes. Full-block SSD backing, postcommit admission.
Quota identity ends at first completed H2D consumption. W = last 7 GiB of
consumed external recovery events, normalized by actual per-block KV bytes.
"""
import atexit
import collections
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import os
import sys
import threading
import time

from vllm.v1.kv_offload.cpu import CPUOffloadingSpec
from vllm.v1.kv_offload.lru_manager import LRUOffloadingManager

_handler = None
_manager = None
_log = None
_lock = threading.Lock()
def emit(kind, **data):
    global _log
    with _lock:
        if _log is None:
            _log = open(os.environ['CONTROL_LOG'], 'a', buffering=1)
        _log.write(json.dumps(dict(kind=kind, ns=time.monotonic_ns(), **data), separators=(',', ':'))+'\n')
def identity(key):
    return key.hex() if isinstance(key, bytes) else str(key)

class DiskManager(LRUOffloadingManager):
    def __init__(self, backend, enable_events=False):
        super().__init__(backend, enable_events)
        global _manager
        _manager = self
        self.policy = os.environ['CONTROL_POLICY']
        assert self.policy in ('zero', '50', 'window1024', 'all', 'bootstrap', 'suffix', 'suffix_p95')
        self.retained = set()
        self.bootstrap_closed = False
        self.suffix_eligible = set()
        self.suffix_candidates = {}
        self.staging_eligibility = {}
        from quota_controller import ReadReserve
        self.read_reserve = ReadReserve(window=128)

        self.read_origin = set()
        self.staging = set()
        self.reading = set()
        self.writing = set()
        self.disk = {}
        self.pending = []
        self.write_inflight_blocks = 0
        self.next_offset = 0
        self.block_bytes = None
        self.window = collections.deque()
        self.window_count = collections.Counter()
        self.stage_peak = 0
        self.read_counts = collections.Counter()
        self.consume_counts = collections.Counter()
        self.resident_consumes = collections.Counter()
        self.digest = {}
        self.rid = None
        self.rid_for_read = {}
        self.wait_rids = {}
        self.first_wait = {}
        self.counts = collections.Counter()
        self.expected = set()
        self.closed = False
        self.last_sample = 0
        self.writer = ThreadPoolExecutor(max_workers=1)
        self.reader = ThreadPoolExecutor(max_workers=2)
        self.cap = int(os.environ['CONTROL_SSD_BYTES'])
        self.verify = os.environ.get('CONTROL_VERIFY', '0') == '1'
        self.fd = os.open(os.path.join(os.environ['NATIVE_SSD_ROOT'], 'official-kv.bin'),
                          os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_DIRECT, 0o600)
        atexit.register(self.close)
        emit('config', policy=self.policy, capacity_blocks=backend.num_blocks,
             window_bytes=7*2**30, quota_identity='until_first_completed_H2D',
             LRU='official_unchanged', full_persistence=True, verification=self.verify)

    def views(self, slot):
        assert _handler is not None, 'single-process executor required'
        if not hasattr(self, '_arrays'):
            import torch
            self._arrays = [(t.view(torch.uint8).numpy(), split)
                            for t, split in zip(_handler.cpu_tensors, _handler.kv_dim_before_num_blocks)]
        views = []
        for array, split in self._arrays:
            rows = (array[0, slot], array[1, slot]) if split else (array[slot],)
            views.extend(memoryview(row).cast('B') for row in rows)
        return views

    def transfer(self, entries, is_write):
        for key, slot, offset, size in entries:
            views = self.views(slot)
            if self.verify or not getattr(self, '_layout_validated', False):
                for view in views:
                    assert ctypes.addressof(ctypes.c_char.from_buffer(view)) % 512 == 0
                    assert view.nbytes % 512 == 0
                if hasattr(self, '_arrays'):
                    for array, split in self._arrays:
                        assert array.strides[1 if split else 0] % 512 == 0
                    self._layout_validated = True
            start = time.monotonic_ns()
            n = (os.pwritev if is_write else os.preadv)(self.fd, views, offset)
            assert n == size, ('short_io', n, size)
            if self.verify:
                # One digest call avoids GIL handoff for every layer while the
                # scheduler polls. Gate-only temporary verification buffer.
                digest = hashlib.sha256(b''.join(views))
                if is_write:
                    self.digest[key] = digest.hexdigest()
                else:
                    assert self.digest[key] == digest.hexdigest(), ('SSD_content_mismatch', identity(key))
                emit('verification_digest', key=identity(key), is_write=is_write, sha256=digest.hexdigest())
            emit('direct_io', key=identity(key), slot=slot, offset=offset, bytes=n,
                 is_write=is_write, start_ns=start, end_ns=time.monotonic_ns())

    def budget(self):
        cap = self.backend.num_blocks
        if self.policy == 'zero': return 0
        if self.policy == '50': return cap//2
        if self.policy == 'all': return cap
        if self.policy == 'suffix': return cap
        if self.policy == 'suffix_p95':
            return max(0,cap-len(self.staging)-self.read_reserve.reserve) if self.bootstrap_closed else cap

        if self.policy == 'bootstrap': return 0 if self.bootstrap_closed else cap
        return max(0, cap-len(self.window_count)-self.stage_peak)

    def sample(self, force=False):
        now = time.monotonic_ns()
        if not force and now-self.last_sample < 100_000_000:
            return
        self.last_sample = now
        assert len(self.blocks)+self.backend.get_num_free_blocks() == self.backend.num_blocks
        assert self.retained.isdisjoint(self.read_origin)
        assert self.retained.issubset(self.blocks) and self.read_origin.issubset(self.blocks)
        assert len(self.blocks) == len(self.retained)+len(self.read_origin)+len(self.staging)+len(self.reading)
        emit('state', capacity=self.backend.num_blocks, occupied=len(self.blocks),
             generation=len(self.retained), read=len(self.read_origin), staging=len(self.staging),
             inflight_read=len(self.reading), free=self.backend.get_num_free_blocks(),
             stage_peak=self.stage_peak, W=len(self.window_count), window_events=len(self.window),
             budget=self.budget(), pending=len(self.pending),
             reserve_p95=self.read_reserve.reserve, phase2=self.bootstrap_closed,
             completed_requests=self.read_reserve.completed)

    def allocate(self, hashes, cause):
        hashes = list(hashes)
        expected_victims = None
        if self.verify:
            need=max(0,sum(k not in self.blocks for k in hashes)-self.backend.get_num_free_blocks())
            expected_victims=[]
            for key,block in self.blocks.items():
                if len(expected_victims)==need: break
                if block.ref_cnt==0: expected_victims.append(key)
        out = super().prepare_store(hashes)
        if out is None:
            self.counts['allocation_failure_'+cause] += 1
            emit('allocation_failed', cause=cause, requested=len(hashes), rid=self.rid)
            return None
        if expected_victims is not None:
            assert out.block_hashes_evicted == expected_victims, 'LRU victim mismatch'
            self.counts['lru_audited_victims'] += len(expected_victims)
        if out.block_hashes_evicted:
            victims = []
            for key in out.block_hashes_evicted:
                assert key not in self.staging and key not in self.reading
                origin = 'generation' if key in self.retained else 'read'
                uses = self.resident_consumes.pop(key, 0)
                if self.policy in ('bootstrap','suffix_p95') and not self.bootstrap_closed and cause == 'generation' and origin == 'read' and uses > 0 and self.read_counts[key] > 0:
                    self.bootstrap_closed = True
                    self.counts['bootstrap_stop'] += 1
                    emit('bootstrap_stop', rid=self.rid, victim=identity(key), uses=uses, cause='generation_evicts_consumed_physical_readback')
                victims.append([identity(key), origin, uses])
                self.retained.discard(key)
                self.read_origin.discard(key)
                self.counts['evicted_'+origin] += 1
            emit('evict', cause=cause, victims=victims, rid=self.rid)
        if cause == 'generation':
            self.staging.update(out.block_hashes_to_store)
            if self.policy == 'suffix_p95':
                for key in out.block_hashes_to_store:
                    assert key in self.suffix_candidates, 'Missing producer suffix classification'
                    self.staging_eligibility[key] = self.suffix_candidates.pop(key)

            self.stage_peak = max(self.stage_peak, len(self.staging))
        else:
            self.reading.update(out.block_hashes_to_store)
        emit('allocate', cause=cause, keys=[identity(k) for k in out.block_hashes_to_store], rid=self.rid)
        self.sample()
        return out

    def prepare_store(self, hashes):
        self.poll()
        return self.allocate([h for h in hashes if h not in self.disk], 'generation')

    def complete_store(self, hashes, success=True):
        assert success, 'failed GPU store cannot be silently skipped'
        keys, entries = [], []
        for key in sorted(hashes):
            block = self.blocks[key]
            if block.is_ready or key in self.writing:
                continue
            assert key in self.staging and block.ref_cnt == -1
            if self.block_bytes is None:
                self.block_bytes = sum(v.nbytes for v in self.views(block.block_id))
                assert self.block_bytes == 458752, self.block_bytes
                self.window_limit = (7*2**30)//self.block_bytes
                assert self.window_limit == 16384
                emit('block_layout', bytes=self.block_bytes, tokens=self.backend.block_size,
                     window_blocks=self.window_limit)
            size = self.block_bytes
            assert self.next_offset+size <= self.cap, 'SSD logical cap exhausted'
            offset = self.next_offset
            self.next_offset += size
            keys.append((key, offset, size))
            entries.append((key, block.block_id, offset, size))
            self.writing.add(key)
        if keys:
            self.pending.append((self.writer.submit(self.transfer, entries, True), True, keys))
            self.write_inflight_blocks += len(keys)
            emit('write_submit', keys=[identity(k) for k, _, _ in keys])

    def poll(self):
        remaining = []
        for future, is_write, keys in self.pending:
            if not future.done():
                remaining.append((future, is_write, keys))
                continue
            future.result()
            if is_write:
                self.write_inflight_blocks -= len(keys)
                assert self.write_inflight_blocks >= 0
            decisions = []
            for key, offset, size in keys:
                block = self.blocks[key]
                assert block.ref_cnt == -1
                if is_write:
                    self.disk[key] = (offset, size)
                    self.writing.remove(key)
                    self.staging.remove(key)
                    self.counts['written'] += 1
                    start = time.perf_counter_ns()
                    budget = self.budget()
                    eligible = self.staging_eligibility.pop(key) if self.policy == 'suffix_p95' else True
                    keep = len(self.retained) < budget and eligible
                    self.counts['suffix_eligible' if eligible else 'hbm_retained_ineligible'] += 1

                    self.counts['decision_ns'] += time.perf_counter_ns()-start
                    self.counts['decisions'] += 1
                    self.counts['admit' if keep else 'reject'] += 1
                    decisions.append([identity(key), keep, budget, len(self.retained), len(self.window_count), self.stage_peak])
                    if keep:
                        block.ref_cnt = 0
                        self.retained.add(key)
                    else:
                        self.backend.free(self.blocks.pop(key))
                else:
                    self.reading.remove(key)
                    self.read_origin.add(key)
                    block.ref_cnt = 0
                    self.counts['read_complete'] += 1
            if is_write:
                emit('commit', decisions=decisions)
            else:
                emit('read_ready', keys=[identity(k) for k, _, _ in keys])
        self.pending = remaining
        self.sample()

    def lookup(self, hashes):
        self.poll()
        self.waiting_for_disk = False
        hashes = list(hashes)
        hits = super().lookup(hashes)
        if hits == len(hashes): return hits
        pending = []
        for key in hashes[hits:]:
            if key not in self.disk: break
            if key not in self.blocks: pending.append(key)
            if len(pending) >= 256: break
        if pending:
            protected = [self.blocks[key] for key in hashes[:hits]]
            for block in protected: block.ref_cnt += 1
            try:
                allocation = self.allocate(pending, 'read')
            finally:
                for block in protected: block.ref_cnt -= 1
            if allocation is not None:
                keys, entries, classes = [], [], []
                for key in allocation.block_hashes_to_store:
                    block = self.blocks[key]
                    offset, size = self.disk[key]
                    classes.append([identity(key), self.read_counts[key] == 0])
                    self.read_counts[key] += 1
                    self.rid_for_read[key] = self.rid
                    keys.append((key, offset, size))
                    entries.append((key, block.block_id, offset, size))
                if keys:
                    self.pending.append((self.reader.submit(self.transfer, entries, False), False, keys))
                    emit('read_submit', keys=classes, rid=self.rid)
        if hashes[hits] in self.reading:
            now = time.monotonic_ns()
            self.wait_rids.setdefault(self.rid, now)
            self.first_wait.setdefault(self.rid, now)
            self.waiting_for_disk = True
            return hits
        if self.rid in self.wait_rids:
            emit('disk_wait_probe', rid=self.rid, start_ns=self.wait_rids.pop(self.rid), end_ns=time.monotonic_ns())
        return hits

    def prepare_load(self, hashes):
        hashes = list(hashes)
        result = super().prepare_load(hashes)
        emit('lease', rid=self.rid, keys=[identity(k) for k in hashes])
        return result

    def complete_load(self, hashes):
        hashes = sorted(hashes)
        super().complete_load(hashes)
        rows = []
        start = time.perf_counter_ns()
        for key in hashes:
            generated = key in self.retained
            first = self.consume_counts[key] == 0
            same_residency = self.resident_consumes[key]
            self.consume_counts[key] += 1
            self.resident_consumes[key] += 1
            if generated:
                self.retained.remove(key)
                self.read_origin.add(key)
                self.counts['generated_first_consume'] += 1
            self.window.append(key)
            self.window_count[key] += 1
            if len(self.window) > self.window_limit:
                old = self.window.popleft()
                self.window_count[old] -= 1
                if self.window_count[old] == 0: del self.window_count[old]
            rows.append([identity(key), first, generated, same_residency])
        self.counts['window_update_ns'] += time.perf_counter_ns()-start
        self.counts['consume_blocks'] += len(hashes)
        if self.policy == 'suffix_p95':
            for key in hashes: self.read_reserve.observe(key)
        emit('consume', rid=self.rid, keys=rows)
        self.sample()

    def drain(self):
        while self.pending:
            for future, _, _ in self.pending: future.result()
            self.poll()
        os.fsync(self.fd)
        self.sample(force=True)
        missing = self.expected-set(self.disk)
        emit('drain', counts=dict(self.counts), persistent_blocks=len(self.disk),
             expected_blocks=len(self.expected), missing_blocks=len(missing),
             missing_examples=[identity(k) for k in list(missing)[:20]],
             staging=len(self.staging), reading=len(self.reading),
             active_refs=sum(b.ref_cnt > 0 for b in self.blocks.values()),
             controller_metadata_bytes=self.read_reserve.metadata_bytes(),
             window_metadata_shallow_bytes=sys.getsizeof(self.window)+sys.getsizeof(self.window_count),
             window_unique=len(self.window_count), window_events=len(self.window))
        assert not missing, ('incomplete_persistence', len(missing))
        assert not self.staging and not self.reading
        assert all(b.ref_cnt == 0 for b in self.blocks.values())

    def close(self):
        if self.closed: return
        self.closed = True
        try:
            self.drain()
        finally:
            self.writer.shutdown()
            self.reader.shutdown()
            os.close(self.fd)
        emit('closed')

def install(module):
    from vllm.v1.kv_offload.backends.cpu import CPUBackend
    from vllm.v1.kv_offload.mediums import GPULoadStoreSpec
    from vllm.v1.kv_offload.worker.cpu_gpu import CpuGpuOffloadingHandler
    import torch
    transfer_async = CpuGpuOffloadingHandler.transfer_async
    def ordered_transfer(self, job_id, spec):
        if isinstance(spec[0], GPULoadStoreSpec):
            # Correctness dependency only: do not copy newly computed KV before
            # the producer stream has finished writing it. Common to all arms.
            self.d2h_stream.wait_stream(torch.cuda.current_stream())
        return transfer_async(self, job_id, spec)
    CpuGpuOffloadingHandler.transfer_async = ordered_transfer
    get_handlers = CPUOffloadingSpec.get_handlers
    def handlers(self, caches):
        global _handler
        for source, destination, handler in get_handlers(self, caches):
            _handler = handler
            yield source, destination, handler
    def manager(self):
        if self._manager is None:
            self._manager = DiskManager(CPUBackend(self.offloaded_block_size, self.num_cpu_blocks))
        return self._manager
    CPUOffloadingSpec.get_handlers = handlers
    CPUOffloadingSpec.get_manager = manager
    cls = module.OffloadingConnectorScheduler
    original_hashes = cls._get_block_hashes
    original_match = cls.get_num_new_matched_tokens
    original_finished = cls.request_finished
    def hashes(self, req, *args, **kwargs):
        self.manager.rid = req.request_id
        return original_hashes(self, req, *args, **kwargs)
    def match(self, request, computed):
        self.manager.rid = request.request_id
        self.manager.waiting_for_disk = False
        result = original_match(self, request, computed)
        if self.manager.waiting_for_disk: return None, False
        if result[0]:
            emit('restore_match', rid=request.request_id, hbm_tokens=computed, external_tokens=result[0], prompt_tokens=request.num_prompt_tokens)
        return result
    def finished(self, request, block_ids):
        # All full computed blocks, including Decode. Last sampled token is not
        # yet computed; final partial <16-token tail has no hash in Official.
        expected = list(self._get_block_hashes(request, end_idx=request.num_computed_tokens//self.offloaded_block_size))
        self.manager.expected.update(expected)
        emit('request_finished', rid=request.request_id, expected=[identity(k) for k in expected],
             computed_tokens=request.num_computed_tokens, output_tokens=len(request.output_token_ids))
        result = original_finished(self, request, block_ids)
        if self.manager.policy == 'suffix_p95' and self.manager.read_reserve.finish():
            emit('controller_update', completed=self.manager.read_reserve.completed,
                 reserve_p95=self.manager.read_reserve.reserve, budget=self.manager.budget(),
                 staging=len(self.manager.staging), generation=len(self.manager.retained),
                 phase2=self.manager.bootstrap_closed)
        return result
    def output(self, connector_output):
        # Identical to Official, with completion request identity attached.
        for rid in connector_output.finished_sending or []:
            block_hashes = self._reqs_being_stored.pop(rid, None)
            if block_hashes:
                self.manager.rid = rid
                self.manager.complete_store(block_hashes)
        for rid in connector_output.finished_recving or []:
            block_hashes = self._reqs_being_loaded.pop(rid, None)
            if block_hashes:
                self.manager.rid = rid
                self.manager.complete_load(block_hashes)
    cls._get_block_hashes = hashes
    cls.get_num_new_matched_tokens = match
    cls.request_finished = finished
    cls.update_connector_output = output
    # UniProcExecutor worker shares the scheduler process, as in the old path.
    # Invoke only after all requests finish; no change to serving scheduling.
    from vllm.v1.worker.gpu_worker import Worker
    def drain_worker(worker):
        assert _manager is not None
        _manager.drain()
        return dict(_manager.counts)
    Worker.servicekv_drain = drain_worker
    def drop_gate_dram(worker):
        m = _manager
        assert m is not None and m.verify
        m.drain()
        assert not m.pending and all(b.ref_cnt == 0 for b in m.blocks.values())
        for key in list(m.blocks): m.backend.free(m.blocks.pop(key))
        m.retained.clear();m.read_origin.clear();m.resident_consumes.clear()
        emit('gate_only_DRAM_reset', full_SSD_preserved=True)
        return True
    Worker.servicekv_drop_gate_dram = drop_gate_dram
    emit('installation', scheduler=cls.__module__, custom_scheduler=False,
         hbm_truncation=False, compute_to_D2H_dependency=True, python=sys.version)

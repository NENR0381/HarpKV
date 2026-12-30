"""HBM Workload-Aware Eviction Queue & vLLM BlockPool hooks (ATC 2025 v3).

v3 (paper-faithful upgrade):
  1. Per-workload lazy min-heap ordered by (last_access_ts, -offset), eliminating
     the release-order vs access-order inversion of an insertion-ordered OrderedDict.
  2. Paper-exact cross-workload priority (ReuseProb_w(now - last_access), -offset),
     using the smooth exponential survival model in profiler.py (no 0.0 tie collapse).
  3. Clean per-request observation: cache_full_blocks observes only newly cached
     blocks[num_cached_blocks:num_full_blocks], and touch() observes prefix hits once.
"""
from collections import Counter, OrderedDict, defaultdict
import heapq
import itertools
import time
from .profiler import HBM_PROFILER, REQ_WORKLOAD

wa_hbm_stats = Counter()
# block_id -> [workload, last_access_monotonic, offset]
BLOCK_META = {}
_installed = False
_touch_seq = itertools.count(1)


class WorkloadAwareFreeQueue:
    """Drop-in replacement for vLLM FreeKVCacheBlockQueue using per-workload min-heaps."""

    def __init__(self, blocks):
        self.uncached_q = OrderedDict()
        self.free_cached = {}            # bid -> (block, workload, version)
        self.heaps = defaultdict(list)   # w -> [(last_ts, -offset, seq, bid, version)]
        self._seq = itertools.count()
        self._ver = defaultdict(int)
        self.num_free_blocks = 0
        for b in blocks:
            self.append(b)

    def _compact(self):
        new = defaultdict(list)
        for bid, (blk, w, ver) in self.free_cached.items():
            m = BLOCK_META.get(bid)
            ts = m[1] if m is not None else 0.0
            off = m[2] if m is not None else 0
            new[w].append((ts, -off, next(self._seq), bid, ver))
        for h in new.values():
            heapq.heapify(h)
        self.heaps = new

    def append(self, block) -> None:
        bid = block.block_id
        if bid in self.uncached_q or bid in self.free_cached:
            self.remove(block)
        if getattr(block, "block_hash", None) is None:
            self.uncached_q[bid] = block
        else:
            m = BLOCK_META.get(bid)
            if m is None:
                m = ["text", time.monotonic(), 0]
                BLOCK_META[bid] = m
            w, ts, off = m[0], m[1], m[2]
            self._ver[bid] += 1
            ver = self._ver[bid]
            self.free_cached[bid] = (block, w, ver)
            h = self.heaps[w]
            heapq.heappush(h, (ts, -off, next(self._seq), bid, ver))
            if len(h) > 128 and len(h) > 4 * max(1, len(self.free_cached)):
                self._compact()
        self.num_free_blocks += 1

    def append_n(self, blocks) -> None:
        for b in blocks:
            self.append(b)

    def prepend(self, block) -> None:
        self.append(block)
        bid = block.block_id
        if bid in self.uncached_q:
            self.uncached_q.move_to_end(bid, last=False)

    def prepend_n(self, blocks) -> None:
        for b in reversed(list(blocks)):
            self.prepend(b)

    def remove(self, block) -> None:
        bid = block.block_id
        if bid in self.uncached_q:
            del self.uncached_q[bid]
            self.num_free_blocks -= 1
            return
        if bid in self.free_cached:
            del self.free_cached[bid]
            self._ver[bid] += 1
            self.num_free_blocks -= 1

    def _valid_head(self, w):
        h = self.heaps[w]
        while h:
            ts, noff, seq, bid, ver = h[0]
            rec = self.free_cached.get(bid)
            if rec is None or rec[2] != ver or rec[1] != w:
                heapq.heappop(h)
                continue
            return h[0]
        return None

    def popleft(self):
        if self.num_free_blocks == 0:
            raise ValueError("No free blocks available")
        if self.uncached_q:
            _, blk = self.uncached_q.popitem(last=False)
            self.num_free_blocks -= 1
            wa_hbm_stats["uncached_popped"] += 1
            return blk

        now = time.monotonic()
        best_w = None
        best_key = None
        for w in list(self.heaps.keys()):
            e = self._valid_head(w)
            if e is None:
                continue
            ts, noff, _, bid, _ = e
            idle = max(0.0, now - ts)
            prob = HBM_PROFILER.reuse_prob(w, idle)
            # Thrashing guard for freshly freed blocks (<5s) + ATC 2025 (ReuseProb_w(dt), -offset)
            fresh = 1 if idle < 5.0 else 0
            key = (fresh, prob, noff, ts)
            if best_key is None or key < best_key:
                best_key = key
                best_w = w
        _, _, _, bid, _ = heapq.heappop(self.heaps[best_w])
        blk, _, _ = self.free_cached.pop(bid)
        self._ver[bid] += 1
        self.num_free_blocks -= 1
        wa_hbm_stats[f"evicted_{best_w}"] += 1
        wa_hbm_stats["total_cached_evicted"] += 1
        return blk

    def popleft_n(self, n: int):
        if n == 0:
            return []
        if self.num_free_blocks < n:
            raise ValueError(f"Not enough free blocks: need {n}, have {self.num_free_blocks}")
        return [self.popleft() for _ in range(n)]

    def get_all_free_blocks(self):
        res = list(self.uncached_q.values())
        res.extend(rec[0] for rec in self.free_cached.values())
        return res


def install_hbm_hooks():
    global _installed
    if _installed:
        return
    _installed = True

    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.block_pool import BlockPool

    orig_add = Scheduler.add_request
    orig_free = Scheduler._free_request

    def add_request(self, request):
        params = getattr(request, "kv_transfer_params", None) or {}
        w = str(params.get("wa_workload", "text"))
        REQ_WORKLOAD[request.request_id] = w
        return orig_add(self, request)

    def free_request(self, request, *args, **kwargs):
        try:
            return orig_free(self, request, *args, **kwargs)
        finally:
            REQ_WORKLOAD.pop(request.request_id, None)

    Scheduler.add_request = add_request
    Scheduler._free_request = free_request

    orig_pool_init = BlockPool.__init__
    orig_cache_full = BlockPool.cache_full_blocks
    orig_touch = BlockPool.touch
    orig_free_blocks = BlockPool.free_blocks

    def pool_init(self, *args, **kwargs):
        orig_pool_init(self, *args, **kwargs)
        self.free_block_queue = WorkloadAwareFreeQueue(self.blocks)

    def cache_full_blocks(self, request, blocks, num_cached_blocks, num_full_blocks, *args, **kwargs):
        orig_cache_full(self, request, blocks, num_cached_blocks, num_full_blocks, *args, **kwargs)
        if num_full_blocks <= num_cached_blocks:
            return
        w = REQ_WORKLOAD.get(request.request_id, "text")
        now = time.monotonic()
        end = min(num_full_blocks, len(blocks))
        for idx in range(num_cached_blocks, end):
            blk = blocks[idx]
            bh = getattr(blk, "block_hash", None)
            if bh is not None:
                BLOCK_META[blk.block_id] = [w, now, idx]
                HBM_PROFILER.observe(bh, w, now, req_id=request.request_id)

    def touch(self, blocks):
        orig_touch(self, blocks)
        now = time.monotonic()
        touch_id = f"touch:{next(_touch_seq)}"
        for item in blocks:
            sub = item if isinstance(item, (list, tuple)) else (item,)
            for blk in sub:
                bh = getattr(blk, "block_hash", None)
                if bh is not None:
                    m = BLOCK_META.get(blk.block_id)
                    if m is None:
                        m = ["text", now, 0]
                        BLOCK_META[blk.block_id] = m
                    else:
                        m[1] = now
                    HBM_PROFILER.observe(bh, m[0], now, req_id=touch_id)

    def free_blocks(self, ordered_blocks):
        ordered_blocks = list(ordered_blocks)
        now = time.monotonic()
        for blk in ordered_blocks:
            if getattr(blk, "block_hash", None) is not None and blk.block_id not in BLOCK_META:
                BLOCK_META[blk.block_id] = ["text", now, 0]
        return orig_free_blocks(self, ordered_blocks)

    BlockPool.__init__ = pool_init
    BlockPool.cache_full_blocks = cache_full_blocks
    BlockPool.touch = touch
    BlockPool.free_blocks = free_blocks

"""ServiceKV HBM retention with Soft Demotion (FCFS demoted tail queue + LRU rescue)."""
from collections import deque, Counter
import os

RETENTION_TOKENS = int(os.environ.get("SERVICEKV_HBM_RETENTION_TOKENS", "512"))
assert RETENTION_TOKENS > 0 and RETENTION_TOKENS % 16 == 0
RETENTION_BLOCKS = RETENTION_TOKENS // 16
SOFT_DEMOTE = os.environ.get("SERVICEKV_HBM_SOFT_DEMOTE", "1") != "0"

from .flags import ARM, FLAGS
from .parameter_hbm_observer import record_publication_rejection

decisions = {}
installed = False
hbm_stats = Counter()
feedback = None
if FLAGS['hbm'] and SOFT_DEMOTE and os.getenv('SERVICEKV_GPU_FEEDBACK') == '1':
    from .lite import GhostBudget
    feedback = GhostBudget(RETENTION_BLOCKS, hbm_stats)


def decision(req):
    rid = req.request_id
    if rid not in decisions:
        keep = feedback.effective_blocks if feedback else RETENTION_BLOCKS
        if not FLAGS['hbm'] or (feedback and feedback.paused):
            keep = 1 << 40
        hbm_stats['no_window_requests'] += 1
        decisions[rid] = keep
        hbm_stats['requests_decided'] += 1
        hbm_stats['retention_limit_blocks'] += keep
    return decisions[rid]


class ThreeTierFreeQueue:
    """Drop-in O(1) replacement for vLLM's FreeKVCacheBlockQueue.

    Eviction/allocation priority:
      1. uncached_q : free blocks with no cached hash (zero cache loss)
      2. demoted_q  : soft-demoted tail blocks (inter-request FCFS, intra-request suffix-first)
      3. lru_q      : normal retained prefix blocks (standard LRU)
    """
    def __init__(self, orig_queue, demoted_ids: set):
        from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue
        self.uncached_q = orig_queue  # initially holds all uncached free blocks
        self.demoted_q = FreeKVCacheBlockQueue([])
        self.lru_q = FreeKVCacheBlockQueue([])
        self.demoted_ids = demoted_ids
        self._which = {}  # block_id -> 'u' | 'd' | 'l'
        # Register initial blocks from orig_queue as 'u'
        curr = orig_queue.fake_free_list_head.next_free_block
        while curr is not None and curr is not orig_queue.fake_free_list_tail:
            self._which[curr.block_id] = 'u'
            curr = curr.next_free_block

    @property
    def num_free_blocks(self) -> int:
        return self.uncached_q.num_free_blocks + self.demoted_q.num_free_blocks + self.lru_q.num_free_blocks

    def _q_for(self, tag: str):
        if tag == 'u':
            return self.uncached_q
        if tag == 'd':
            return self.demoted_q
        return self.lru_q

    def popleft(self):
        return self.popleft_n(1)[0]

    def popleft_n(self, n: int):
        if n == 0:
            return []
        assert self.num_free_blocks >= n, f"Need {n}, only {self.num_free_blocks} free"
        ret = []
        rem = n
        for tag, q in (('u', self.uncached_q), ('d', self.demoted_q), ('l', self.lru_q)):
            if rem <= 0:
                break
            take = min(rem, q.num_free_blocks)
            if take > 0:
                got = q.popleft_n(take)
                for b in got:
                    self._which.pop(b.block_id, None)
                if tag == 'd':
                    hbm_stats['demoted_popped'] += take
                elif tag == 'l':
                    hbm_stats['lru_popped'] += take
                else:
                    hbm_stats['uncached_popped'] += take
                ret.extend(got)
                rem -= take
        return ret

    def remove(self, block) -> None:
        tag = self._which.pop(block.block_id, 'u')
        self._q_for(tag).remove(block)

    def prepend_n(self, blocks) -> None:
        if not blocks:
            return
        for b in blocks:
            self._which[b.block_id] = 'u'
        self.uncached_q.prepend_n(blocks)

    def append(self, block) -> None:
        self.append_n([block])

    def append_n(self, blocks) -> None:
        if not blocks:
            return
        dem = []
        norm = []
        for b in blocks:
            if b.block_id in self.demoted_ids:
                dem.append(b)
                self._which[b.block_id] = 'd'
            else:
                norm.append(b)
                self._which[b.block_id] = 'l'
        if dem:
            self.demoted_q.append_n(dem)
        if norm:
            self.lru_q.append_n(norm)

    def get_all_free_blocks(self):
        return (
            self.uncached_q.get_all_free_blocks()
            + self.demoted_q.get_all_free_blocks()
            + self.lru_q.get_all_free_blocks()
        )


def _ensure_wrapped(pool):
    if not isinstance(pool.free_block_queue, ThreeTierFreeQueue):
        dem = getattr(pool, '_servicekv_demoted', None)
        if dem is None:
            dem = pool._servicekv_demoted = set()
        pool.free_block_queue = ThreeTierFreeQueue(pool.free_block_queue, dem)
    return pool._servicekv_demoted


def install():
    global installed
    if installed:
        return
    installed = True
    from vllm.v1.core.block_pool import BlockPool
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading import scheduler as off
    from .spec import AdmissionContext, PRIORITY_RETENTION

    original_context = off._create_req_context
    def create_context(req):
        ctx = original_context(req)
        keep = decision(req)
        # The real GPU boundary labels candidates, it no longer excludes prefixes.
        ctx.set_state(AdmissionContext((keep if PRIORITY_RETENTION else min(keep, RETENTION_BLOCKS)) * 16))
        return ctx
    off._create_req_context = create_context

    # Same persistence completeness check for ALL arms
    original_store = off.OffloadingConnectorScheduler._build_store_jobs
    def store(self, output):
        result = original_store(self, output)
        for rid in output.finished_req_ids or ():
            state = self._req_status.get(rid)
            if state is None:
                continue
            req = state.req
            end = self._calc_num_offloadable_tokens(state, max(req.num_prompt_tokens, req.num_tokens - 1))
            for cfg, group in zip(self.config.kv_group_configs, state.group_states):
                required = state.storable_chunks(cfg, group, end)
                if group.next_stored_chunk_idx < required:
                    raise RuntimeError(f'Incomplete persistence: {rid}, {group.next_stored_chunk_idx}/{required}')
        return result
    off.OffloadingConnectorScheduler._build_store_jobs = store

    if FLAGS['hbm'] and SOFT_DEMOTE:
        original_init = BlockPool.__init__
        def init(self, *a, **kw):
            original_init(self, *a, **kw)
            _ensure_wrapped(self)
        BlockPool.__init__ = init

        original_cache = BlockPool.cache_full_blocks
        def cache(self, request, blocks, num_cached_blocks, num_full_blocks, block_size, *a, **kw):
            assert block_size == 16
            dem = _ensure_wrapped(self)
            keep = decision(request)
            result = original_cache(self, request, blocks, num_cached_blocks, num_full_blocks, block_size, *a, **kw)
            # Soft demotion: KEEP hash in cached_block_hash_to_block, just tag tail blocks as demoted!
            if feedback:
                end = min(num_full_blocks, len(blocks), request.num_prompt_tokens // block_size)
                for i in range(num_cached_blocks, end):
                    feedback.republished(blocks[i].block_hash)
            for i in range(max(keep, num_cached_blocks), min(num_full_blocks, len(blocks))):
                b = blocks[i]
                if b.block_hash is None:
                    continue
                if b.block_id not in dem:
                    dem.add(b.block_id)
                    hbm_stats['demoted_marked'] += 1
                    record_publication_rejection(self, request, b, keep, i)
            return result
        BlockPool.cache_full_blocks = cache

        original_touch = BlockPool.touch
        def touch(self, blocks):
            dem = _ensure_wrapped(self)
            for b in blocks:
                if b.is_null:
                    continue
                if b.block_id in dem:
                    # Rescued before physical eviction! Clear demoted tag -> promoted to normal LRU.
                    dem.discard(b.block_id)
                    hbm_stats['demoted_rescued_hits'] += 1
            return original_touch(self, blocks)
        BlockPool.touch = touch

        original_evict = BlockPool._maybe_evict_cached_block
        def evict(self, block):
            dem = getattr(self, '_servicekv_demoted', None)
            was_demoted = dem is not None and block.block_id in dem
            old_hash = block.block_hash if feedback else None
            if was_demoted:
                dem.discard(block.block_id)
                hbm_stats['demoted_evicted'] += 1
            result = original_evict(self, block)
            if result:
                if feedback and old_hash is not None:
                    feedback.evicted(old_hash, was_demoted)
                hbm_stats['lru_eviction_events'] += 1
            return result
        BlockPool._maybe_evict_cached_block = evict
    elif FLAGS['hbm']:
        # Legacy hard unpublish fallback
        original_cache = BlockPool.cache_full_blocks
        def cache(self, request, blocks, num_cached_blocks, num_full_blocks, block_size, *a, **kw):
            assert block_size == 16
            keep = decision(request)
            result = original_cache(self, request, blocks, num_cached_blocks, num_full_blocks, block_size, *a, **kw)
            denied = getattr(self, '_servicekv_denied', None)
            if denied is None:
                denied = self._servicekv_denied = set()
            for i in range(max(keep, num_cached_blocks), min(num_full_blocks, len(blocks))):
                b = blocks[i]
                if b.block_hash is None:
                    continue
                self.cached_block_hash_to_block.pop(b.block_hash, b.block_id)
                for h in self.cached_block_hashes_by_block.get(b.block_id, ()):
                    self.cached_block_hash_to_block.pop(h, b.block_id)
                record_publication_rejection(self, request, b, keep, i)
                denied.add(b.block_id)
                hbm_stats['prefix_publication_rejections'] += 1
            return result
        BlockPool.cache_full_blocks = cache

        original_free = BlockPool.free_blocks
        def free(self, blocks):
            blocks = list(blocks)
            denied = getattr(self, '_servicekv_denied', set())
            for b in blocks:
                if b.block_id in denied and b.ref_cnt == 1:
                    self._remove_cached_block_hashes(b)
                    denied.remove(b.block_id)
            return original_free(self, blocks)
        BlockPool.free_blocks = free

        original_evict = BlockPool._maybe_evict_cached_block
        def evict(self, block):
            getattr(self, '_servicekv_denied', set()).discard(block.block_id)
            result = original_evict(self, block)
            if result:
                hbm_stats['lru_eviction_events'] += 1
            return result
        BlockPool._maybe_evict_cached_block = evict

    if FLAGS['read_shards']:
        from .read_shards import install as install_reads
        install_reads()
    if FLAGS['write_cap']:
        from .write_cap import install as install_writes
        install_writes()

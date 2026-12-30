from collections import deque, OrderedDict
from itertools import islice


class GhostBudget:
    """Uncapped adaptive HBM retention budget (128 tokens -> unlimited) with EMA smoothing.

    Compares ghost return rate of soft-demoted tail blocks against regular
    retained prefix blocks over sliding eviction windows:
      - ema_gap > +3%: doubles retention budget without upper cap
        (128 -> 256 -> 512 -> 1024 -> 2048 -> 4096 -> 8192 -> 16384 -> ...).
        Once budget exceeds active prompt lengths, demoted_samples drops below
        min_samples so it naturally settles at full retention.
      - ema_gap < -3%: halves retention budget down to `low` (128 tokens = 8 blocks).
    """

    def __init__(self, blocks, stats, window=4096, low_blocks=8, min_samples=64):
        self.blocks = blocks
        self.stats = stats
        self.window = window
        self.low = min(blocks, low_blocks)
        self.min_samples = min_samples
        self.paused = False  # kept for hooks.py compatibility (always False in uncapped mode)
        self.ema_gap = None
        self.history, self.live = deque(), {}
        self.total, self.hits = [0, 0], [0, 0]
        stats['feedback_tokens'] = blocks * 16

    @property
    def effective_blocks(self):
        return self.blocks

    def republished(self, key):
        row = self.live.pop(key, None)
        if row is not None:
            row[1] = True

    def evicted(self, key, demoted):
        row = [int(demoted), False]
        self.history.append((key, row))
        self.live[key] = row
        if len(self.history) <= self.window:
            return
        old, row = self.history.popleft()
        if self.live.get(old) is row:
            del self.live[old]
        kind, hit = row
        self.total[kind] += 1
        self.hits[kind] += int(hit)
        if sum(self.total) != self.window:
            return
        for i, name in enumerate(('regular', 'demoted')):
            self.stats[name + '_samples'] += self.total[i]
            self.stats[name + '_returns'] += self.hits[i]

        if min(self.total) >= self.min_samples:
            gap = self.hits[1] / self.total[1] - self.hits[0] / self.total[0]
            self.ema_gap = gap if self.ema_gap is None else (0.5 * gap + 0.5 * self.ema_gap)
            new = self.blocks
            if self.ema_gap > 0.03:
                new = self.blocks * 2
            elif self.ema_gap < -0.03:
                new = max(self.low, self.blocks // 2)
            if new != self.blocks:
                self.stats['budget_up' if new > self.blocks else 'budget_down'] += 1
                self.blocks = new
                self.stats['feedback_tokens'] = new * 16

        self.total, self.hits = [0, 0], [0, 0]


def install_overflow(manager):
    from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy
    policy = manager.primary_tier._policy
    if not isinstance(policy, LRUCachePolicy):
        raise TypeError('Overflow preference requires vLLM LRU')
    native = policy.evict

    def evict(n, protected):
        excess = len(manager.sk_retained) - manager.sk_budget()
        if n <= 0 or excess <= 0:
            return native(n, protected)
        chosen = {}
        for k in islice(manager.sk_retained, max(64, 2 * n)):
            if k in protected or k not in policy._evictable:
                continue
            chunk = policy.get(k)
            if chunk is not None and chunk.ref_cnt == 0:
                chosen[k] = chunk
                if len(chosen) == min(n, excess):
                    break
        if not chosen:
            return native(n, protected)
        rest = native(n - len(chosen), protected.union(chosen))
        if rest is None:
            return None
        for k in chosen:
            policy.remove(k)
        manager.sk_counts['overflow_selected'] += len(chosen)
        return list(chosen.items()) + rest
    policy.evict = evict


class OrderedKeys(OrderedDict):
    def add(self, key):
        self[key] = None
    def discard(self, key):
        self.pop(key, None)
    def remove(self, key):
        del self[key]

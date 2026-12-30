"""CPU-only Bidaw core reimplementation (fixed 2026-12-07). No vLLM/GPU dependency.

Paper: https://www.usenix.org/system/files/fast26-hu-shipeng.pdf
Fix: response-length binning for answer-conditioned lower bounds so real-trace
output token lengths accumulate >=4 samples per bin instead of sparse exact matches.
"""
from dataclasses import dataclass
from bisect import bisect_right
from collections import defaultdict
import math


def answer_bin(tokens: int) -> int:
    """Map output token length to a coarse logarithmic response-length bin."""
    if tokens <= 0:
        return 0
    for edge in (16, 32, 64, 128, 256, 512, 1024):
        if tokens <= edge:
            return edge
    return 2048


@dataclass(frozen=True)
class Request:
    id: str
    user: str
    arrived: float
    restore_bytes: int
    gpu_bytes: int

    def __post_init__(self):
        if self.restore_bytes < 0 or self.gpu_bytes < 0 or not math.isfinite(self.arrived):
            raise ValueError('Invalid request')


class Scheduler:
    """§3.2: dual queues; non-preemptive disk-HRRN; arrival-ordered ready queue."""
    def __init__(self):
        self.ready = {}
        self.preparing = {}
        self.loading = {}
        self.running = {}

    def submit(self, request, resident):
        if any(request.id in q for q in (self.ready, self.preparing, self.loading, self.running)):
            raise ValueError('Duplicate request')
        (self.ready if resident or request.restore_bytes == 0 else self.preparing)[request.id] = request

    def next_read(self, now):
        eligible = [r for r in self.preparing.values() if r.arrived <= now]
        if not eligible:
            return None
        r = min(eligible, key=lambda r: (-(1 + (now - r.arrived) / r.restore_bytes), r.arrived, r.id))
        del self.preparing[r.id]
        self.loading[r.id] = r
        return r

    def restored(self, request_id):
        self.ready[request_id] = self.loading.pop(request_id)

    def next_compute(self, now, free_gpu_bytes):
        eligible = [r for r in self.ready.values() if r.arrived <= now and r.gpu_bytes <= free_gpu_bytes]
        if not eligible:
            return None
        r = min(eligible, key=lambda r: (r.arrived, r.id))
        del self.ready[r.id]
        self.running[r.id] = r
        return r

    def finished(self, request_id):
        return self.running.pop(request_id)

    @property
    def protected_users(self):
        return {r.user for q in (self.ready, self.preparing, self.loading, self.running) for r in q.values()}


@dataclass(frozen=True)
class Access:
    user: str
    size: int
    previous_answer_tokens: int = 0

    def __post_init__(self):
        if self.size <= 0 or self.previous_answer_tokens < 0:
            raise ValueError('Invalid access')


def weighted_distances(events):
    """Exact byte-weighted stack distance of OTHER distinct users' latest KVs."""
    last = {}
    sizes = {}
    result = []
    for i, event in enumerate(events):
        previous = last.get(event.user)
        result.append(None if previous is None else sum(sizes[u] for u, j in last.items() if j > previous))
        last[event.user] = i
        sizes[event.user] = event.size
    return result


def historical_belady(events, capacity):
    """Offline ghost oracle on a CLOSED historical prefix window."""
    future = defaultdict(list)
    for i, e in enumerate(events):
        future[e.user].append(i)
    resident = {}
    hits = []
    for i, e in enumerate(events):
        hits.append(e.user in resident)  # Fixed: multi-turn prefix reuse grows e.size every turn
        resident.pop(e.user, None)
        if e.size > capacity:
            continue
        def next_use(user):
            indices = future[user]
            j = bisect_right(indices, i)
            return indices[j] if j < len(indices) else math.inf
        while sum(resident.values()) + e.size > capacity:
            victim = max(resident, key=lambda u: (next_use(u), u))
            del resident[victim]
        resident[e.user] = e.size
    return hits


class HitPotential:
    """§3.3 mechanism with response-length binning for answer-conditioned lower bounds."""
    def __init__(self, capacity, edges):
        if capacity <= 0 or not edges or edges[0] != capacity or any(a >= b for a, b in zip(edges, edges[1:])):
            raise ValueError('Need increasing edges starting at capacity')
        self.capacity = capacity
        self.edges = tuple(edges)
        self.rates = [1.] + [0.] * len(edges)
        self.hist = defaultdict(list)
        self.global_distances = []
        self.bounds = {}
        self.bin_bounds = {}
        self.cutoff = 0

    def bucket(self, distance):
        return bisect_right(self.edges, distance)

    def fit_history(self, events):
        import statistics
        events = list(events)
        distances = weighted_distances(events)
        hits = historical_belady(events, self.capacity)
        self.hist.clear()
        self.global_distances = []
        self.bounds = {}
        self.bin_bounds = {}
        total = [0] * (len(self.edges) + 1)
        count = total.copy()
        binned_answers = defaultdict(list)
        for e, d, hit in zip(events, distances, hits):
            if d is None:
                continue
            self.hist[e.user].append(d)
            self.global_distances.append(d)
            binned_answers[answer_bin(e.previous_answer_tokens)].append(d)
            k = self.bucket(d)
            total[k] += 1
            count[k] += int(hit)
        self.rates = [count[i] / n if n else 0. for i, n in enumerate(total)]
        self.rates[0] = 1.
        self.rates[-1] = 0.
        for abin, values in sorted(binned_answers.items()):
            if len(values) < 4:
                continue
            q1, _, q3 = statistics.quantiles(values, n=4, method='inclusive')
            cleaned = [v for v in values if q1 - 1.5 * (q3 - q1) <= v <= q3 + 1.5 * (q3 - q1)]
            if cleaned:
                self.bin_bounds[abin] = min(cleaned)
                self.bounds[abin] = self.bin_bounds[abin]
        self.cutoff = len(events)

    def _lookup_bound(self, latest_answer_tokens: int) -> float:
        # Preserve exact lookup if explicitly populated (e.g., unit tests).
        if latest_answer_tokens in self.bounds:
            return self.bounds[latest_answer_tokens]
        abin = answer_bin(latest_answer_tokens)
        if abin in self.bin_bounds:
            return self.bin_bounds[abin]
        # Fall back to nearest populated lower bin (conservative lower bound).
        lower = [b for b in self.bin_bounds if b <= abin]
        return self.bin_bounds[max(lower)] if lower else 0

    def score(self, user, latest_answer_tokens):
        values = self.hist.get(user) or self.global_distances
        if not values:
            return None
        first = self.bucket(self._lookup_bound(latest_answer_tokens))
        buckets = [self.bucket(v) for v in values if self.bucket(v) >= first]
        if not buckets:
            return 0.0
        return sum(self.rates[k] for k in buckets) / len(buckets)


class InclusiveCache:
    """DRAM metadata reference model (per-user objects)."""
    def __init__(self, capacity):
        if capacity <= 0:
            raise ValueError('Invalid capacity')
        self.capacity = capacity
        self.resident = {}
        self.persisted = {}
        self.sequence = 0

    def persistence_complete(self, user, generation):
        if user not in self.resident or self.resident[user][2] != generation:
            return False
        self.persisted[user] = generation
        return True

    def generation(self, user):
        return self.resident[user][2]

    def admit(self, user, size, answer, predictor, protected=()):
        if size <= 0 or size > self.capacity:
            raise ValueError('Object does not fit')
        proposed = self.resident.copy()
        proposed.pop(user, None)
        victims = []
        while sum(v[0] for v in proposed.values()) + size > self.capacity:
            candidates = [u for u in proposed if u not in protected and self.persisted.get(u) == proposed[u][2]]
            if not candidates:
                raise BufferError('No safely persisted, unprotected eviction victim')
            def rank(u):
                score = predictor.score(u, proposed[u][1])
                return (score if score is not None else -1., proposed[u][2], u)
            victim = min(candidates, key=rank)
            victims.append(victim)
            del proposed[victim]
        self.sequence += 1
        proposed[user] = (size, answer, self.sequence)
        self.resident = proposed
        for victim in victims:
            self.persisted.pop(victim, None)
        self.persisted.pop(user, None)
        return victims

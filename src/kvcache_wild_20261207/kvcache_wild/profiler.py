"""Causal online workload-aware exponential reuse probability profiler (ATC 2025: KVCache Cache in the Wild).

v3 (paper-faithful upgrade):
  - Fits per-workload exponential survival curve S_w(dt) = exp(-dt / mean_dt_w)
    over recent cross-request reuse intervals (ATC 2025 §3 & §4.2), instead of
    an empirical step CDF that collapses to exact 0.0 and creates mass ties.
  - Pure O(1) incremental mean tracking (no O(N log N) sorting on scheduler path).
  - Workload keys support fine-grained (type, single/multi-turn) buckets.
"""
from collections import defaultdict, deque
import math
import time


class WorkloadReuseProfiler:
    """Tracks per-workload empirical reuse rate p_w and exponential decay rate lambda_w.

    Priority formula (ATC 2025 §4.2):
        ReuseProb_w(dt) = p_w * exp(-lambda_w * dt)
        Priority(block) = (ReuseProb_w(now - last_access), -offset)
    Lower priority is evicted first.
    """

    def __init__(self, max_seen: int = 65536, max_intervals: int = 4096):
        self.max_seen = max_seen
        self.max_intervals = max_intervals
        # key -> [workload, last_ts, last_req_id, ever_reused_bool]
        self._seen = {}
        self._seen_order = deque()
        self._total_blocks = defaultdict(int)
        self._reused_unique = defaultdict(int)
        self._reuse_events = defaultdict(int)
        self._intervals = defaultdict(lambda: deque(maxlen=max_intervals))
        self._interval_sum = defaultdict(float)

    def observe(self, key, workload: str, now: float | None = None, req_id: str | None = None) -> None:
        ts = time.monotonic() if now is None else now
        prev = self._seen.get(key)
        if prev is not None:
            prev_w, prev_ts, prev_rid, ever_reused = prev
            if req_id is not None and prev_rid is not None and req_id == prev_rid:
                prev[1] = ts
                return
            dt = max(0.0, ts - prev_ts)
            if not ever_reused:
                self._reused_unique[prev_w] += 1
                prev[3] = True
            self._reuse_events[prev_w] += 1
            dq = self._intervals[prev_w]
            if len(dq) == dq.maxlen:
                self._interval_sum[prev_w] -= dq[0]
            dq.append(dt)
            self._interval_sum[prev_w] += dt
            prev[0] = workload
            prev[1] = ts
            prev[2] = req_id
        else:
            self._total_blocks[workload] += 1
            self._seen[key] = [workload, ts, req_id, False]
            self._seen_order.append(key)
            if len(self._seen_order) > self.max_seen:
                old_k = self._seen_order.popleft()
                self._seen.pop(old_k, None)

    def base_reuse_rate(self, workload: str) -> float:
        tot = self._total_blocks.get(workload, 0)
        if tot < 32:
            return 0.5  # cold-start neutral prior
        # Mild Laplace smoothing keeps p_w strictly positive so exp(-lambda*dt) stays informative
        return min(1.0, (self._reused_unique.get(workload, 0) + 1.0) / float(tot + 2.0))

    def mean_reuse_interval(self, workload: str) -> float:
        dq = self._intervals.get(workload)
        if not dq or len(dq) < 8:
            return 60.0  # neutral cold-start scale (seconds)
        mean_dt = self._interval_sum[workload] / float(len(dq))
        return min(3600.0, max(1.0, mean_dt))

    def survival_exp(self, workload: str, idle_dt: float) -> float:
        mean_dt = self.mean_reuse_interval(workload)
        x = max(0.0, idle_dt) / mean_dt
        return math.exp(-x) if x < 700.0 else 0.0

    def reuse_prob(self, workload: str, idle_dt: float) -> float:
        return self.base_reuse_rate(workload) * self.survival_exp(workload, idle_dt)

    def stats(self) -> dict:
        out = {}
        for w in sorted(set(self._total_blocks.keys()) | set(self._reused_unique.keys())):
            dq = self._intervals.get(w)
            n = len(dq) if dq else 0
            out[w] = {
                "total": self._total_blocks[w],
                "reused_unique": self._reused_unique[w],
                "reuse_events": self._reuse_events[w],
                "p_w": round(self.base_reuse_rate(w), 4),
                "n_intervals": n,
                "mean_dt": round(self.mean_reuse_interval(w), 2),
            }
        return out


HBM_PROFILER = WorkloadReuseProfiler()
DRAM_PROFILER = WorkloadReuseProfiler()
REQ_WORKLOAD = {}  # req_id -> workload_type

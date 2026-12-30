"""Progressive watermark staging flood-guard write escalation for ServiceKV.

Enabled only when SERVICEKV_ADAPTIVE_WRITE=1.
Zero overhead when staging occupancy < 35% (all extra store workers sleep at 0W,
identical to 4R/0W with zero read-bandwidth contention). When staging occupancy
climbs past 35% / 50% / 65% / 80% (or prepare_store hits backpressure), it
progressively wakes 1W -> 2W -> 4W -> 8W store workers to smoothly drain DRAM
staging before reusable cache is crowded out or the scheduler stalls.
"""
import os
import time
import threading
from collections import Counter
from vllm.logger import init_logger

logger = init_logger(__name__)
counts = Counter()
installed = False
_pools = []
_pools_lock = threading.Lock()

MAX_EXTRA_W = int(os.environ.get("SERVICEKV_ADAPTIVE_W_MAX", "8"))
COOLDOWN_SEC = float(os.environ.get("SERVICEKV_ADAPTIVE_W_COOLDOWN", "2.0"))
THETA_1 = float(os.environ.get("SERVICEKV_ADAPTIVE_THETA_1", "0.45"))
THETA_2 = float(os.environ.get("SERVICEKV_ADAPTIVE_THETA_2", "0.85"))
THETA_3 = float(os.environ.get("SERVICEKV_ADAPTIVE_THETA_3", "0.92"))
THETA_4 = float(os.environ.get("SERVICEKV_ADAPTIVE_THETA_4", "0.96"))
THETA_LOW = float(os.environ.get("SERVICEKV_ADAPTIVE_THETA_LOW", "0.30"))


def _compute_want(occ: float, backpressure_hit: bool) -> int:
    if backpressure_hit or occ >= THETA_4:
        return MAX_EXTRA_W
    if occ >= THETA_3:
        return min(4, MAX_EXTRA_W)
    if occ >= THETA_2:
        return min(2, MAX_EXTRA_W)
    if occ >= THETA_1:
        return min(1, MAX_EXTRA_W)
    return 0


def _update_pool_locked(pool, occ: float, backpressure_hit: bool) -> None:
    want = _compute_want(occ, backpressure_hit)
    cur = pool._sk_target_w
    now = time.monotonic()
    if want > cur:
        pool._sk_target_w = want
        pool._sk_low_since = None
        counts["escalations"] += 1
        counts["max_target_w"] = max(counts["max_target_w"], want)
        counts["current_target_w"] = want
        pool._condition.notify_all()
    elif want < cur and occ < THETA_LOW:
        if pool._sk_low_since is None:
            pool._sk_low_since = now
        elif (now - pool._sk_low_since) >= COOLDOWN_SEC:
            pool._sk_target_w = max(want, cur // 2)
            pool._sk_low_since = now
            counts["deescalations"] += 1
            counts["current_target_w"] = pool._sk_target_w
    else:
        pool._sk_low_since = None


def notify_staging(occ: float, backpressure_hit: bool = False) -> None:
    if not installed:
        return
    with _pools_lock:
        pools = list(_pools)
    for pool in pools:
        with pool._condition:
            pool._sk_last_occ = occ
            _update_pool_locked(pool, occ, backpressure_hit)


def install() -> None:
    global installed
    if installed:
        return
    installed = True
    from vllm.v1.kv_offload.tiering.fs.thread_pool import DualQueueThreadPool

    orig_init = DualQueueThreadPool.__init__

    def _adaptive_store_worker(self, idx: int) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._stop or (bool(self._store_q) and idx < self._sk_target_w)
                )
                if self._stop:
                    return
                task, state = self._store_q.popleft()
                counts["extra_w_store_tasks"] += 1
            start_time = time.monotonic()
            try:
                task()
                transfer_time = time.monotonic() - start_time
                job_finished, success, total_time = state.task_done(True, transfer_time)
            except Exception as exc:
                transfer_time = time.monotonic() - start_time
                logger.error("Adaptive store worker %d job %s failed: %s", idx, state.job_id, exc)
                job_finished, success, total_time = state.task_done(False, transfer_time)
            if job_finished:
                with self._condition:
                    self._finished_q.append((state.job_id, success, total_time))
                    self._inflight_jobs -= 1
                    self._condition.notify_all()

    def patched_init(self, n_read_threads, n_write_threads, thread_name_prefix="fs_secondary_tier"):
        orig_init(self, n_read_threads, n_write_threads, thread_name_prefix)
        self._sk_target_w = 0
        self._sk_low_since = None
        self._sk_last_occ = 0.0
        for idx in range(MAX_EXTRA_W):
            t = threading.Thread(
                target=_adaptive_store_worker,
                args=(self, idx),
                name=f"{thread_name_prefix}_fg{idx}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
        with _pools_lock:
            _pools.append(self)

    DualQueueThreadPool.__init__ = patched_init

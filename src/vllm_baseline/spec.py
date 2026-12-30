"""Strict-persistence wrapper for Native vLLM TieringOffloadingSpec.

Identical to stock vLLM official_tiering (default LRU eviction, default 16R/16W
I/O, no scheduling changes), EXCEPT when primary DRAM allocation returns None
because all DRAM chunks are pinned awaiting in-flight SSD persistence jobs,
prepare_store() applies backpressure (sleeps 2 ms and re-polls finished jobs)
instead of silently dropping SSD writes.
"""
import time
import types
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec


class StrictOfficialTieringSpec(TieringOffloadingSpec):
    def get_manager(self):
        mgr = super().get_manager()
        orig_prepare_store = mgr.prepare_store
        mgr._strict_backpressure_waits = 0
        mgr._strict_backpressure_seconds = 0.0

        def strict_prepare_store(self, keys, req_context):
            res = orig_prepare_store(keys, req_context)
            if res is not None:
                return res
            t0 = time.monotonic()
            waited = False
            while res is None and getattr(self, "_jobs", None) and (time.monotonic() - t0) < 60.0:
                waited = True
                time.sleep(0.002)
                res = orig_prepare_store(keys, req_context)
            if waited:
                self._strict_backpressure_waits += 1
                self._strict_backpressure_seconds += time.monotonic() - t0
            return res

        mgr.prepare_store = types.MethodType(strict_prepare_store, mgr)
        return mgr

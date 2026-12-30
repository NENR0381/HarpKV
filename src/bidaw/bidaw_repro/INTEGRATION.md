# Bidaw vLLM adaptation (2026-12-02)

Independent implementation of the core mechanisms in the [FAST 2026 paper](https://www.usenix.org/system/files/fast26-hu-shipeng.pdf). This is not the authors' artifact or a completed reproduction of all paper optimizations.

Implemented serving integration:

- Real asynchronous SSD-to-DRAM completion controls readiness. The preparing queue uses waiting-time/KV-byte HRRN; read slots default to the same 16 workers used by the native control.
- Ready requests retain original-arrival priority across vLLM's two waiting queues; a request that cannot allocate GPU blocks is skipped for the current iteration.
- Answer-conditioned eviction uses actual completed output lengths. Waiting/running conversations and in-flight storage writes are protected. SSD persistence acknowledgments precede eligibility for eviction.
- The bounded historical model uses only prior observed requests. No evaluation suffix, requested max output length, or future trace timing is used to make predictions.

Implementation choices requiring disclosure:

- Reuses vLLM 0.33's paged KV kernels, native tiering filesystem, CPU allocator and real transfer callbacks. ServiceKV retention, admission, reservation and restoration sharding are not enabled.
- Uses 16-token blocks for compatibility with our frozen native baseline. The paper's mixed 256/16-token layout is not implemented. Current GQA models store KV; activation reconstruction for MHA is not implemented.
- Eviction selects whole resident conversation groups where feasible. Shared prefixes remain physical shared objects: any active owner protects a shared chunk; idle shared chunks use the highest owner score. This is an explicit extension, not silently equivalent to the paper's per-user object layout.
- Missing history falls back to recency. History is bounded to 1024 accesses; training is considered every 128 arrivals, off the direct request path. Edges are 1/2/4/8 times DRAM capacity. These are adaptation constants, not claimed paper defaults or tuned optimums.
- A historical variable-size Belady-style heuristic supplies bucket hit potentials. It is not a proof of byte-optimality.
- The ready-queue AST patch checks the exact source patterns and fails on incompatible vLLM versions. Base package files are never edited.
- Trace A conversation roots are assigned incrementally from parent_chat_id. Missing parent identities remain explicit roots. No identity is inferred from a shared prefix. Compile warmup uses a separate identity.

Validation:

- Existing 7 core tests, plus 8 actual-vLLM CPU integration checks, including allocator accounting for group eviction, HRRN release on completion, shared-prefix protection and scheduler source compatibility.
- GPU gate uses small caches to force real filesystem restoration. It is diagnostic only and is not comparable to the 8/24 GiB performance runs.
- Debug-only BLAKE2b verifies restored CPU KV bytes against acknowledged persisted bytes; this checksum work is disabled in performance runs.
- Cold-prefill versus cached output differences must be compared with the independent native control; token-count success alone is insufficient.

Current blockers and omissions should remain visible in reports. Full-paper-equivalent reproduction must not be claimed from these tests alone.

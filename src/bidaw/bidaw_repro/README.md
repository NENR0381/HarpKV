# Bidaw core reimplementation — CPU stage

Reference: FAST 2026, https://www.usenix.org/system/files/fast26-hu-shipeng.pdf

This is our independent implementation of the core ideas, not author code, not
a complete serving system, and not yet a valid end-to-end Bidaw baseline.

## Implemented mapping

- Section 3.2: separate preparing/ready queues; disk-HRRN response ratio
  `1 + wait / restore_bytes`; ready order uses original arrival; skip requests
  that do not fit the available GPU budget; explicit I/O completion transition.
- Section 3.3: byte-weighted unique-object reuse distances; per-user historical
  distributions; previous answer length lower-bound conditioning; historical
  ghost-cache bucket hit estimates; evict smallest predicted hit potential.
- Section 4: inclusive-cache metadata and protection of waiting/running users.
  Actual backing writes must finish before eviction is allowed.

## Explicit choices and limitations

The paper does not supply all operational constants. Bucket edges are supplied
by the caller, the first edge equals DRAM capacity and the final bucket is
treated as extreme. Lower bounds use exact answer lengths with at least four
samples, Tukey 1.5-IQR filtering, and filtered minima. Unseen answers use bound
zero. Unseen users use the global history; absent distributions fall back to
LRU via the insertion sequence. These are adaptation choices, not claimed
author defaults. No default performance-optimal bucket configuration is claimed.

The ghost consumes only an already closed historical prefix. It uses
farthest-next-access eviction with repeated eviction for variable-size objects;
this is a Belady-style heuristic for variable sizes, NOT a proven byte-optimal
oracle. It must never be trained on the evaluation suffix. WRD and ghost
implementations are correctness references, not scalable production code.

Objects represent user conversation histories. A block-cache integration must
account for shared prefixes, reference counts and byte ownership; per-block
scoring is not silently equivalent. `persistence_complete(user, generation)` rejects stale asynchronous acknowledgments.
The storage adapter must carry the current generation through every write.

## Pending before GPU evaluation

1. Versioned persistence acknowledgments, real storage I/O and capacity admission.
2. vLLM scheduler and offload adapter; synchronize readiness with real transfer
   completion, not HTTP launch order. Locking and failure/cancellation handling.
3. Training-window cadence and bounded historical statistics; no trace lookahead.
4. Mixed 256/16-token physical block allocator and transfer kernels from section 4.
5. For MHA, normalized-activation storage and reconstruction on a low-priority
   CUDA stream. For current GQA models, paper section 4 explicitly recommends
   storing KV instead; do not claim activation-storage benefit for these models.
6. CPU integration replay, then GPU correctness, persistence drain, allocation
   audit and matched baseline runs. No GPU experiments or performance numbers
   have been generated in this stage.

## Tests

From this directory: `python -m unittest -v test_core.py`.

Relevant same-scenario comparisons in Bidaw: vLLM, CachedAttention (ATC 2024),
FlashGen (ASPLOS 2025), queue-enhanced eviction, FIFO and LRU. Sparse attention
and distributed-only systems are outside the current reproduction scope.

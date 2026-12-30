# HarpKV: Rethinking Cross-Tier KV Cache Prioritization for LLM Serving

This repository provides the source code, baseline re-implementations, vLLM offloading patches, and benchmark runners for **HarpKV**, a cross-tier KV cache management framework that coordinates KV prioritization and restoration across GPU memory, host DRAM, and SSDs.

> **Internal naming note:** The codebase retains the internal development identifier `servicekv` in module paths, environment variables, and runner flags to preserve exact compatibility with the formal experiment scripts.

---

## 1. Overview

Tiered KV caching extends GPU prefix caching to host DRAM and local SSDs, but managing each storage tier independently leads to GPU prefix contention, DRAM displacement of reusable historical KV states, and SSD restoration tail latency. HarpKV coordinates retention and I/O scheduling across all three tiers using two lightweight cross-tier signals—the per-request **Protection Boundary** ($B_i$) and **Write Staging occupancy** ($u_t$)—and runs entirely in software on standard GPU/DRAM/SSD hardware.

---

## 2. Core Mechanisms

| Mechanism | Paper Section | Implementation |
| :--- | :---: | :--- |
| **Budget-Guided KV Demotion** (per-request Protection Boundary $B_i$, Leading/Trailing KV eviction, Promotion on hit, Ghost History EMA budget adaptation) | §4.2 | `src/servicekv_soft_demote_20261207/servicekv_latest/lite.py`, `hooks.py`, `parameter_hbm_observer.py` |
| **Priority-Aware DRAM Caching** (Unified LRU Cache, Fenwick-tree Reuse Distance tracker with P75 quantile, dynamic Retention Limit $L(t)$, Trailing-first retention and Candidate List replacement) | §4.3 | `src/servicekv_soft_demote_20261207/servicekv_latest/quota_controller.py`, `spec.py`, `hooks.py` |
| **Fine-grained SSD Reading** (task-level Read Sharding across parallel workers and staging-occupancy-driven Adaptive Write Control) | §4.4 | `src/servicekv_soft_demote_20261207/servicekv_latest/read_shards.py`, `adaptive_write.py` |

---

## 3. Repository Structure

```text
HarpKV/
├── README.md
├── LICENSE                                      # Apache License 2.0
├── requirements.lock.txt                        # Formal Python 3.12 / vLLM 0.33.0 / PyTorch 2.14.0 environment
├── DATASETS.sha256                              # SHA-256 checksums for all four preprocessed workloads
├── run.py                                       # Unified benchmark launcher (7 methods × 4 workloads)
├── observer.py                                  # Runtime metrics, cgroup, and GPU telemetry collector
├── queue_io_observer.py                         # Disk/CPU settle and runtime I/O observer
├── cleanup_shm.py                               # Unmapped /dev/shm KV pool cleanup helper
├── benchmark_runner_parameter_traceA_20261122.py
├── benchmark_runner_parameter_traceB_20261122.py
├── benchmark_runner_parameter_sharegpt_20261122.py
├── benchmark_runner_parameter_mooncake.py
├── benchmark_runner_bidaw_fixed_20261207.py
├── benchmark_runner_kvcache_wild_20261207.py
├── scripts/
│   └── apply_vllm_patches.py                    # Safe vLLM 0.33.0 patch installer / checker / restorer
├── patches/
│   └── vllm/v1/kv_offload/
│       ├── cpu/shared_offload_region.py
│       └── tiering/fs/manager.py
├── datasets/
│   ├── README.md                                # Dataset acquisition, preprocessing, and schema guide
│   ├── prepare_mooncake.py                      # Exact Mooncake Conversation preprocessing script
│   └── example.json                             # Minimal 4-request mock schema example
├── benchmarks/
│   ├── storage_read_parallelism.py              # Figure 6(a) read-parallelism microbenchmark
│   ├── storage_rw_contention.py                 # Figure 6(b) read-write contention microbenchmark
│   └── traceA_input_lengths.json                # 1,400 Trace A formal input lengths used by Fig. 6(b)
└── src/
    ├── servicekv_soft_demote_20261207/          # HarpKV core implementation
    ├── official_tiering_strict_20261208/        # Native vLLM three-tier baseline wrapper
    ├── bidaw_fixed_20261207/                    # BiDAW (FAST '26) re-implementation in vLLM
    ├── kvcache_wild_20261207/                   # KVCache-Wild (ATC '25) re-implementation in vLLM
    └── legacy_v2/
        └── client_source.py                     # Async HTTP/SSE streaming client used by runners
```

---

## 4. Requirements

The formal evaluation environment uses:

- **OS:** Linux with NVIDIA CUDA driver (evaluated on an NVIDIA RTX PRO 6000 96 GiB, PCIe 4.0)
- **Python / Frameworks:** Python 3.12, PyTorch 2.14.0 (CUDA 13.0), vLLM 0.33.0 (exact package pins in `requirements.lock.txt`)
- **Memory & Storage:** Sufficient host RAM for the DRAM KV cache (54 GiB for Trace A/B/ShareGPT; 72 GiB for Mooncake and Qwen3-32B) plus a mounted writable data volume (`--workdir`) on an O_DIRECT-capable SSD for KV cache storage and logs

---

## 5. Installation

```bash
# 1. Create virtual environment and install dependencies
python3.12 -m venv envs/serve
source envs/serve/bin/activate
pip install -r requirements.lock.txt

# 2. Verify and apply the two vLLM 0.33.0 KV offloading patches (creates .harpkv_orig.bak backups)
python3 scripts/apply_vllm_patches.py --dry-run
python3 scripts/apply_vllm_patches.py
python3 scripts/apply_vllm_patches.py --check
```

Download the model weights (`Qwen/Qwen3-14B` for primary experiments; `Qwen/Qwen3-32B` for scalability) to a data volume, e.g., `/mnt/data/models/Qwen3-14B`.

---

## 6. Dataset Preparation

See [`datasets/README.md`](datasets/README.md) for source links, preprocessing instructions (`datasets/prepare_mooncake.py`), JSON schema (`datasets/example.json`), and timestamp scaling details.

After placing `traceA.json`, `traceB.json`, `sharegpt.json`, and `mooncake.json` in `datasets/`, verify checksums:

```bash
sha256sum -c DATASETS.sha256
```

---

## 7. Quick Start

Inspect the resolved command and environment variables without a GPU, model weights, or datasets using `--dry-run`:

```bash
python3 run.py harpkv --dataset traceA --workdir /tmp/harpkv_dry --dry-run
```

Run the full **HarpKV** configuration on Trace A (Qwen3-14B, 18 GiB GPU / 54 GiB DRAM, 1,500 requests / 100 warmup):

```bash
python3 run.py harpkv \
  --dataset traceA --scale 2.5 \
  --model /mnt/data/models/Qwen3-14B \
  --workdir /mnt/data/harpkv_runs/traceA_harpkv
```

---

## 8. Reproducing Paper Experiments

### Primary Baselines & HarpKV (Qwen3-14B)

All methods share the same `run.py` interface and default per-workload capacities (`traceA`/`traceB`/`sharegpt`: 18/54 GiB; `mooncake`: 24/72 GiB):

```bash
# Native vLLM three-tier baseline (16R/16W)
python3 run.py vllm --dataset traceA --scale 2.5 \
  --model /mnt/data/models/Qwen3-14B --workdir /mnt/data/harpkv_runs/traceA_vllm

# BiDAW baseline (16R/16W, disk-HRRN + hit-potential eviction)
python3 run.py bidaw --dataset traceA --scale 2.5 \
  --model /mnt/data/models/Qwen3-14B --workdir /mnt/data/harpkv_runs/traceA_bidaw

# KVCache-Wild baseline (16R/16W, online reuse-rate & survival-curve prioritization)
python3 run.py wild --dataset traceA --scale 2.5 \
  --model /mnt/data/models/Qwen3-14B --workdir /mnt/data/harpkv_runs/traceA_wild

# Full HarpKV (4R/0W + Adaptive Write Control up to 8W, GPU Feedback, Priority Retention, Read Sharding)
python3 run.py harpkv --dataset traceA --scale 2.5 \
  --model /mnt/data/models/Qwen3-14B --workdir /mnt/data/harpkv_runs/traceA_harpkv
```

### Running Across All Four Workloads

| Workload | Default `--requests` / `--warmup` | Default `--hbm` / `--dram` | Evaluated `--scale` values |
| :--- | :---: | :---: | :--- |
| `traceA` | 1500 / 100 | 18 / 54 GiB | `3.0`, `2.5`, `2.25`, `2.0`, `1.75` |
| `traceB` | 3000 / 300 | 18 / 54 GiB | `5.0`, `4.5`, `4.0`, `3.5`, `3.25` |
| `sharegpt` | 1500 / 100 | 18 / 54 GiB | `0.55`, `0.45`, `0.4`, `0.35`, `0.30` |
| `mooncake` | 1000 / 100 | 24 / 72 GiB | `8.0`, `6.85`, `6.0`, `5.35` |

```bash
python3 run.py harpkv --dataset traceB   --scale 3.5  --model /mnt/data/models/Qwen3-14B --workdir /mnt/data/harpkv_runs/traceB_harpkv
python3 run.py harpkv --dataset sharegpt --scale 0.35 --model /mnt/data/models/Qwen3-14B --workdir /mnt/data/harpkv_runs/sharegpt_harpkv
python3 run.py harpkv --dataset mooncake --scale 6.0  --model /mnt/data/models/Qwen3-14B --workdir /mnt/data/harpkv_runs/mooncake_harpkv
```

### Model-Size Scalability (Qwen3-32B, Figure 17)

```bash
# Trace A with 24 GiB GPU / 72 GiB DRAM at 0.51 req/s (scale=6.5) and 0.67 req/s (scale=5.0)
python3 run.py harpkv --dataset traceA --scale 6.5 --hbm 24 --dram 72 \
  --model /mnt/data/models/Qwen3-32B --workdir /mnt/data/harpkv_runs/32b_s6.5_harpkv
python3 run.py harpkv --dataset traceA --scale 5.0 --hbm 24 --dram 72 \
  --model /mnt/data/models/Qwen3-32B --workdir /mnt/data/harpkv_runs/32b_s5.0_harpkv
```

### Outputs and Extracting Metrics

Each run writes outputs to `<workdir>/runs/<run_id>/`:
- **`requests.jsonl`**: Per-request records with `phase` (`"warmup"` or `"measurement"`), `TTFT_ms`, `TPOT_ms`, `ITL_ms`, and `usage`. Compute **Mean TTFT** and **P99 TTFT** over all `"measurement"` records.
- **`events.jsonl`**: Periodic and end-of-run snapshots containing `counts.h2d_consumed_blocks` and `counts.ssd_read_blocks` (multiply by block size `2.5 MiB / 1024` for Qwen3-14B BF16 to obtain **H2D Transfer Volume** and **SSD Read Volume** in GiB), along with `hbm`, `read_shards`, and `adaptive_write` counters.
- **`metrics_final.txt` / `metrics_trace_start.txt`**: vLLM Prometheus metric snapshots for prefix cache hits and offloading statistics.

---

## 9. Ablation Studies

All three ablation configurations are directly supported by `run.py`:

```bash
# Demotion-only (§4.2: A1, GPU Feedback=1, Priority Retention=0, 16R/16W)
python3 run.py demotion_only --dataset traceA --scale 2.5 \
  --model /mnt/data/models/Qwen3-14B --workdir /mnt/data/harpkv_runs/traceA_demotion_only

# Demotion + DRAM (§4.2–§4.3: A3, GPU Feedback=1, Priority Retention=1, 16R/16W)
python3 run.py demotion_dram --dataset traceA --scale 2.5 \
  --model /mnt/data/models/Qwen3-14B --workdir /mnt/data/harpkv_runs/traceA_demotion_dram

# vLLM + IO (§4.4 only: A0, Force Read Shards=1, Adaptive Write=1, 4R/0W)
python3 run.py vllm_io --dataset traceA --scale 2.5 \
  --model /mnt/data/models/Qwen3-14B --workdir /mnt/data/harpkv_runs/traceA_vllm_io
```

Sensitivity parameters can be overridden via `--set`, e.g., `--set SERVICEKV_RESERVE_QUANTILE=0.50`, `--set SERVICEKV_READ_FANOUT=2`, `--set SERVICEKV_SPLIT_THRESHOLD=64`, or `--set SERVICEKV_HBM_RETENTION_TOKENS=1024`.

---

## 10. Storage Microbenchmarks

Both Figure 6 microbenchmarks write to isolated output directories by default (`results_read_parallelism/` and `results_rw_contention/`):

```bash
# Figure 6(a): Read parallelism across 40–1,280 MiB restorations (pass --dry for an in-memory check)
python3 benchmarks/storage_read_parallelism.py --work-dir /mnt/data/microbench_read

# Figure 6(b): Foreground read vs. background write contention (uses bundled traceA_input_lengths.json)
python3 benchmarks/storage_rw_contention.py --work-dir /mnt/data/microbench_rw
```

---

## 11. License

This repository is licensed under the [Apache License 2.0](LICENSE).

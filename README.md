# HarpKV: Rethinking Cross-Tier KV Cache Prioritization for LLM Serving

This repository contains the reference implementation, baseline re-implementations, vLLM patches, and benchmark runners for **HarpKV**, a cross-tier KV cache management framework that coordinates KV prioritization and restoration across GPU memory, host DRAM, and SSDs.

> **Note on internal naming:** The codebase uses the internal development name `servicekv` for CLI flags, environment variables, and module paths.

---

## Core Mechanisms & Code Mapping

| Paper Section | Mechanism | Key Source Files |
| :--- | :--- | :--- |
| **§4.2** | **Budget-Guided KV Demotion** (per-request Protection Boundary $B_i$, Trailing/Leading KV eviction, Ghost History EMA adaptation) | `src/servicekv_soft_demote_20261207/servicekv_latest/lite.py`, `hooks.py`, `parameter_hbm_observer.py` |
| **§4.3** | **Priority-Aware DRAM Caching** (Unified LRU Cache, Fenwick-tree Reuse Distance tracker, dynamic Retention Limit $L(t)$, Candidate List replacement) | `src/servicekv_soft_demote_20261207/servicekv_latest/quota_controller.py`, `spec.py`, `hooks.py` |
| **§4.4** | **Fine-grained SSD Reading** (task-level Read Sharding & Write Staging occupancy-driven Adaptive Write Control) | `src/servicekv_soft_demote_20261207/servicekv_latest/read_shards.py`, `adaptive_write.py`, `write_cap.py` |
| **§5.1** | **vLLM 0.33.0 Three-Tier Offloading Patches** | `patches/vllm/v1/kv_offload/cpu/shared_offload_region.py`, `patches/vllm/v1/kv_offload/tiering/fs/manager.py` |
| **§5.1** | **Compared Baselines** (re-implemented in the same vLLM three-tier framework) | `src/official_tiering_strict_20261208/`, `src/bidaw_fixed_20261207/`, `src/kvcache_wild_20261207/` |
| **§3.3** | **Storage Microbenchmarks** (Figure 6a read parallelism & Figure 6b read-write contention) | `benchmarks/storage_read_parallelism.py`, `benchmarks/storage_rw_contention.py` |

---

## Repository Structure

```text
HarpKV/
├── README.md
├── LICENSE
├── requirements.lock.txt                        # Python 3.12 / vLLM 0.33.0 / PyTorch 2.14.0 lockfile
├── DATASETS.sha256                              # Checksums for preprocessed trace inputs
├── run.py                                       # Unified benchmark launcher
├── queue_io_observer.py                         # I/O and queue telemetry observer
├── cleanup_shm.py                               # Shared memory cleanup helper
├── benchmark_runner_parameter_traceA_20261122.py
├── benchmark_runner_parameter_traceB_20261122.py
├── benchmark_runner_parameter_sharegpt_20261122.py
├── benchmark_runner_parameter_mooncake.py
├── benchmark_runner_bidaw_fixed_20261207.py
├── benchmark_runner_kvcache_wild_20261207.py
├── patches/
│   └── vllm/v1/kv_offload/                      # Modified vLLM 0.33.0 offloading files
├── benchmarks/
│   ├── storage_read_parallelism.py              # Fig. 6(a) microbenchmark
│   └── storage_rw_contention.py                 # Fig. 6(b) microbenchmark
└── src/
    ├── servicekv_soft_demote_20261207/          # HarpKV core implementation
    ├── official_tiering_strict_20261208/        # Native vLLM three-tier baseline
    ├── bidaw_fixed_20261207/                    # BiDAW (FAST '26) re-implementation
    ├── kvcache_wild_20261207/                   # KVCache-Wild (ATC '25) re-implementation
    └── legacy_v2/                               # Shared hooks, telemetry, and client utilities
```

---

## Environment Setup

1. **System Requirements**
   - Linux with an NVIDIA GPU (evaluated on an NVIDIA RTX PRO 6000 96 GiB, PCIe 4.0)
   - Python 3.12, CUDA 13.0, PyTorch 2.14.0, vLLM 0.33.0 (see `requirements.lock.txt`)
   - Sufficient host RAM for the configured DRAM cache (default: 54 GiB for Trace A/B/ShareGPT; 72 GiB for Mooncake and Qwen3-32B) and a mounted writable data volume for SSD KV storage

2. **Install Dependencies & Apply vLLM Patches**
   ```bash
   python3.12 -m venv envs/serve
   source envs/serve/bin/activate
   pip install -r requirements.lock.txt
   ```
   Copy the two patched files under `patches/vllm/v1/kv_offload/` into your installed `vllm/v1/kv_offload/` package directory inside `envs/serve/lib/python3.12/site-packages/`.

3. **Download Models & Prepare Workloads**
   - Download `Qwen/Qwen3-14B` (primary experiments) and optionally `Qwen/Qwen3-32B` (scalability) to a data volume (e.g., `/mnt/data/models/Qwen3-14B`).
   - Place the preprocessed JSON trace files (`traceA.json`, `traceB.json`, `sharegpt.json`, `mooncake.json`) under `datasets/`. Original public traces:
     - **Trace A & Trace B**: Alibaba Cloud Qwen-Bailian Anonymous Dataset (`alibaba-edu/qwen-bailian-usagetraces-anon`)
     - **ShareGPT**: `https://sharegpt.com/`
     - **Mooncake Conversation**: Mooncake FAST '25 trace

---

## Running Experiments

Use `run.py` to launch any configuration on Trace A, Trace B, or ShareGPT (add `--dry-run` first to inspect the resolved command and environment variables without starting vLLM):

```bash
# HarpKV (full system: §4.2–§4.4) on Trace A with Qwen3-14B (18 GiB GPU / 54 GiB DRAM)
python3 run.py servicekv \
  --dataset traceA --hbm 18 --dram 54 --adaptive-write \
  --model /mnt/data/models/Qwen3-14B --workdir /mnt/data/harpkv_runs

# Native vLLM three-tier baseline
python3 run.py official_tiering \
  --dataset traceA --hbm 18 --dram 54 \
  --model /mnt/data/models/Qwen3-14B --workdir /mnt/data/harpkv_runs

# BiDAW baseline
python3 run.py bidaw \
  --dataset traceA --hbm 18 --dram 54 \
  --model /mnt/data/models/Qwen3-14B --workdir /mnt/data/harpkv_runs

# KVCache-Wild baseline
python3 run.py wild \
  --dataset traceA --hbm 18 --dram 54 \
  --model /mnt/data/models/Qwen3-14B --workdir /mnt/data/harpkv_runs
```

### Ablation Controls (`--set`)
- **Demotion-only (§4.2)**: pass `--set SERVICEKV_ABLATION_ARM=A1 --read-workers 16 --write-workers 16` (without `--adaptive-write`)
- **Demotion + DRAM (§4.2–§4.3)**: pass `--set SERVICEKV_ABLATION_ARM=A3 --read-workers 16 --write-workers 16` (without `--adaptive-write`)
- **vLLM + IO (§4.4)**: run `servicekv` with `--set SERVICEKV_ABLATION_ARM=A7 --adaptive-write` (or `--set SERVICEKV_FORCE_READ_SHARDS=1`)
- **Mooncake**: invoke `benchmark_runner_parameter_mooncake.py` with `--hbm-gib 24 --dram-gib 72 --dataset-path datasets/mooncake.json`

### Storage Microbenchmarks (Figure 6)
```bash
python3 benchmarks/storage_read_parallelism.py
python3 benchmarks/storage_rw_contention.py
```

---

## License

This project is released under the [Apache License 2.0](LICENSE).

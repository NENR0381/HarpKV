# HarpKV: Rethinking Cross-Tier KV Cache Prioritization for LLM Serving

Reference implementation, baseline re-implementations, vLLM offloading patches, and benchmark runners for **HarpKV**, a cross-tier KV cache management framework coordinating GPU memory, host DRAM, and SSDs.

---

## 1. Overview

HarpKV coordinates KV cache retention and restoration across three storage tiers through three mechanisms:

| Mechanism | Paper Section | Key Implementation Files |
| :--- | :---: | :--- |
| **Budget-Guided KV Demotion** | §4.2 | `src/harpkv/lite.py`, `src/harpkv/hooks.py`, `src/harpkv/parameter_hbm_observer.py` |
| **Priority-Aware DRAM Caching** | §4.3 | `src/harpkv/quota_controller.py`, `src/harpkv/spec.py`, `src/harpkv/hooks.py` |
| **Fine-grained SSD Reading** | §4.4 | `src/harpkv/read_shards.py`, `src/harpkv/adaptive_write.py` |

Note: Internal environment variables retain the `SERVICEKV_` prefix for compatibility with the formal experiment scripts.

---

## 2. Repository Structure

```text
HarpKV/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.lock.txt
├── DATASETS.sha256
├── run.py                                  # Unified launcher (7 methods x 4 workloads)
├── src/
│   ├── harpkv/                             # HarpKV core mechanisms (§4.2-§4.4)
│   ├── bidaw/                              # BiDAW (FAST '26) baseline in vLLM
│   ├── kvcache_wild/                       # KVCache-Wild (ATC '25) baseline in vLLM
│   ├── vllm_baseline/                      # Native vLLM three-tier baseline wrapper
│   └── common/                             # Client, telemetry observer, and shm cleanup
├── patches/
│   └── vllm/v1/kv_offload/                 # Required vLLM 0.33.0 offloading patches
├── benchmarks/
│   ├── runners/
│   │   ├── run_tiering.py                  # Runner for vLLM, HarpKV, and ablations
│   │   ├── run_bidaw.py                    # Runner for BiDAW
│   │   └── run_kvcache_wild.py             # Runner for KVCache-Wild
│   ├── storage_read_parallelism.py         # Figure 6(a) microbenchmark
│   ├── storage_rw_contention.py            # Figure 6(b) microbenchmark
│   └── traceA_input_lengths.json           # 1,400 Trace A input lengths for Fig. 6(b)
├── datasets/
│   ├── README.md                           # Dataset acquisition and schema guide
│   ├── prepare_mooncake.py                 # Mooncake Conversation preprocessing script
│   └── example.json                        # Minimal 4-request schema example
└── scripts/
    ├── apply_vllm_patches.py               # Safe vLLM 0.33.0 patch installer / checker
    └── summarize_results.py                # Extract TTFT and byte volumes to CSV
```

---

## 3. Installation

Evaluated on Linux with Python 3.12, PyTorch 2.14.0 (CUDA 13.0), vLLM 0.33.0, an NVIDIA RTX PRO 6000 (96 GiB), and an O_DIRECT-capable SSD data volume.

```bash
python3.12 -m venv envs/serve
source envs/serve/bin/activate
pip install -r requirements.lock.txt

# Apply the two vLLM 0.33.0 KV offloading patches (creates .harpkv_orig.bak backups)
python3 scripts/apply_vllm_patches.py --dry-run
python3 scripts/apply_vllm_patches.py
python3 scripts/apply_vllm_patches.py --check
```

Download `Qwen/Qwen3-14B` (primary experiments) and optionally `Qwen/Qwen3-32B` (scalability) to a local data volume (e.g., `/mnt/data/models/Qwen3-14B`).

---

## 4. Dataset Preparation

See [`datasets/README.md`](datasets/README.md) for public trace sources, preprocessing details (`datasets/prepare_mooncake.py`), timestamp scaling, and the JSON schema (`datasets/example.json`). After placing `traceA.json`, `traceB.json`, `sharegpt.json`, and `mooncake.json` in `datasets/`, verify checksums:

```bash
sha256sum -c DATASETS.sha256
```

---

## 5. Quick Start

Inspect the resolved command and environment variables without a GPU, model, or dataset:

```bash
python3 run.py harpkv --dataset traceA --workdir /tmp/harpkv_dry --dry-run
```

Run full **HarpKV** on Trace A (Qwen3-14B, 18 GiB GPU / 54 GiB DRAM, 1,500 requests / 100 `trace_warmup`):

```bash
python3 run.py harpkv --dataset traceA --scale 2.5 \
  --model /mnt/data/models/Qwen3-14B \
  --workdir /mnt/data/harpkv_runs/traceA_harpkv
```

---

## 6. Reproducing Experiments

### Workloads and Default Capacities (Qwen3-14B)

| Workload | `--requests` / `--warmup` | `--hbm` / `--dram` | Evaluated `--scale` Values |
| :--- | :---: | :---: | :--- |
| `traceA` | 1500 / 100 | 18 / 54 GiB | `3.0`, `2.5`, `2.25`, `2.0`, `1.75` |
| `traceB` | 3000 / 300 | 18 / 54 GiB | `5.0`, `4.5`, `4.0`, `3.5`, `3.25` |
| `sharegpt` | 1500 / 100 | 18 / 54 GiB | `0.55`, `0.45`, `0.4`, `0.35`, `0.30` |
| `mooncake` | 1000 / 100 | 24 / 72 GiB | `8.0`, `6.85`, `6.0`, `5.35` |

### Seven Compared Methods

```bash
# 1. Native vLLM three-tier baseline (16R/16W)
python3 run.py vllm --dataset traceA --scale 2.5 --model /mnt/data/models/Qwen3-14B --workdir /mnt/data/runs/vllm

# 2. BiDAW baseline (16R/16W, disk-HRRN + hit-potential eviction)
python3 run.py bidaw --dataset traceA --scale 2.5 --model /mnt/data/models/Qwen3-14B --workdir /mnt/data/runs/bidaw

# 3. KVCache-Wild baseline (16R/16W, reuse-rate + survival-curve prioritization)
python3 run.py wild --dataset traceA --scale 2.5 --model /mnt/data/models/Qwen3-14B --workdir /mnt/data/runs/wild

# 4. Demotion-only (§4.2: A1, GPU Feedback=1, Priority Retention=0, 16R/16W)
python3 run.py demotion_only --dataset traceA --scale 2.5 --model /mnt/data/models/Qwen3-14B --workdir /mnt/data/runs/demotion_only

# 5. Demotion + DRAM (§4.2-§4.3: A3, GPU Feedback=1, Priority Retention=1, 16R/16W)
python3 run.py demotion_dram --dataset traceA --scale 2.5 --model /mnt/data/models/Qwen3-14B --workdir /mnt/data/runs/demotion_dram

# 6. vLLM + IO (§4.4 only: A0, Force Read Shards=1, Adaptive Write=1, 4R/0W)
python3 run.py vllm_io --dataset traceA --scale 2.5 --model /mnt/data/models/Qwen3-14B --workdir /mnt/data/runs/vllm_io

# 7. Full HarpKV (§4.2-§4.4: A4, GPU Feedback=1, Priority Retention=1, Read Sharding, Adaptive Write, 4R/0W)
python3 run.py harpkv --dataset traceA --scale 2.5 --model /mnt/data/models/Qwen3-14B --workdir /mnt/data/runs/harpkv
```

To run other workloads, set `--dataset` to `traceB`, `sharegpt`, or `mooncake` (or pass `--dataset-path <path>` to use a custom JSON file). Sensitivity parameters can be overridden with `--set KEY=VAL` (e.g., `SERVICEKV_RESERVE_QUANTILE=0.50`, `SERVICEKV_READ_FANOUT=2`, `SERVICEKV_SPLIT_THRESHOLD=64`).

### Model-Size Scalability (Qwen3-32B)

```bash
python3 run.py harpkv --dataset traceA --scale 6.5 --hbm 24 --dram 72 \
  --model /mnt/data/models/Qwen3-32B --workdir /mnt/data/runs/32b_s6.5_harpkv
python3 run.py harpkv --dataset traceA --scale 5.0 --hbm 24 --dram 72 \
  --model /mnt/data/models/Qwen3-32B --workdir /mnt/data/runs/32b_s5.0_harpkv
```

### Storage Microbenchmarks (Figure 6)

```bash
python3 benchmarks/storage_read_parallelism.py --work-dir /mnt/data/microbench_read
python3 benchmarks/storage_rw_contention.py --work-dir /mnt/data/microbench_rw
```

### Output Structure and Metric Extraction

All seven methods write outputs to `<workdir>/runs/<run_id>/`, containing:
- `requests.jsonl`: Per-request latency records tagged with `phase` (`compile_warmup`, `trace_warmup`, or `measurement`).
- `metrics_trace_start.txt` and `metrics_final.txt`: vLLM Prometheus snapshots taken before and after trace replay.
- `config.json`, `arrival_plan.json`, `server.log`, and (for HarpKV/ablations) `events.jsonl`.

Use `scripts/summarize_results.py` to extract **Mean TTFT**, **P99 TTFT** (over `measurement` requests), **H2D Transfer Volume** (`vllm:kv_offload_total_bytes_total{transfer_type="CPU_to_GPU"}` delta / $1024^3$), and **SSD Read Volume** (`vllm:kv_offload_tiering_read_bytes_total{tier="1:fs"}` delta / $1024^3$):

```bash
python3 scripts/summarize_results.py /mnt/data/runs --output summary.csv
```

---

## 7. License

This repository is licensed under the [Apache License 2.0](LICENSE).

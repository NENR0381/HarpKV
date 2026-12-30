# Dataset Preparation

HarpKV is evaluated on four public workloads. Raw trace files and model weights are not redistributed in this repository; follow the instructions below to obtain and prepare each workload, then verify checksums against [`DATASETS.sha256`](../DATASETS.sha256).

## 1. Source Datasets

| Workload | Public Source | Raw File | Formal Replay Settings |
| :--- | :--- | :--- | :--- |
| **Trace A** | Alibaba Cloud Qwen-Bailian Anonymous Dataset (`https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon`) | Trace A (`qwen_traceA_blksz_16.jsonl`) | 1,500 requests (100 warmup + 1,400 formal), `max_model_len=20480` |
| **Trace B** | Alibaba Cloud Qwen-Bailian Anonymous Dataset (`https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon`) | Trace B (`qwen_traceB_blksz_16.jsonl`) | 3,000 requests (300 warmup + 2,700 formal), `max_model_len=20480` |
| **ShareGPT** | ShareGPT (`https://sharegpt.com/`) | Multi-turn dialogue export | 1,500 requests (100 warmup + 1,400 formal), `max_model_len=20480` |
| **Mooncake** | Mooncake Conversation Trace (`https://github.com/kvcache-ai/Mooncake`, FAST '25) | `conversation_trace.jsonl` (12,031 rows, SHA-256 `b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df`) | 1,000 requests (100 warmup + 900 formal), `max_model_len=20480` |

## 2. Preparing Mooncake (`datasets/prepare_mooncake.py`)

The exact preprocessing script used in the formal paper experiments is included at `datasets/prepare_mooncake.py`:

```bash
# Place conversation_trace.jsonl in <MOONCAKE_DIR>
python3 datasets/prepare_mooncake.py <MOONCAKE_DIR>
cp <MOONCAKE_DIR>/datasets/mooncake.json datasets/mooncake.json
```

How `prepare_mooncake.py` works:
- Verifies the SHA-256 checksum of `conversation_trace.jsonl` (12,031 chronological records, 512-token hash blocks).
- Filters records with `input_length > 0`, `output_length > 0`, and `input_length + output_length <= 20480`, taking the first 1,000 matching requests.
- Reconstructs deterministic token IDs per 512-token block using `random.Random(hash_id)` drawing 512 integers in `[1000, 130000)`, then truncates to `input_length`. Because identical `hash_id` values map deterministically to identical token sequences, prefix-sharing and multi-turn reuse patterns are preserved exactly.
- Normalizes timestamps to seconds relative to the first selected request: `(timestamp - first_timestamp) / 1000`.

## 3. Preparing Trace A, Trace B, and ShareGPT

The original standalone preprocessing scripts for Trace A, Trace B, and ShareGPT were run prior to migrating the bundle onto the evaluation server and are not present as standalone scripts on the server. Their verified output format and exact properties are documented below:

- **Trace A (`datasets/traceA.json`, 2,000 records; first 1,500 replayed)**:
  - Reconstructed from Alibaba Qwen-Bailian 16-token `hash_ids` sequences (`qwen_traceA_blksz_16.jsonl`) with deterministic per-block token ID generation so matching block hashes produce identical `prompt_token_ids`, preserving prefix sharing across turns and sessions.
  - Filtered to `input_length + output_length <= 20480`; timestamps in seconds relative to index 0 (`t[100]=36.188s`, `t[1499]=456.295s`, raw formal span `420.107s`).
- **Trace B (`datasets/traceB.json`, 3,000 records; all 3,000 replayed)**:
  - Reconstructed from Alibaba Qwen-Bailian Trace B (`qwen_traceB_blksz_16.jsonl`) with deterministic block-hash-to-token mapping preserving heavy cross-request prefix sharing.
  - Timestamps in seconds relative to index 0 (`t[300]` to `t[2999]` raw formal span `104.236s`).
- **ShareGPT (`datasets/sharegpt.json`, 1,500 records; all 1,500 replayed)**:
  - Multi-turn dialogues tokenized with the Qwen3 tokenizer (`prompt_token_ids`), with within-session multi-turn history appended per turn and Poisson inter-arrival timestamps (`t[100]` to `t[1499]` raw formal span `1484.615s`).

## 4. Timestamp Scaling and Arrival Rates

During replay, each request's scheduled arrival time is linearly scaled by `--time-scale s`:

```text
scheduled_time_i = timestamp_i * s
```

Thus, a **smaller** `--time-scale` produces a **higher** arrival rate (`req/s = N_formal / (raw_formal_span * s)`).

## 5. JSON Input Schema

Each dataset file (`datasets/<workload>.json`) is a JSON array of request objects (see [`datasets/example.json`](example.json) for a minimal 4-request mock example):

| Field | Type | Description |
| :--- | :--- | :--- |
| `source_index` | `int` | Sequential index in the preprocessed trace |
| `timestamp` | `float` | Relative arrival time in seconds (scaled by `--time-scale`) |
| `prompt_token_ids` | `list[int]` | Pretokenized input token IDs sent to vLLM |
| `output_length` | `int` | Target number of generated output tokens (`max_tokens`) |
| `prompt_sha256` | `str` | SHA-256 checksum of `prompt_token_ids` |
| `chat_id` | `int` or `str` | Session / prefix-group identifier |
| `parent_chat_id` | `int` | Parent session ID (`-1` if root) |
| `turn` | `int` | Turn index within the session |
| `type` | `str` | Workload request category (`text`, `api`, etc.) |

## 6. Verification

After placing the four dataset files in `datasets/`, verify integrity from the repository root:

```bash
sha256sum -c DATASETS.sha256
```

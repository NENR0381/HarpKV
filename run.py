#!/usr/bin/env python3
"""Unified launcher for HarpKV and all compared methods across four workloads."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
DEFAULT_PY = ROOT / 'envs/serve/bin/python'

# Seven paper methods plus backwards-compatible aliases
METHOD_ALIASES = {
    'vllm': 'official_tiering',
    'official_tiering': 'official_tiering',
    'bidaw': 'bidaw',
    'wild': 'wild',
    'kvcache_wild': 'wild',
    'demotion_only': 'demotion_only',
    'demotion_dram': 'demotion_dram',
    'vllm_io': 'vllm_io',
    'harpkv': 'harpkv',
    'servicekv': 'harpkv',
    'lmcache': 'lmcache',
}

# Paper default configurations per workload (Qwen3-14B BF16)
WORKLOAD_DEFAULTS = {
    'traceA':   dict(scale=2.5,  requests=1500, warmup=100, hbm=18.0, dram=54.0),
    'traceB':   dict(scale=3.5,  requests=3000, warmup=300, hbm=18.0, dram=54.0),
    'sharegpt': dict(scale=0.35, requests=1500, warmup=100, hbm=18.0, dram=54.0),
    'mooncake': dict(scale=6.0,  requests=1000, warmup=100, hbm=24.0, dram=72.0),
}

SERVICEKV_BASED_METHODS = {'harpkv', 'demotion_only', 'demotion_dram', 'vllm_io'}
IO_OPT_METHODS = {'harpkv', 'vllm_io'}


def main():
    p = argparse.ArgumentParser(
        description='Run HarpKV and baseline KV caching benchmarks across Trace A, Trace B, ShareGPT, and Mooncake.'
    )
    p.add_argument('method', choices=tuple(METHOD_ALIASES.keys()))
    p.add_argument('--dataset', choices=tuple(WORKLOAD_DEFAULTS.keys()), default='traceA')
    p.add_argument('--dataset-path', type=Path, default=None, help='Optional override path to dataset JSON')
    p.add_argument('--scale', type=float, default=None, help='Inter-arrival time scale factor')
    p.add_argument('--workdir', type=Path, required=True, help='Output and KV cache directory (separate data volume)')
    p.add_argument('--model', type=Path, default=ROOT / 'models/Qwen3-14B', help='Path to local model directory')
    p.add_argument('--requests', type=int, default=None, help='Total requests including warmup')
    p.add_argument('--warmup', type=int, default=None, help='Number of warmup requests')
    p.add_argument('--hbm', type=float, default=None, help='GPU memory KV cache budget (GiB)')
    p.add_argument('--dram', type=float, default=None, help='Host DRAM KV cache budget (GiB)')
    p.add_argument('--max-model-len', type=int, default=20480, help='Maximum sequence length')
    p.add_argument('--port', type=int, default=8994)
    p.add_argument('--read-workers', type=int, default=None)
    p.add_argument('--write-workers', type=int, default=None)
    p.add_argument('--adaptive-write', action='store_true',
                   help='Force-enable Adaptive Write Control (already enabled by default for harpkv and vllm_io)')
    p.add_argument('--no-adaptive-write', action='store_true',
                   help='Disable Adaptive Write Control for sensitivity testing')
    p.add_argument('--python', type=Path, default=None, help='Python interpreter for runner subprocess')
    p.add_argument('--set', action='append', default=[], help='Override env KEY=VAL')
    p.add_argument('--dry-run', action='store_true',
                   help='Print resolved command and environment without launching vLLM (works without GPU/datasets)')
    a = p.parse_args()

    canonical = METHOD_ALIASES[a.method]
    defaults = WORKLOAD_DEFAULTS[a.dataset]
    scale = defaults['scale'] if a.scale is None else a.scale
    requests = defaults['requests'] if a.requests is None else a.requests
    warmup = defaults['warmup'] if a.warmup is None else a.warmup
    hbm = defaults['hbm'] if a.hbm is None else a.hbm
    dram = defaults['dram'] if a.dram is None else a.dram

    work = a.workdir.resolve()
    model = a.model.resolve()
    dataset = (a.dataset_path if a.dataset_path is not None else ROOT / 'datasets' / f'{a.dataset}.json').resolve()
    py_bin = a.python.resolve() if a.python is not None else (DEFAULT_PY if DEFAULT_PY.exists() else Path(sys.executable))

    missing = []
    total = None
    if dataset.is_file():
        total = len(json.loads(dataset.read_text(encoding='utf-8')))
    else:
        missing.append(f'dataset JSON not found: {dataset}')
    if not (model / 'config.json').is_file() or not any(model.glob('*.safetensors')):
        missing.append(f'model weights/config not found: {model}')
    if a.python is None and not DEFAULT_PY.is_file():
        missing.append(f'virtualenv python not found (using {py_bin}): {DEFAULT_PY}')

    if not (scale > 0 and 0 <= warmup < requests and hbm > 0 and dram > 0 and 0 < a.port < 65536):
        p.error('invalid scale, request count, warmup, memory budget or port')
    if total is not None and requests > total:
        p.error(f'--requests ({requests}) exceeds dataset length ({total})')
    if a.adaptive_write and a.no_adaptive_write:
        p.error('cannot pass both --adaptive-write and --no-adaptive-write')
    if a.adaptive_write and canonical not in SERVICEKV_BASED_METHODS:
        p.error('--adaptive-write is only available for HarpKV/ablation methods')

    runner_mode = 'servicekv' if canonical in SERVICEKV_BASED_METHODS else canonical
    if canonical in ('bidaw', 'wild'):
        name = 'bidaw_fixed' if canonical == 'bidaw' else 'kvcache_wild'
        runner = ROOT / f'benchmark_runner_{name}_20261207.py'
        flags = ['--mode', 'bidaw', '--dataset-path', str(dataset)]
    elif a.dataset == 'mooncake':
        runner = ROOT / 'benchmark_runner_parameter_mooncake.py'
        flags = ['--mode', runner_mode, '--dataset-path', str(dataset)]
    else:
        runner = ROOT / f'benchmark_runner_parameter_{a.dataset}_20261122.py'
        flags = ['--mode', runner_mode]

    tag = f'{a.dataset}_{canonical}_{time.time_ns()}'
    cmd = [
        str(py_bin), str(runner), *flags,
        '--run-id', tag,
        '--requests', str(requests),
        '--trace-warmup', str(warmup),
        '--hbm-gib', str(hbm),
        '--dram-gib', str(dram),
        '--time-scale', str(scale),
        '--port', str(a.port),
        '--max-model-len', str(a.max_model_len),
        '--cleanup-cache',
    ]

    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith(('SERVICEKV_', 'BIDAW_', 'WA_', 'LMCACHE_', 'PYTHONPATH'))
    }

    default_read = 4 if canonical in IO_OPT_METHODS else 16
    default_write = 0 if canonical in IO_OPT_METHODS else 16
    read = default_read if a.read_workers is None else a.read_workers
    write = default_write if a.write_workers is None else a.write_workers
    if read <= 0 or write < 0:
        p.error('worker counts must be nonnegative and read workers must be positive')

    cfg = dict(
        SERVICEKV_PACKAGE_WORK=str(work),
        SERVICEKV_PACKAGE_MODEL=str(model),
        SERVICEKV_NATIVE_READ_THREADS=str(read),
        SERVICEKV_NATIVE_WRITE_THREADS=str(write),
        OMP_NUM_THREADS='1',
        PYTHONDONTWRITEBYTECODE='1',
    )
    if a.dataset == 'mooncake':
        cfg['SERVICEKV_SSD_MAX_GIB'] = '300'

    if canonical == 'harpkv':
        cfg.update(
            SERVICEKV_ABLATION_ARM='A4',
            SERVICEKV_GPU_FEEDBACK='1',
            SERVICEKV_PRIORITY_RETENTION='1',
            SERVICEKV_DRAM_OVERFLOW='0',
            SERVICEKV_RESERVE_QUANTILE='0.75',
            SERVICEKV_HBM_RETENTION_TOKENS='512',
            SERVICEKV_HBM_SOFT_DEMOTE='1',
            SERVICEKV_BACKPRESSURE_WAIT='1',
            SERVICEKV_READ_FANOUT=str(min(read, 4)),
            SERVICEKV_SPLIT_THRESHOLD='128',
            SERVICEKV_EXTRA_OBSERVATION='1',
        )
        if not a.no_adaptive_write:
            cfg.update(SERVICEKV_ADAPTIVE_WRITE='1', SERVICEKV_ADAPTIVE_W_MAX='8')
    elif canonical == 'demotion_only':
        cfg.update(
            SERVICEKV_ABLATION_ARM='A1',
            SERVICEKV_GPU_FEEDBACK='1',
            SERVICEKV_PRIORITY_RETENTION='0',
            SERVICEKV_DRAM_OVERFLOW='0',
            SERVICEKV_HBM_RETENTION_TOKENS='512',
            SERVICEKV_HBM_SOFT_DEMOTE='1',
            SERVICEKV_BACKPRESSURE_WAIT='1',
            SERVICEKV_EXTRA_OBSERVATION='1',
        )
        if a.adaptive_write:
            cfg.update(SERVICEKV_ADAPTIVE_WRITE='1', SERVICEKV_ADAPTIVE_W_MAX='8')
    elif canonical == 'demotion_dram':
        cfg.update(
            SERVICEKV_ABLATION_ARM='A3',
            SERVICEKV_GPU_FEEDBACK='1',
            SERVICEKV_PRIORITY_RETENTION='1',
            SERVICEKV_DRAM_OVERFLOW='0',
            SERVICEKV_RESERVE_QUANTILE='0.75',
            SERVICEKV_HBM_RETENTION_TOKENS='512',
            SERVICEKV_HBM_SOFT_DEMOTE='1',
            SERVICEKV_BACKPRESSURE_WAIT='1',
            SERVICEKV_EXTRA_OBSERVATION='1',
        )
        if a.adaptive_write:
            cfg.update(SERVICEKV_ADAPTIVE_WRITE='1', SERVICEKV_ADAPTIVE_W_MAX='8')
    elif canonical == 'vllm_io':
        cfg.update(
            SERVICEKV_ABLATION_ARM='A0',
            SERVICEKV_FORCE_READ_SHARDS='1',
            SERVICEKV_GPU_FEEDBACK='0',
            SERVICEKV_PRIORITY_RETENTION='0',
            SERVICEKV_DRAM_OVERFLOW='0',
            SERVICEKV_BACKPRESSURE_WAIT='1',
            SERVICEKV_READ_FANOUT=str(min(read, 4)),
            SERVICEKV_SPLIT_THRESHOLD='128',
            SERVICEKV_EXTRA_OBSERVATION='1',
        )
        if not a.no_adaptive_write:
            cfg.update(SERVICEKV_ADAPTIVE_WRITE='1', SERVICEKV_ADAPTIVE_W_MAX='8')
    elif canonical == 'official_tiering' and a.dataset != 'traceA':
        cfg['SERVICEKV_PACKAGE_STRICT'] = '1'
    elif canonical == 'bidaw':
        cfg.update(
            BIDAW_ENABLE_SCHED='1',
            BIDAW_READ_SLOTS='16',
            BIDAW_READ_POLICY='hrrn',
            BIDAW_BACKPRESSURE_WAIT='1',
        )
    elif canonical == 'wild':
        cfg['WA_BACKPRESSURE_WAIT'] = '1'

    for item in a.set:
        if '=' not in item:
            p.error(f'--set expects KEY=VAL, got: {item}')
        k, v = item.split('=', 1)
        cfg[k] = v

    summary = dict(
        method=canonical,
        dataset=a.dataset,
        dataset_path=str(dataset),
        command=cmd,
        settings=cfg,
        missing_dependencies=missing,
    )
    print(json.dumps(summary, indent=2), flush=True)
    if a.dry_run:
        return 0

    if not dataset.is_file():
        p.error(f'dataset JSON not found: {dataset}')
    if not (model / 'config.json').is_file() or not any(model.glob('*.safetensors')):
        p.error(f'download the model configuration, tokenizer and weight shards to {model}')

    work.mkdir(parents=True, exist_ok=True)
    if work.stat().st_dev == ROOT.stat().st_dev:
        p.error('--workdir must be on a separate mounted data volume, for KV cache and run outputs')
    for name in ('tmp', 'downloads/hf', 'downloads/inductor', 'downloads/vllm', 'downloads/xdg'):
        (work / name).mkdir(parents=True, exist_ok=True)

    env.update(cfg)
    env['PATH'] = str(py_bin.parent) + ':' + env.get('PATH', '')
    site = ROOT / 'envs/serve/lib/python3.12/site-packages'
    libraries = [site / 'torch/lib', *sorted((site / 'nvidia').glob('*/lib'))]
    env['LD_LIBRARY_PATH'] = ':'.join(
        [str(d) for d in libraries if d.is_dir()]
        + ([env['LD_LIBRARY_PATH']] if env.get('LD_LIBRARY_PATH') else [])
    )

    gpu = subprocess.run(
        [str(py_bin), '-c', 'import torch; assert torch.cuda.is_available(), "CUDA GPU required"'],
        env=env,
    )
    if gpu.returncode:
        return gpu.returncode

    fd = None
    if canonical != 'lmcache':
        if hasattr(os, 'memfd_create'):
            fd = os.memfd_create(tag, os.MFD_CLOEXEC)
        else:
            import ctypes
            create = ctypes.CDLL(None, use_errno=True).memfd_create
            create.argtypes = [ctypes.c_char_p, ctypes.c_uint]
            create.restype = ctypes.c_int
            fd = create(os.fsencode(tag), 1)  # MFD_CLOEXEC
            if fd < 0:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err))
        os.ftruncate(fd, int(dram * 2**30))
        env['SERVICEKV_OFFLOAD_MEMFD'] = f'/proc/{os.getpid()}/fd/{fd}'

    try:
        from queue_io_observer import run_observed
        return run_observed(cmd, ROOT, env, work, tag)
    finally:
        if fd is not None:
            os.close(fd)


if __name__ == '__main__':
    raise SystemExit(main())

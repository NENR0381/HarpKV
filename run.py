#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parent
PY = ROOT / 'envs/serve/bin/python'
METHODS = ('servicekv', 'official_tiering', 'lmcache', 'bidaw', 'wild')
DATASETS = {'traceA': 2.5, 'traceB': 3.5, 'sharegpt': 0.4}


def main():
    p = argparse.ArgumentParser(description='Run the five-method persistent-KV benchmark')
    p.add_argument('method', choices=METHODS)
    p.add_argument('--dataset', choices=DATASETS, default='traceA')
    p.add_argument('--scale', type=float)
    p.add_argument('--workdir', type=Path, required=True)
    p.add_argument('--model', type=Path, default=ROOT/'models/Qwen3-4B')
    p.add_argument('--requests', type=int, default=1500)
    p.add_argument('--warmup', type=int, default=100)
    p.add_argument('--hbm', type=float, default=8)
    p.add_argument('--dram', type=float, default=24)
    p.add_argument('--port', type=int, default=8994)
    p.add_argument('--read-workers', type=int)
    p.add_argument('--write-workers', type=int)
    p.add_argument('--adaptive-write', action='store_true')
    p.add_argument('--set', action='append', default=[], help='Override env KEY=VAL')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    work = a.workdir.resolve()
    model = a.model.resolve()
    dataset = ROOT/'datasets'/f'{a.dataset}.json'
    total = len(json.loads(dataset.read_text()))
    scale = DATASETS[a.dataset] if a.scale is None else a.scale
    if not (scale > 0 and 0 <= a.warmup < a.requests <= total and a.hbm > 0 and a.dram > 0 and 0 < a.port < 65536):
        p.error('invalid scale, request count, warmup, memory budget or port')
    if a.adaptive_write and a.method != 'servicekv':
        p.error('--adaptive-write is only available for servicekv')
    if a.method in ('bidaw', 'wild'):
        name = 'bidaw_fixed' if a.method == 'bidaw' else 'kvcache_wild'
        runner = ROOT/f'benchmark_runner_{name}_20261207.py'
        flags = ['--mode', 'bidaw', '--dataset-path', str(dataset)]
    else:
        runner = ROOT/f'benchmark_runner_parameter_{a.dataset}_20261122.py'
        flags = ['--mode', a.method]
    tag = f'{a.dataset}_{a.method}_{time.time_ns()}'
    cmd = [str(PY), str(runner), *flags, '--run-id', tag, '--requests', str(a.requests),
           '--trace-warmup', str(a.warmup), '--hbm-gib', str(a.hbm), '--dram-gib',
           str(a.dram), '--time-scale', str(scale), '--port', str(a.port),
           '--max-model-len', '20480', '--cleanup-cache']
    env = {k:v for k,v in os.environ.items() if not k.startswith(('SERVICEKV_', 'BIDAW_', 'WA_', 'LMCACHE_', 'PYTHONPATH'))}
    read = a.read_workers if a.read_workers is not None else (4 if a.method == 'servicekv' else 16)
    write = a.write_workers if a.write_workers is not None else (0 if a.method == 'servicekv' else 16)
    if read <= 0 or write < 0:
        p.error('worker counts must be nonnegative and read workers must be positive')
    cfg = dict(SERVICEKV_PACKAGE_WORK=str(work), SERVICEKV_PACKAGE_MODEL=str(model),
               SERVICEKV_NATIVE_READ_THREADS=str(read), SERVICEKV_NATIVE_WRITE_THREADS=str(write), OMP_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1')
    if a.method == 'servicekv':
        cfg.update(SERVICEKV_ABLATION_ARM='A4', SERVICEKV_RESERVE_QUANTILE='0.75',
                   SERVICEKV_HBM_RETENTION_TOKENS='512', SERVICEKV_HBM_SOFT_DEMOTE='1',
                   SERVICEKV_BACKPRESSURE_WAIT='1', SERVICEKV_READ_FANOUT=str(min(read,4)),
                   SERVICEKV_SPLIT_THRESHOLD='128', SERVICEKV_EXTRA_OBSERVATION='1')
        if a.adaptive_write:
            cfg.update(SERVICEKV_ADAPTIVE_WRITE='1', SERVICEKV_ADAPTIVE_W_MAX='8')
    elif a.method == 'official_tiering' and a.dataset != 'traceA':
        cfg['SERVICEKV_PACKAGE_STRICT'] = '1'
    elif a.method == 'bidaw':
        cfg.update(BIDAW_ENABLE_SCHED='1', BIDAW_READ_SLOTS='16', BIDAW_READ_POLICY='hrrn',
                   BIDAW_BACKPRESSURE_WAIT='1')
    elif a.method == 'wild':
        cfg['WA_BACKPRESSURE_WAIT'] = '1'
    for item in a.set:
        k, v = item.split('=', 1)
        cfg[k] = v
    print(json.dumps(dict(command=cmd, settings=cfg, dataset=str(dataset)),indent=2),flush=True)
    if a.dry_run:
        return 0
    if not (model/'config.json').is_file() or not any(model.glob('*.safetensors')):
        p.error(f'download the model configuration, tokenizer and weight shards to {model}')
    work.mkdir(parents=True,exist_ok=True)
    if work.stat().st_dev == ROOT.stat().st_dev:
        p.error('--workdir must be on a separate mounted data volume, for KV cache and run outputs')
    for name in ('tmp','downloads/hf','downloads/inductor','downloads/vllm','downloads/xdg'):
        (work/name).mkdir(parents=True,exist_ok=True)
    env.update(cfg)
    env['PATH'] = str(PY.parent)+':'+env['PATH']
    site = ROOT/'envs/serve/lib/python3.12/site-packages'
    libraries = [site/'torch/lib', *sorted((site/'nvidia').glob('*/lib'))]
    env['LD_LIBRARY_PATH'] = ':'.join([str(d) for d in libraries if d.is_dir()]
                                     + ([env['LD_LIBRARY_PATH']] if env.get('LD_LIBRARY_PATH') else []))
    gpu = subprocess.run([str(PY),'-c','import torch; assert torch.cuda.is_available(), "CUDA GPU required"'],env=env)
    if gpu.returncode:
        return gpu.returncode
    fd = None
    if a.method != 'lmcache':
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
        os.ftruncate(fd, int(a.dram*2**30))
        env['SERVICEKV_OFFLOAD_MEMFD'] = f'/proc/{os.getpid()}/fd/{fd}'
    try:
        from queue_io_observer import run_observed
        return run_observed(cmd, ROOT, env, work, tag)
    finally:
        if fd is not None:
            os.close(fd)

if __name__ == '__main__':
    raise SystemExit(main())

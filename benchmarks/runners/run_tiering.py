"""Unified replay runner for native vLLM, HarpKV, and HarpKV ablation arms across all four workloads."""
import argparse
import asyncio
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import aiohttp

ROOT = Path(__file__).resolve().parents[2]
PY = Path(sys.executable)
sys.path.insert(0, str(ROOT / 'src'))


def memory_sample():
    fields = dict(line.split() for line in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
    return {
        'current': int(Path('/sys/fs/cgroup/memory.current').read_text()),
        'anon': int(fields.get('anon', 0)),
        'shmem': int(fields.get('shmem', 0)),
        'kernel': int(fields.get('kernel', 0)),
        'file': int(fields.get('file', 0)),
        'file_dirty': int(fields.get('file_dirty', 0)),
        'file_writeback': int(fields.get('file_writeback', 0)),
        'events': Path('/sys/fs/cgroup/memory.events').read_text(),
    }


def log_memory(path, row):
    with path.open('a') as f:
        f.write(json.dumps(row) + '\n')


def native_idle(metrics):
    names = (
        'vllm:kv_offload_tiering_active_cascade_jobs',
        'vllm:kv_offload_tiering_active_promotion_jobs',
        'vllm:kv_offload_cpu_cache_write_usage_perc',
    )
    values = [
        float(line.split()[-1])
        for line in metrics.splitlines()
        if any(line.startswith(name + '{') or line.startswith(name + ' ') for name in names)
    ]
    return len(values) >= 3 and all(value == 0 for value in values)


def estimate(rows, model_dir: Path):
    unique = set()
    generated = 0
    for row in rows:
        tokens = row['prompt_token_ids']
        parent = b''
        for i in range(0, len(tokens) // 16 * 16, 16):
            parent = hashlib.sha256(
                parent + json.dumps(tokens[i:i + 16], separators=(',', ':')).encode()
            ).digest()
            unique.add(parent)
        generated += max(0, (len(tokens) + row['output_length'] - 1) // 16 - len(tokens) // 16)
    cfg = json.loads((model_dir / 'config.json').read_text())
    head_dim = cfg.get('head_dim', cfg['hidden_size'] // cfg['num_attention_heads'])
    block_bytes = 16 * 2 * 2 * cfg['num_hidden_layers'] * cfg['num_key_value_heads'] * head_dim
    return (len(unique) + generated + len(rows)) * block_bytes, block_bytes


def stop(p):
    if p is not None and p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(timeout=35)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


def requests_busy(port):
    with socket.socket() as s:
        return s.connect_ex(('127.0.0.1', port)) == 0


async def run(a):
    work = Path(os.environ['SERVICEKV_PACKAGE_WORK'])
    model = Path(os.environ['SERVICEKV_PACKAGE_MODEL'])
    ds_path = Path(a.dataset_path).resolve()
    rows = json.loads(ds_path.read_text(encoding='utf-8'))[:a.requests]
    assert len(rows) == a.requests, f'Expected {a.requests} rows in {ds_path}, got {len(rows)}'
    assert max(len(x['prompt_token_ids']) + x['output_length'] for x in rows) <= a.max_model_len

    run_dir = work / 'runs' / a.run_id
    assert not run_dir.exists() and not run_dir.is_symlink(), 'Refuse run overwrite'
    ram_logs = Path('/dev/shm') / ('servicekv_logs_' + a.run_id)
    ram_logs.mkdir(exist_ok=False)
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir.symlink_to(ram_logs, target_is_directory=True)
    cache = work / 'cache' / a.run_id
    cache.mkdir(parents=True, exist_ok=False)

    projected, block_bytes = estimate(rows, model)
    free = shutil.disk_usage(cache).free
    cap = int(float(os.environ.get('SERVICEKV_SSD_MAX_GIB', '0')) * 1024**3)
    required = min(projected, cap) if cap > 0 else projected
    headroom = 40 * 1024**3 if cap > 0 else 20 * 1024**3
    assert required + headroom < free, ('Insufficient disk for KV cache', required, free)
    assert not requests_busy(a.port), 'Port occupied'

    env = os.environ.copy()
    env.update(
        PATH=str(PY.parent) + ':' + env.get('PATH', ''),
        PYTHONPATH=str(ROOT / 'src'),
        HF_HOME=str(work / 'downloads/hf'),
        TMPDIR=tempfile.mkdtemp(prefix='skv-'),
        VLLM_CACHE_ROOT=str(work / 'downloads/vllm'),
        TORCHINDUCTOR_CACHE_DIR=str(work / 'downloads/inductor'),
        XDG_CACHE_HOME=str(work / 'downloads/xdg'),
        VLLM_USAGE_STATS_ENABLED='0',
        TOKENIZERS_PARALLELISM='false',
        PYTHONHASHSEED='0',
        SERVICEKV_IDENTITY_TRACE=str(run_dir / 'identity_events.jsonl'),
    )

    extra = {
        'cpu_bytes_to_use': int(a.dram_gib * 1024**3),
        'block_size': 16,
        'eviction_policy': 'lru',
        'offload_prompt_only': False,
        'spec_name': 'ServiceKVSpec' if a.mode == 'servicekv' else 'TieringOffloadingSpec',
        'secondary_tiers': [{
            'type': 'fs',
            'root_dir': str(cache),
            'n_read_threads': int(os.environ.get('SERVICEKV_NATIVE_READ_THREADS', '16')),
            'n_write_threads': int(os.environ.get('SERVICEKV_NATIVE_WRITE_THREADS', '16')),
        }],
    }
    if a.mode == 'servicekv':
        extra.update(
            spec_module_path='harpkv.spec',
            servicekv_log=str(run_dir / 'events.jsonl'),
            servicekv_block_bytes=block_bytes,
        )
    elif a.mode == 'official_tiering' and os.environ.get('SERVICEKV_PACKAGE_STRICT') == '1':
        extra.update(spec_name='StrictOfficialTieringSpec', spec_module_path='vllm_baseline.spec')

    transfer = {'kv_connector': 'OffloadingConnector', 'kv_role': 'kv_both', 'kv_connector_extra_config': extra}
    command = [
        str(PY), '-m', 'vllm.entrypoints.openai.api_server',
        '--model', str(model), '--served-model-name', 'servicekv-controlled',
        '--host', '127.0.0.1', '--port', str(a.port),
        '--dtype', 'bfloat16', '--block-size', '16',
        '--kv-cache-memory-bytes', str(int(a.hbm_gib * 1024**3)),
        '--max-model-len', str(a.max_model_len),
        '--max-num-seqs', '32', '--max-num-batched-tokens', '1024',
        '--enable-prefix-caching', '--enable-chunked-prefill',
        '--seed', '0', '--generation-config', 'vllm',
        '--kv-transfer-config', json.dumps(transfer),
    ]
    if a.eager:
        command.append('--enforce-eager')

    src_dir = ROOT / 'src' / ('harpkv' if a.mode == 'servicekv' else 'vllm_baseline')
    sources = [Path(__file__).resolve(), *sorted(src_dir.rglob('*.py'))]
    manifest = {
        'args': vars(a),
        'dataset_path': str(ds_path),
        'dataset_sha256': hashlib.sha256(ds_path.read_bytes()).hexdigest(),
        'command': command,
        'expected_KV_upper_bytes': projected,
        'block_bytes': block_bytes,
        'disk_free_start': free,
        'io_stat_start': Path('/sys/fs/cgroup/io.stat').read_text(),
        'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        'start_epoch': time.time(),
        'observer_version': 'nvml_off_event_loop_v1',
    }
    (run_dir / 'config.json').write_text(json.dumps(manifest, indent=2))

    server = None
    monitor = None
    memory_guard = None
    completed_trace = 0
    try:
        server = subprocess.Popen(
            command, env=env, stdout=open(run_dir / 'server.log', 'w'),
            stderr=subprocess.STDOUT, start_new_session=True,
        )
        memory_limit = Path('/sys/fs/cgroup/memory.max').read_text().strip()
        memory_guard_limit = (int(memory_limit) - int(1.5 * 1024**3)) if memory_limit != 'max' else int(48.5 * 1024**3)

        async def guard_memory():
            while True:
                mem = await asyncio.to_thread(memory_sample)
                await asyncio.to_thread(log_memory, run_dir / 'memory.jsonl', {'epoch': time.time(), 'sample_ns': time.perf_counter_ns(), **mem})
                mem['pressure_excluding_clean_file_cache'] = mem['current'] - max(0, mem['file'] - mem['shmem'] - mem['file_dirty'] - mem['file_writeback'])
                if mem['pressure_excluding_clean_file_cache'] > memory_guard_limit:
                    (run_dir / 'MEMORY_ABORT.json').write_text(json.dumps(mem, indent=2))
                    if server.poll() is None:
                        os.killpg(server.pid, signal.SIGTERM)
                    raise RuntimeError('Memory safety guard: resident non-reclaimable memory too close to the cgroup limit')
                await asyncio.sleep(0.5)

        memory_guard = asyncio.create_task(guard_memory())
        spec = importlib.util.spec_from_file_location('frozen_client', ROOT / 'src/common/client_source.py')
        client = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(client)
        client.BASE = f'http://127.0.0.1:{a.port}'

        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10800), connector=aiohttp.TCPConnector(limit=0, force_close=True)) as session:
            for _ in range(900):
                if memory_guard.done():
                    await memory_guard
                assert server.poll() is None, 'vLLM startup failed: inspect server.log'
                try:
                    async with session.get(client.BASE + '/health', timeout=aiohttp.ClientTimeout(total=2)) as res:
                        if res.status == 200:
                            break
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    pass
                await asyncio.sleep(1)
            else:
                raise TimeoutError('vLLM startup')

            async def observe():
                child = await asyncio.create_subprocess_exec(
                    str(PY), str(ROOT / 'src/common/observer.py'), str(run_dir), str(cache), client.BASE, '20'
                )
                try:
                    while True:
                        assert child.returncode is None, 'independent observer exited'
                        assert server.poll() is None, 'Server exited'
                        await asyncio.to_thread(
                            (run_dir / 'STATUS.json').write_text,
                            json.dumps(dict(epoch=time.time(), phase='replay', completed_trace_requests=completed_trace, server_pid=server.pid)),
                        )
                        await asyncio.sleep(10)
                finally:
                    if child.returncode is None:
                        try:
                            child.terminate()
                        except ProcessLookupError:
                            pass
                    await child.wait()

            monitor = asyncio.create_task(observe())
            warm = dict(
                rows[0], source_index=-1, prompt_token_ids=[900] * 256,
                prompt_sha256=hashlib.sha256(json.dumps([900] * 256).encode()).hexdigest(), output_length=4,
            )
            w = await client.request(session, run_dir / 'requests.jsonl', warm, 'compile_warmup', time.perf_counter_ns())
            assert w['status'] == 'OK', w
            await asyncio.sleep(2)
            async with session.get(client.BASE + '/metrics') as res:
                (run_dir / 'metrics_trace_start.txt').write_text(await res.text())
            (run_dir / 'io_stat_trace_start.txt').write_text(Path('/sys/fs/cgroup/io.stat').read_text())

            base = time.perf_counter_ns() + 10**9
            plans = [base + int(a.time_scale * (row['timestamp'] - rows[0]['timestamp']) * 1e9) for row in rows]
            (run_dir / 'arrival_plan.json').write_text(json.dumps(plans))
            finished = {r['source_index']: asyncio.Event() for r in rows}
            finished_ns = {}

            async def one(row, plan):
                nonlocal completed_trace
                nominal = plan
                previous = row.get('previous_source_index')
                if previous is not None and previous in finished:
                    await finished[previous].wait()
                    plan = max(plan, finished_ns[previous] + int(float(row.get('think_seconds', 0)) * 1e9))
                await asyncio.sleep(max(0, (plan - time.perf_counter_ns()) / 1e9))
                if previous is not None:
                    with (run_dir / 'dependency_schedule.jsonl').open('a') as f:
                        f.write(json.dumps(dict(index=row['source_index'], previous=previous, nominal_ns=nominal, eligible_ns=plan, dependency_delay_ms=(plan - nominal) / 1e6, think_seconds=row.get('think_seconds', 0))) + '\n')
                phase = 'trace_warmup' if row['source_index'] < a.trace_warmup else 'measurement'
                result = await client.request(session, run_dir / 'requests.jsonl', row, phase, plan)
                assert result['status'] == 'OK', result
                finished_ns[row['source_index']] = time.perf_counter_ns()
                finished[row['source_index']].set()
                completed_trace += 1
                return result

            tasks = asyncio.gather(*(one(row, plan) for row, plan in zip(rows, plans)))
            done, _ = await asyncio.wait([tasks, monitor, memory_guard], return_when=asyncio.FIRST_COMPLETED)
            if memory_guard in done:
                await memory_guard
            if monitor in done:
                await monitor
            results = await tasks
            assert all(x['status'] == 'OK' for x in results), 'Failed request'
            trace_complete_epoch = time.time()

            if a.mode == 'servicekv':
                for _ in range(180):
                    f = run_dir / 'events.jsonl'
                    if f.exists():
                        snapshot = json.loads(f.read_text().splitlines()[-1])
                        if snapshot['staging_blocks'] == 0 and snapshot['counts'].get('finished_requests', 0) >= len(rows) + 1:
                            break
                    assert server.poll() is None, 'Server exited before persistence drain'
                    await asyncio.sleep(1)
                else:
                    raise TimeoutError('SSD persistence drain did not complete')
            else:
                stable = 0
                for _ in range(180):
                    async with session.get(client.BASE + '/metrics') as res:
                        metrics = await res.text()
                    stable = stable + 1 if native_idle(metrics) else 0
                    if stable >= 3:
                        break
                    await asyncio.sleep(1)
                else:
                    raise TimeoutError('Native asynchronous transfers did not drain')

            async with session.get(client.BASE + '/metrics') as res:
                (run_dir / 'metrics_final.txt').write_text(await res.text())
            (run_dir / 'io_stat_trace_end.txt').write_text(Path('/sys/fs/cgroup/io.stat').read_text())
            (run_dir / 'REQUESTS_COMPLETE.json').write_text(json.dumps({
                'requests': len(results),
                'output_tokens': sum(x['output_tokens'] for x in results),
                'trace_complete_epoch': trace_complete_epoch,
                'drained_epoch': time.time(),
            }))
            (run_dir / 'STATUS.json').write_text(json.dumps({'phase': 'complete', 'completed_trace_requests': len(results), 'epoch': time.time()}))
    finally:
        if monitor:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
        if memory_guard:
            memory_guard.cancel()
            await asyncio.gather(memory_guard, return_exceptions=True)
        stop(server)
        from common.cleanup_shm import cleanup
        (run_dir / 'shm_cleanup.json').write_text(json.dumps(cleanup([run_dir / 'server.log']), indent=2))
        (run_dir / 'io_stat_end.txt').write_text(Path('/sys/fs/cgroup/io.stat').read_text())
        (run_dir / 'cache_files.json').write_text(json.dumps({
            'files': sum(1 for p in cache.rglob('*') if p.is_file()),
            'bytes': sum(p.stat().st_size for p in cache.rglob('*') if p.is_file()),
            'path': str(cache),
        }))
        if a.cleanup_cache and (run_dir / 'REQUESTS_COMPLETE.json').exists():
            assert cache.resolve().parent == (work / 'cache').resolve() and cache.name == a.run_id
            shutil.rmtree(cache)
            (run_dir / 'CACHE_REMOVED_AFTER_SUCCESS.json').write_text(json.dumps({'path': str(cache), 'requests_and_metrics_preserved': True}))
        if run_dir.is_symlink():
            assert run_dir.resolve() == ram_logs.resolve() and ram_logs.parent == Path('/dev/shm')
            run_dir.unlink()
            run_dir.mkdir()
            shutil.copytree(ram_logs, run_dir, dirs_exist_ok=True)
            shutil.rmtree(ram_logs)
    print(run_dir)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['official_tiering', 'servicekv'], required=True)
    p.add_argument('--dataset-path', required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--requests', type=int, default=1500)
    p.add_argument('--hbm-gib', type=float, default=18.0)
    p.add_argument('--dram-gib', type=float, default=54.0)
    p.add_argument('--time-scale', type=float, default=2.5)
    p.add_argument('--max-model-len', type=int, default=20480)
    p.add_argument('--port', type=int, default=8994)
    p.add_argument('--trace-warmup', type=int, default=100)
    p.add_argument('--eager', action='store_true')
    p.add_argument('--cleanup-cache', action='store_true', help='Remove run cache after successful completion; preserve logs')
    args = p.parse_args()
    assert 0 < args.requests <= 3000 and 0 < args.dram_gib and args.run_id.replace('_', '').replace('-', '').isalnum()
    if not os.environ.get('SERVICEKV_OFFLOAD_MEMFD'):
        assert shutil.disk_usage('/dev/shm').free > int(args.dram_gib * 1024**3) + 512 * 1024**2, 'Insufficient shared memory for native DRAM pool'
    work = Path(os.environ['SERVICEKV_PACKAGE_WORK'])
    lock = open(work / 'experiment.lock', 'a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    asyncio.run(run(args))

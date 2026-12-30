"""Sequential, fixed configuration online experiment. No policy tuning."""
import asyncio
import collections
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import aiohttp

ROOT = Path(__file__).resolve().parent
PY = '/mnt/data/hcy/miniconda3/envs/cakekv/bin/python'
BASE = 'http://127.0.0.1:8994'
ARMS = {'A':'zero', 'B':'50', 'C':'window1024', 'D':'all'}
from threading import Lock
_log_lock = Lock()

def append(path, row):
    line = json.dumps(row)+'\n'
    with _log_lock, Path(path).open('a') as f:
        f.write(line)
def save_status(**row):
    row.update(epoch=time.time())
    p=ROOT/'STATUS.tmp';p.write_text(json.dumps(row,indent=2));p.replace(ROOT/'STATUS.json')
def config(): return json.loads((ROOT/'FROZEN_CONFIG.json').read_text())

async def request(session, path, row, phase, planned):
    start=time.perf_counter_ns(); tokens=[];stamps=[];finish=None;usage=None;rid=None
    cid=f'controlled-{row["source_index"]}-{start}'
    result=dict(index=row['source_index'],phase=phase,input_tokens=len(row['prompt_token_ids']),
                target_output_tokens=row['output_length'],prompt_sha256=row['prompt_sha256'],
                planned_ns=planned,start_ns=start,send_drift_ms=(start-planned)/1e6,
                client_request_id=cid)
    try:
        async with session.post(BASE+'/v1/completions',json=dict(
            request_id=cid,model='servicekv-controlled',prompt=row['prompt_token_ids'],
            max_tokens=row['output_length'],ignore_eos=True,temperature=0,seed=0,
            stream=True,stream_options={'include_usage':True},return_token_ids=True)) as res:
            assert res.status==200, (res.status,(await res.text())[:1000])
            async for line in res.content:
                if not line.startswith(b'data: '): continue
                raw=line[6:].strip()
                if raw==b'[DONE]': break
                v=json.loads(raw);rid=v.get('id',rid);usage=v.get('usage') or usage
                for c in v.get('choices',[]):
                    ids=c.get('token_ids') or [];now=time.perf_counter_ns()
                    tokens.extend(ids);stamps.extend([now]*len(ids))
                    finish=c.get('finish_reason') or finish
        assert len(tokens)==row['output_length'], (len(tokens),row['output_length'])
        result.update(status='OK',TTFT_ms=(stamps[0]-start)/1e6,
                      TPOT_ms=(stamps[-1]-stamps[0])/1e6/(len(tokens)-1) if len(tokens)>1 else None,
                      ITL_ms=[(b-a)/1e6 for a,b in zip(stamps,stamps[1:])])
    except Exception as e:
        result.update(status='FAILED',error=repr(e))
    result.update(end_ns=time.perf_counter_ns(),request_id=rid,output_tokens=len(tokens),
                  token_ids=tokens,token_ns=stamps,output_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                  finish_reason=finish,usage=usage)
    await asyncio.to_thread(append,path,result)
    return result

async def run(name,arm,stage,rows):
    cfg=config(); run_dir=ROOT/'runs'/name
    assert not run_dir.exists(), ('refuse_overwrite',str(run_dir))
    run_dir.mkdir(parents=True)
    cache=Path(cfg['ssd_cache_parent'])/name;cache.mkdir(parents=True)
    assert shutil.disk_usage(cache).free > cfg['minimum_start_free_bytes']
    assert subprocess.check_output(['findmnt','-n','-o','SOURCE','-T',str(cache)],text=True).strip() == cfg['storage_device']
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(), 'GPU already occupied'
    with socket.socket() as s: assert s.connect_ex(('127.0.0.1',8994))!=0,'port occupied'
    argv=[PY,'-m','vllm.entrypoints.openai.api_server','--model',cfg['model'],
          '--served-model-name','servicekv-controlled','--host','127.0.0.1','--port','8994',
          '--dtype','bfloat16','--block-size','16','--max-model-len','32768','--max-num-seqs','32',
          '--max-num-batched-tokens','1024','--gpu-memory-utilization','0.85',
          '--kv-cache-memory-bytes',str(cfg['hbm_bytes']),'--enable-prefix-caching','--enable-chunked-prefill',
          '--disable-log-requests','--generation-config','vllm','--seed','0',
          '--disable-hybrid-kv-cache-manager','--kv-transfer-config',json.dumps(dict(
              kv_connector='OffloadingConnector',kv_role='kv_both',kv_connector_extra_config=dict(
                  num_cpu_blocks=cfg['dram_blocks'],eviction_policy='lru')))]
    # Whitelist a clean environment; legacy hook/controller variables are absent.
    env={k:v for k,v in os.environ.items() if k in ('HOME','USER','LOGNAME','PATH','LD_LIBRARY_PATH',
        'LANG','LC_ALL','CUDA_HOME','CUDA_PATH','XDG_CACHE_HOME','HF_HOME','TRANSFORMERS_CACHE')}
    env.update(VLLM_SERVER_DEV_MODE='1',VLLM_ATTENTION_BACKEND='FLASH_ATTN',
               FLASHINFER_DISABLE_VERSION_CHECK='1',OMP_NUM_THREADS='6',MKL_NUM_THREADS='6',
               TOKENIZERS_PARALLELISM='false',PYTHONHASHSEED='0',PYTHONPATH=str(ROOT/'hooks'),
               CONTROL_LOG=str(run_dir/'events.jsonl'),CONTROL_POLICY=ARMS[arm],
               CONTROL_SSD_BYTES=str(cfg['ssd_cap_bytes']),CONTROL_VERIFY='1' if stage=='gate' else '0',
               NATIVE_SSD_ROOT=str(cache), HBM_MODE=cfg.get('hbm_mode','none'), HBM_CAPACITY_BYTES=str(cfg['hbm_bytes']))
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
             for p in [ROOT/'online_runner.py',ROOT/'FROZEN_CONFIG.json',*sorted((ROOT/'hooks').glob('*.py'))]}
    (run_dir/'command.json').write_text(json.dumps(dict(argv=argv,env=env,source_sha256=sources,
        stage=stage,arm=arm,epoch=time.time(),disk_free_bytes=shutil.disk_usage(cache).free,
        diskstats_start=Path('/proc/diskstats').read_text()),indent=2))
    log=(run_dir/'server.log').open('w')
    proc=subprocess.Popen([PY,str(ROOT/'numa_exec.py'),*argv],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    save_status(stage=stage,run=name,arm=arm,server_pid=proc.pid,state='starting')
    okay=False
    monitor=None
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10800),connector=aiohttp.TCPConnector(limit=0,force_close=True)) as session:
            for _ in range(600):
                assert proc.poll() is None, ('server_exit',proc.returncode)
                try:
                    async with session.get(BASE+'/health',timeout=aiohttp.ClientTimeout(total=2)) as res:
                        if res.status==200:break
                except (aiohttp.ClientError,asyncio.TimeoutError): pass
                await asyncio.sleep(1)
            else: raise TimeoutError('startup')
            async def observe():
                while True:
                    assert proc.poll() is None, ('server_exit_during_trace',proc.returncode)
                    assert shutil.disk_usage(cache).free > cfg['minimum_ssd_free_bytes'], 'disk reserve'
                    async with session.get(BASE+'/metrics',timeout=aiohttp.ClientTimeout(total=10)) as res:
                        text=await res.text()
                    append(run_dir/'metrics.jsonl',dict(ns=time.monotonic_ns(),text=text))
                    count=sum(1 for _ in (run_dir/'requests.jsonl').open()) if (run_dir/'requests.jsonl').exists() else 0
                    save_status(stage=stage,run=name,arm=arm,state='running',completed=count,server_pid=proc.pid)
                    await asyncio.sleep(10)
            monitor=asyncio.create_task(observe())
            warm=dict(rows[0],source_index=-1,prompt_token_ids=[900]*256,
                      prompt_sha256=hashlib.sha256(json.dumps([900]*256).encode()).hexdigest(),output_length=4)
            w=await request(session,run_dir/'requests.jsonl',warm,'compile_warmup',time.perf_counter_ns())
            assert w['status']=='OK',w
            base=time.perf_counter_ns()+1_000_000_000
            alpha=cfg['gate_alpha'] if stage=='gate' else cfg['main_alpha']
            plans=[dict(index=r['source_index'],planned_ns=base+int(alpha*(r['timestamp']-rows[0]['timestamp'])*1e9)) for r in rows]
            (run_dir/'arrival_plan.json').write_text(json.dumps(plans))
            async def one(r,planned):
                await asyncio.sleep(max(0,(planned-time.perf_counter_ns())/1e9))
                return await request(session,run_dir/'requests.jsonl',r,
                    'trace_warmup' if r['source_index'] < cfg['trace_warmup_requests'] else 'measurement',planned)
            async def execute(part_rows,part_plans):
                tasks=asyncio.gather(*(one(r,p['planned_ns']) for r,p in zip(part_rows,part_plans)))
                done,_=await asyncio.wait([tasks,monitor],return_when=asyncio.FIRST_COMPLETED)
                if monitor in done: await monitor
                return await tasks
            if stage=='gate':
                results=await execute(rows[:cfg['gate_seed_count']],plans[:cfg['gate_seed_count']])
                await asyncio.sleep(3)
                async with session.post(BASE+'/collective_rpc',json=dict(method='servicekv_drain',timeout=300)) as res:
                    assert res.status==200,('gate_first_phase_drain',await res.text())
                async with session.post(BASE+'/reset_prefix_cache') as res:
                    assert res.status==200,('gate_HBM_reset',await res.text())
                base2=time.perf_counter_ns()+1_000_000_000
                plans2=[dict(index=r['source_index'],planned_ns=base2+int(alpha*(r['timestamp']-rows[cfg['gate_seed_count']]['timestamp'])*1e9)) for r in rows[cfg['gate_seed_count']:]]
                (run_dir/'gate_second_phase_arrival_plan.json').write_text(json.dumps(plans2))
                results+=await execute(rows[cfg['gate_seed_count']:],plans2)
            else:
                results=await execute(rows,plans)
            assert all(r['status']=='OK' for r in results),'failed_request'
            # Real GPU completion, disk completion, fsync and invariant checks.
            await asyncio.sleep(3)
            async with session.post(BASE+'/collective_rpc',json=dict(method='servicekv_drain',timeout=300)) as res:
                body=await res.text();assert res.status==200,('drain',res.status,body)
                (run_dir/'drain_rpc.json').write_text(body)
            (run_dir/'RUN_COMPLETE.json').write_text(json.dumps(dict(requests=len(results),output_tokens=sum(r['output_tokens'] for r in results),epoch=time.time())))
            okay=True
    finally:
        if monitor:
            monitor.cancel();await asyncio.gather(monitor,return_exceptions=True)
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try: await asyncio.to_thread(proc.wait,45)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL);await asyncio.to_thread(proc.wait)
        log.close()
        cache_info=dict(bytes=sum(p.stat().st_size for p in cache.rglob('*') if p.is_file()),path=str(cache),preserved=not okay,
                        diskstats_end=Path('/proc/diskstats').read_text())
        (run_dir/'cache_final.json').write_text(json.dumps(cache_info,indent=2))
        # Only this run's freshly created disposable cache; logs and failed
        # caches remain. Verify resolved target before recursive cleanup.
        if okay:
            assert cache.resolve().parent == Path(cfg['ssd_cache_parent']).resolve() and cache.name==name
            cache_info['preserved']=True
            (run_dir/'cache_final.json').write_text(json.dumps(cache_info,indent=2))
        save_status(stage=stage,run=name,arm=arm,state='complete' if okay else 'failed')

def gate_check():
    from online_summary import summarize
    summaries=[];refs=None
    for arm in ARMS:
        d=ROOT/'runs'/('gate_'+arm)
        s=summarize(d);summaries.append(s)
        req=[json.loads(l) for l in (d/'requests.jsonl').open()]
        outputs={r['index']:r['output_sha256'] for r in req}
        if refs is None: refs=outputs
        assert outputs==refs,('gate_output_mismatch',arm)
        assert s['ssd_read_bytes']>0,('no_gate_read',arm)
        assert s['missing_persistent_blocks']==0
    assert summaries[2]['admitted_blocks']!=summaries[1]['admitted_blocks'],'dynamic_not_distinct'
    (ROOT/'GATE_PASS.json').write_text(json.dumps(summaries,indent=2))

async def main():
    lock=open('/mnt/data/hcy/ssd_attribution_gpu.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=config();rows=json.loads((ROOT/'inputs.json').read_text())
    mode=sys.argv[1]
    if mode=='gate':
        gate_rows=json.loads((ROOT/'gate_inputs.json').read_text())
        for arm in ARMS: await run('gate_'+arm,arm,'gate',gate_rows)
        gate_check();save_status(stage='gate',state='passed')
    elif mode=='main':
        assert (ROOT/'GATE_PASS.json').exists()
        # Frozen interleaving, three rounds per arm; no best-run selection.
        for rep,order in enumerate(cfg['main_orders'],1):
            for arm in order: await run(f'main_r{rep}_{arm}',arm,'main',rows)
        save_status(stage='main',state='all_runs_complete')
    else:raise ValueError(mode)
if __name__=='__main__':
    try:asyncio.run(main())
    except BaseException as exc:
        append(ROOT/'failures.jsonl',dict(epoch=time.time(),error=repr(exc)))
        raise

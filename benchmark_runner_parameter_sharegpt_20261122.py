"""Portable single-arm Bailian replay. Every run uses a fresh process/cache.

No benchmark is started on import. LMCache uses its current recommended MP
connector, 256-token chunks, native LRU and optional O_DIRECT FS L2.
"""
import argparse,asyncio,fcntl,importlib.util,json,os,shutil,signal,socket,subprocess,sys,time,hashlib
from pathlib import Path
import aiohttp
ROOT=Path(__file__).resolve().parent;PY=ROOT/'envs/serve/bin/python'; WORK=Path(os.environ['SERVICEKV_PACKAGE_WORK']); MODEL=Path(os.environ['SERVICEKV_PACKAGE_MODEL'])
try:
    import pynvml
    pynvml.nvmlInit();GPU_HANDLE=pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:GPU_HANDLE=None

def gpu_sample():
    if GPU_HANDLE is None:return None
    utilization=pynvml.nvmlDeviceGetUtilizationRates(GPU_HANDLE)
    return {'utilization_pct':utilization.gpu,'memory_used_bytes':pynvml.nvmlDeviceGetMemoryInfo(GPU_HANDLE).used,'power_mW':pynvml.nvmlDeviceGetPowerUsage(GPU_HANDLE)}

def log_memory(path, row):
    with path.open('a') as f:
        f.write(json.dumps(row)+'\n')

def memory_sample():
    fields=dict(line.split() for line in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
    return {'current':int(Path('/sys/fs/cgroup/memory.current').read_text()),'anon':int(fields.get('anon',0)),'shmem':int(fields.get('shmem',0)),'kernel':int(fields.get('kernel',0)),'file':int(fields.get('file',0)),'file_dirty':int(fields.get('file_dirty',0)),'file_writeback':int(fields.get('file_writeback',0)),'events':Path('/sys/fs/cgroup/memory.events').read_text()}

def native_idle(metrics):
    names=('vllm:kv_offload_tiering_active_cascade_jobs','vllm:kv_offload_tiering_active_promotion_jobs','vllm:kv_offload_cpu_cache_write_usage_perc')
    values=[float(line.split()[-1]) for line in metrics.splitlines() if any(line.startswith(name+'{') or line.startswith(name+' ') for name in names)]
    return len(values)>=3 and all(value==0 for value in values)

def lmcache_idle(metrics):
    names=('lmcache_mp_num_submitted_stores_total','lmcache_mp_num_finished_stores_total','lmcache_mp_l2_store_submitted_requests_total','lmcache_mp_l2_store_completed_requests_total','lmcache_mp_l1_staging_bytes')
    values={n:[] for n in names}
    for line in metrics.splitlines():
        for n in names:
            if line.startswith(n+'{') or line.startswith(n+' '):values[n].append(float(line.split()[-1]))
    if not all(values.values()):return False
    v={k:sum(x) for k,x in values.items()}
    return v[names[0]]==v[names[1]] and v[names[2]]==v[names[3]] and v[names[4]]==0

def estimate(rows):
    # Exact unique fully materialized prompt-prefix identity; generated blocks
    # conservatively unique because their actual output tokens are not known yet.
    unique=set();generated=0
    for row in rows:
        tokens=row['prompt_token_ids'];parent=b''
        for i in range(0,len(tokens)//16*16,16):
            parent=hashlib.sha256(parent+json.dumps(tokens[i:i+16],separators=(',',':')).encode()).digest();unique.add(parent)
        generated+=max(0,(len(tokens)+row['output_length']-1)//16-len(tokens)//16)
    cfg=json.loads((MODEL/'config.json').read_text())
    head_dim=cfg.get('head_dim',cfg['hidden_size']//cfg['num_attention_heads'])
    block_bytes=16*2*2*cfg['num_hidden_layers']*cfg['num_key_value_heads']*head_dim
    return (len(unique)+generated+len(rows))*block_bytes

def stop(p):
    if p is not None and p.poll() is None:
        os.killpg(p.pid,signal.SIGTERM)
        try:p.wait(timeout=35)
        except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()

async def run(a):
    rows=json.loads(((ROOT/'datasets/sharegpt.json')).read_text())[:a.requests]
    assert len(rows)==a.requests
    assert max(len(x['prompt_token_ids'])+x['output_length'] for x in rows)<=a.max_model_len
    run=WORK/'runs'/a.run_id;assert not run.exists() and not run.is_symlink(),'Refuse run overwrite'
    # Study uses persistent data-volume logs; include identical logging in all arms.
    # Measure logging overhead before interpreting mechanism/performance comparisons.
    ram_logs=Path('/dev/shm')/('servicekv_logs_'+a.run_id);ram_logs.mkdir(exist_ok=False)
    run.parent.mkdir(parents=True,exist_ok=True);run.symlink_to(ram_logs,target_is_directory=True)
    cache=WORK/'cache'/a.run_id;cache.mkdir(parents=True,exist_ok=False)
    projected=estimate(rows);free=shutil.disk_usage(cache).free
    if a.mode!='official':assert projected+20*1024**3<free,('Insufficient disk for complete KV',projected,free)
    assert not requests_busy(a.port),'Port occupied'
    env=os.environ.copy();env.update(PATH=str(ROOT/'envs/serve/bin')+':'+env['PATH'],PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/('src/servicekv_soft_demote_20261207' if a.mode=='servicekv' else 'src/parameter_selection_20261122_v1')),HF_HOME=str(WORK/'downloads/hf'),TMPDIR=__import__('tempfile').mkdtemp(prefix='skv-'),VLLM_CACHE_ROOT=str(WORK/'downloads/vllm'),TORCHINDUCTOR_CACHE_DIR=str(WORK/'downloads/inductor'),XDG_CACHE_HOME=str(WORK/'downloads/xdg'),VLLM_USAGE_STATS_ENABLED='0',TOKENIZERS_PARALLELISM='false',PYTHONHASHSEED='0')
    extra={'cpu_bytes_to_use':int(a.dram_gib*1024**3),'block_size':16,'eviction_policy':'lru','offload_prompt_only':False}
    transfer={'kv_connector':'OffloadingConnector','kv_role':'kv_both','kv_connector_extra_config':extra}
    if a.mode in ('servicekv','official_tiering'):
        extra.update(spec_name='ServiceKVSpec' if a.mode=='servicekv' else 'TieringOffloadingSpec',secondary_tiers=[{'type':'fs','root_dir':str(cache),'n_read_threads':int(os.environ.get('SERVICEKV_NATIVE_READ_THREADS','16')),'n_write_threads':int(os.environ.get('SERVICEKV_NATIVE_WRITE_THREADS','16'))}])
        if a.mode=='servicekv':extra.update(spec_module_path='servicekv_latest.spec',servicekv_log=str(run/'events.jsonl'))
        elif a.mode=='official_tiering' and os.environ.get('SERVICEKV_PACKAGE_STRICT')=='1':extra.update(spec_name='StrictOfficialTieringSpec',spec_module_path='official_tiering_strict_20261208.spec')
    env['SERVICEKV_IDENTITY_TRACE']=str(run/'identity_events.jsonl')
    mp=None;server=None;monitor=None;memory_guard=None;checkpoint_task=None;completed_trace=0
    try:
        if a.mode=='lmcache':
            mp_cmd=[str(ROOT/'envs/serve/bin/lmcache'),'server','--host','127.0.0.1','--port','15555','--http-host','127.0.0.1','--http-port','18080','--l1-size-gb',str(a.dram_gib),'--chunk-size','256','--eviction-policy','LRU','--l2-adapter',json.dumps({'type':'fs','base_path':str(cache),'use_odirect':True})]
            assert not requests_busy(15555),'LMCache request port occupied'
            mp=subprocess.Popen(mp_cmd,env=env,stdout=open(run/'lmcache_server.log','w'),stderr=subprocess.STDOUT,start_new_session=True)
            for _ in range(120):
                assert mp.poll() is None,'LMCache server exited'
                if requests_busy(15555):break
                await asyncio.sleep(1)
            else:raise TimeoutError('LMCache startup')
            transfer={'kv_connector':'LMCacheMPConnector','kv_connector_module_path':'lmcache.integration.vllm.lmcache_mp_connector','kv_role':'kv_both','kv_connector_extra_config':{'lmcache.mp.host':'127.0.0.1','lmcache.mp.port':15555,'lmcache.mp.save_decode_cache':True}}
        command=[str(PY),'-m','vllm.entrypoints.openai.api_server','--model',str(MODEL),'--served-model-name','servicekv-controlled','--host','127.0.0.1','--port',str(a.port),'--dtype','bfloat16','--block-size','16','--kv-cache-memory-bytes',str(int(a.hbm_gib*1024**3)),'--max-model-len',str(a.max_model_len),'--max-num-seqs','32','--max-num-batched-tokens','1024','--enable-prefix-caching','--enable-chunked-prefill','--seed','0','--generation-config','vllm','--kv-transfer-config',json.dumps(transfer)]
        if a.eager:command.append('--enforce-eager')
        sources=[Path(__file__),*sorted((ROOT / ('src/servicekv_soft_demote_20261207' if a.mode=='servicekv' else 'src/parameter_selection_20261122_v1')).rglob('*.py'))]
        manifest={'args':vars(a),'command':command,'expected_KV_upper_bytes':projected,'disk_free_start':free,'dataset_sha256':hashlib.sha256(((ROOT/'datasets/sharegpt.json')).read_bytes()).hexdigest(),'io_stat_start':Path('/sys/fs/cgroup/io.stat').read_text(),'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},'start_epoch':time.time(),'observer_version':'nvml_off_event_loop_v1','lmcache_command':mp_cmd if a.mode=='lmcache' else None,'drain_protocol':'native conditions; LMCache submitted/finished GPU stores and L2 tasks equal, staging zero, 3 stable polls'}
        (run/'config.json').write_text(json.dumps(manifest,indent=2))
        server=subprocess.Popen(command,env=env,stdout=open(run/'server.log','w'),stderr=subprocess.STDOUT,start_new_session=True)
        memory_limit = Path('/sys/fs/cgroup/memory.max').read_text().strip()
        memory_guard_limit = (int(memory_limit) - int(1.5*1024**3)) if memory_limit != 'max' else int(48.5*1024**3)
        async def guard_memory():
            while True:
                mem=await asyncio.to_thread(memory_sample)
                await asyncio.to_thread(log_memory, run/'memory.jsonl', {'epoch':time.time(),'sample_ns':time.perf_counter_ns(),**mem})
                max_events=int(dict(line.split() for line in mem['events'].splitlines()).get('max',0))
                mem['pressure_excluding_clean_file_cache']=mem['current']-max(0,mem['file']-mem['shmem']-mem['file_dirty']-mem['file_writeback'])
                if mem['pressure_excluding_clean_file_cache']>memory_guard_limit:
                    (run/'MEMORY_ABORT.json').write_text(json.dumps(mem,indent=2))
                    if server.poll() is None:os.killpg(server.pid,signal.SIGTERM)
                    raise RuntimeError('Memory safety guard: resident non-reclaimable memory too close to 50 GiB limit')
                await asyncio.sleep(.5)
        memory_guard=asyncio.create_task(guard_memory())
        checkpoint_dir=WORK/'sharegpt_fixed_checkpoints_20261121'/a.run_id
        def checkpoint():
            checkpoint_dir.mkdir(parents=True,exist_ok=True)
            append_names={'server.log','lmcache_server.log','requests.jsonl','metrics.jsonl','lmcache_metrics.jsonl','memory.jsonl','events.jsonl'}
            for source in ram_logs.iterdir():
                if not source.is_file():continue
                target=checkpoint_dir/source.name
                if source.name in append_names:
                    offset=target.stat().st_size if target.exists() else 0
                    with source.open('rb') as src,target.open('ab') as dst:
                        src.seek(offset);shutil.copyfileobj(src,dst,1024**2)
                else:shutil.copyfile(source,target)
        async def checkpoint_loop():
            while True:
                await asyncio.sleep(30)
                await asyncio.to_thread(checkpoint)
        # Archive the RAM logs after the run to avoid data-disk writes during measurement.
        spec=importlib.util.spec_from_file_location('frozen_client',ROOT/'src/legacy_v2/client_source.py');client=importlib.util.module_from_spec(spec);spec.loader.exec_module(client);client.BASE=f'http://127.0.0.1:{a.port}'
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10800),connector=aiohttp.TCPConnector(limit=0,force_close=True)) as session:
            for _ in range(900):
                if memory_guard.done():await memory_guard
                assert server.poll() is None,'vLLM startup failed: inspect server.log'
                try:
                    async with session.get(client.BASE+'/health',timeout=aiohttp.ClientTimeout(total=2)) as res:
                        if res.status==200:break
                except (aiohttp.ClientError,asyncio.TimeoutError):pass
                await asyncio.sleep(1)
            else:raise TimeoutError('vLLM startup')
            async def observe():
                child=await asyncio.create_subprocess_exec(str(PY),str(ROOT.parent/'observer.py'),str(run),str(cache),client.BASE,'20',a.mode)
                try:
                    while True:
                        assert child.returncode is None,'independent observer exited'
                        assert server.poll() is None,'Server exited'
                        await asyncio.to_thread((run/'STATUS.json').write_text,json.dumps(dict(epoch=time.time(),phase='replay',completed_trace_requests=completed_trace,server_pid=server.pid)))
                        await asyncio.sleep(10)
                finally:
                    if child.returncode is None:
                        try:child.terminate()
                        except ProcessLookupError:pass
                    await child.wait()
            monitor=asyncio.create_task(observe())
            warm=dict(rows[0],source_index=-1,prompt_token_ids=[900]*256,prompt_sha256=hashlib.sha256(json.dumps([900]*256).encode()).hexdigest(),output_length=4)
            w=await client.request(session,run/'requests.jsonl',warm,'compile_warmup',time.perf_counter_ns());assert w['status']=='OK',w
            await asyncio.sleep(2)
            async with session.get(client.BASE+'/metrics') as res:(run/'metrics_trace_start.txt').write_text(await res.text())
            (run/'io_stat_trace_start.txt').write_text(Path('/sys/fs/cgroup/io.stat').read_text())
            base=time.perf_counter_ns()+10**9
            plans=[base+int(a.time_scale*(row['timestamp']-rows[0]['timestamp'])*1e9) for row in rows]
            (run/'arrival_plan.json').write_text(json.dumps(plans))
            finished={r['source_index']:asyncio.Event() for r in rows}
            finished_ns={}
            async def one(row,plan):
                nonlocal completed_trace
                nominal=plan
                previous=row.get('previous_source_index')
                if previous is not None:
                    await finished[previous].wait()
                    plan=max(plan,finished_ns[previous]+int(row['think_seconds']*1e9))
                await asyncio.sleep(max(0,(plan-time.perf_counter_ns())/1e9))
                with (run/'dependency_schedule.jsonl').open('a') as f:f.write(json.dumps(dict(index=row['source_index'],previous=previous,nominal_ns=nominal,eligible_ns=plan,dependency_delay_ms=(plan-nominal)/1e6,think_seconds=row['think_seconds']))+'\n')
                result=await client.request(session,run/'requests.jsonl',row,'trace_warmup' if row['source_index']<a.trace_warmup else 'measurement',plan)
                assert result['status']=='OK',result
                finished_ns[row['source_index']]=time.perf_counter_ns()
                finished[row['source_index']].set()
                completed_trace+=1
                return result
            tasks=asyncio.gather(*(one(row,plan) for row,plan in zip(rows,plans)))
            done,_=await asyncio.wait([tasks,monitor,memory_guard],return_when=asyncio.FIRST_COMPLETED)
            if memory_guard in done:await memory_guard
            if monitor in done:await monitor
            results=await tasks;assert all(x['status']=='OK' for x in results),'Failed request'
            trace_complete_epoch=time.time()
            if a.mode=='servicekv':
                for _ in range(180):
                    f=run/'events.jsonl'
                    if f.exists():
                        snapshot=json.loads(f.read_text().splitlines()[-1])
                        if snapshot['staging_blocks']==0 and snapshot['counts'].get('finished_requests',0)>=len(rows)+1:break
                    assert server.poll() is None,'Server exited before persistence drain'
                    await asyncio.sleep(1)
                else:raise TimeoutError('SSD persistence drain did not complete')
            elif a.mode=='official_tiering':
                stable=0
                for _ in range(180):
                    async with session.get(client.BASE+'/metrics') as res:metrics=await res.text()
                    stable=stable+1 if native_idle(metrics) else 0
                    if stable>=3:break
                    await asyncio.sleep(1)
                else:raise TimeoutError('Native asynchronous transfers did not drain')
            else:
                stable=0;drain_begin=time.time()
                for _ in range(300):
                    assert mp.poll() is None,'LMCache exited before persistence drain'
                    async with session.get('http://127.0.0.1:18080/metrics') as res:lmc=await res.text()
                    stable=stable+1 if lmcache_idle(lmc) else 0
                    if stable>=3:break
                    await asyncio.sleep(1)
                else:raise TimeoutError('LMCache GPU store/L2 persistence/staging did not drain')
                (run/'LMCACHE_DRAIN_AUDIT.json').write_text(json.dumps({'begin':drain_begin,'end':time.time(),'stable_polls':stable,'idle':lmcache_idle(lmc),'metrics':lmc}))
            async with session.get(client.BASE+'/metrics') as res:(run/'metrics_final.txt').write_text(await res.text())
            if a.mode=='lmcache':
                async with session.get('http://127.0.0.1:18080/metrics') as res:(run/'lmcache_metrics_final.txt').write_text(await res.text())
            (run/'io_stat_trace_end.txt').write_text(Path('/sys/fs/cgroup/io.stat').read_text())
            (run/'REQUESTS_COMPLETE.json').write_text(json.dumps({'requests':len(results),'output_tokens':sum(x['output_tokens'] for x in results),'trace_complete_epoch':trace_complete_epoch,'drained_epoch':time.time()}))
            (run/'STATUS.json').write_text(json.dumps({'phase':'complete','completed_trace_requests':len(results),'epoch':time.time()}))
    finally:
        if monitor:monitor.cancel();await asyncio.gather(monitor,return_exceptions=True)
        if memory_guard:memory_guard.cancel();await asyncio.gather(memory_guard,return_exceptions=True)
        if checkpoint_task:checkpoint_task.cancel();await asyncio.gather(checkpoint_task,return_exceptions=True)
        stop(server);stop(mp)
        from cleanup_shm import cleanup
        (run/'shm_cleanup.json').write_text(json.dumps(cleanup([run/'server.log']),indent=2))
        (run/'io_stat_end.txt').write_text(Path('/sys/fs/cgroup/io.stat').read_text())
        (run/'cache_files.json').write_text(json.dumps({'files':sum(1 for p in cache.rglob('*') if p.is_file()),'bytes':sum(p.stat().st_size for p in cache.rglob('*') if p.is_file()),'path':str(cache)}))
        if a.cleanup_cache and (run/'REQUESTS_COMPLETE.json').exists():
            assert cache.resolve().parent==(WORK/'cache').resolve() and cache.name==a.run_id
            shutil.rmtree(cache)
            (run/'CACHE_REMOVED_AFTER_SUCCESS.json').write_text(json.dumps({'path':str(cache),'requests_and_metrics_preserved':True}))
        if run.is_symlink():
            assert run.resolve()==ram_logs.resolve() and ram_logs.parent==Path('/dev/shm')
            run.unlink();run.mkdir();shutil.copytree(ram_logs,run,dirs_exist_ok=True);shutil.rmtree(ram_logs)
    print(run)

def requests_busy(port):
    with socket.socket() as s:return s.connect_ex(('127.0.0.1',port))==0
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['official','official_tiering','servicekv','lmcache'],required=True);p.add_argument('--run-id',required=True);p.add_argument('--requests',type=int,default=1500);p.add_argument('--hbm-gib',type=float,default=3);p.add_argument('--dram-gib',type=float,default=8);p.add_argument('--time-scale',type=float,default=5);p.add_argument('--max-model-len',type=int,default=20480);p.add_argument('--port',type=int,default=8994);p.add_argument('--trace-warmup',type=int,default=100);p.add_argument('--eager',action='store_true');p.add_argument('--cleanup-cache',action='store_true',help='Remove only this run cache after successful requests; preserve logs');a=p.parse_args()
    assert 0<a.requests<=3000 and 0<a.dram_gib and a.run_id.replace('_','').replace('-','').isalnum()
    if a.mode in ('servicekv','official_tiering') and not os.environ.get('SERVICEKV_OFFLOAD_MEMFD'):
        assert shutil.disk_usage('/dev/shm').free>int(a.dram_gib*1024**3)+512*1024**2,'Insufficient shared memory for native DRAM pool'
    lock=open(WORK/'experiment.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);asyncio.run(run(a))

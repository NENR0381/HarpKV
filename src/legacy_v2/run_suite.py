"""Three frozen online comparisons; finite 30-minute status checks."""
import asyncio,collections,fcntl,hashlib,importlib.metadata,json,os,shutil,signal,socket,statistics,subprocess,time,traceback
from pathlib import Path
import client_source as client
from cpu_measure import cpu
ROOT=Path(__file__).resolve().parent;PY='/mnt/data/hcy/miniconda3/envs/cakekv/bin/python';BASE='http://127.0.0.1:8996';client.BASE=BASE
def save(p,x):p.write_text(json.dumps(x,indent=2,default=str))
def append(p,x):
 with p.open('a') as f:f.write(json.dumps(x,default=str)+'\n')
def status(**x):x['epoch']=time.time();save(ROOT/'STATUS.json',x)
def dist(x):
 x=sorted(x)
 return dict(n=len(x),mean=statistics.mean(x),p50=x[int(.5*(len(x)-1))],p95=x[int(.95*(len(x)-1))],p99=x[int(.99*(len(x)-1))]) if x else {}
def proc_io(pgid):
 out=collections.Counter()
 for row in subprocess.check_output(['ps','-eo','pid=,pgid='],text=True).splitlines():
  pid,group=map(int,row.split())
  if group!=pgid:continue
  try:
   for line in Path(f'/proc/{pid}/io').read_text().splitlines():
    k,v=line.split(':');out[k]+=int(v)
  except (FileNotFoundError,PermissionError):pass
 return dict(out)
def summarize(folder,strategy,cfg):
 requests=list(map(json.loads,(folder/'requests.jsonl').open()));alltrace=[r for r in requests if r['phase']!='compile_warmup'];measured=[r for r in alltrace if r['phase']=='measurement'];reads=collections.Counter();writes=0;readbytes=first=repeat=0;direct=collections.Counter();admitted=reject=0;phase=False;start=None;last=None;tailstats={}
 if (folder/'events.jsonl').exists():
  for e in map(json.loads,(folder/'events.jsonl').open()):
   if e['kind']=='direct_io' or e['kind']=='lmcache_io':
    if e['is_write']:writes+=e['bytes']
    else:
     key=e.get('key',e.get('path'));readbytes+=e['bytes'];first+=e['bytes'] if reads[key]==0 else 0;repeat+=e['bytes'] if reads[key]>0 else 0;reads[key]+=1
    direct['direct' if e.get('direct',True) else 'buffered']+=1
   elif e['kind']=='commit':
    for row in e['decisions']:admitted+=bool(row[1]);reject+=not row[1]
   elif e['kind']=='bootstrap_stop':phase=True
   elif e['kind']=='drain':tailstats=e
 t0=min(r['planned_ns'] for r in alltrace);t1=max(r['end_ns'] for r in alltrace)
 result=dict(strategy=strategy,requests=len(alltrace),measurement_requests=len(measured),failed=sum(r['status']!='OK' for r in alltrace),unfinished=sum(r['output_tokens']!=r['target_output_tokens'] for r in alltrace),TTFT_ms=dist([r['TTFT_ms'] for r in measured if r['status']=='OK']),TPOT_ms=dist([r['TPOT_ms'] for r in measured if r.get('TPOT_ms') is not None]),ITL_ms=dist([t for r in measured for t in r.get('ITL_ms',[])]),elapsed_s=(t1-t0)/1e9,output_tokens=sum(r['output_tokens'] for r in alltrace),output_tokens_per_s=sum(r['output_tokens'] for r in alltrace)/((t1-t0)/1e9),kv_device_read_bytes=readbytes,kv_device_first_read_bytes=first,kv_device_repeat_read_bytes=repeat,kv_device_write_bytes=writes,kv_read_calls=sum(reads.values()),io_path_counts=dict(direct),generation_admitted=admitted,generation_rejected=reject,phase2_observed=phase,hbm_GiB=cfg['hbm_GiB'],dram_GiB=cfg['dram_GiB'],alpha=cfg['alpha'],medium='NVMe' if strategy=='ours' else 'DRAM-only',qualification='Single run, same fixed arrival trace; storage architectures differ. vLLM official CPU offload has no disk KV backing. LMCache and ours use O_DIRECT and chunk16. Actual alpha5/time_scale5 NVMe comparison; same frozen cache methods.')
 if tailstats:result['official_drain']=tailstats
 result['drain_rpc']=json.loads((folder/'drain_rpc.json').read_text())
 save(folder/'summary.json',result);return result

async def run(strategy,rows,cfg,gate=False):
 name=('gate_' if gate else '')+strategy;folder=ROOT/'runs'/name;folder.mkdir(parents=True,exist_ok=False);cache=ROOT/'cache'/name;cache.mkdir(parents=True,exist_ok=False)
 assert shutil.disk_usage(ROOT/'cache').free>(2 if gate else (20 if len(rows)<=128 else 70 if len(rows)<=1500 else 86))*2**30,'NVMe reserve'
 assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU busy'
 with socket.socket() as s:assert s.connect_ex(('127.0.0.1',8996))!=0
 dram=.5 if gate else cfg['dram_GiB'];argv=[PY,'-m','vllm.entrypoints.openai.api_server','--model',cfg['model'],'--served-model-name','servicekv-controlled','--host','127.0.0.1','--port','8996','--dtype','bfloat16','--block-size','16','--max-model-len','32768','--max-num-seqs','32','--max-num-batched-tokens','1024','--gpu-memory-utilization','0.85','--kv-cache-memory-bytes',str(int(cfg['hbm_GiB']*2**30)),'--enable-prefix-caching','--enable-chunked-prefill','--disable-log-requests','--generation-config','vllm','--seed','0','--disable-hybrid-kv-cache-manager']
 connector=dict(kv_connector='LMCacheConnectorV1',kv_role='kv_both') if strategy=='lmcache' else dict(kv_connector='OffloadingConnector',kv_role='kv_both',kv_connector_extra_config=dict(num_cpu_blocks=int(dram*2**30)//458752,eviction_policy='lru'))
 argv+=['--kv-transfer-config',json.dumps(connector)]
 env={k:v for k,v in os.environ.items() if k in ('HOME','USER','LOGNAME','PATH','LD_LIBRARY_PATH','LANG','CUDA_HOME','CUDA_PATH','HF_HOME')}
 env.update(VLLM_SERVER_DEV_MODE='1',VLLM_ATTENTION_BACKEND='FLASH_ATTN',FLASHINFER_DISABLE_VERSION_CHECK='1',OMP_NUM_THREADS='6',MKL_NUM_THREADS='6',TOKENIZERS_PARALLELISM='false',PYTHONHASHSEED='0',PYTHONPATH=str(ROOT/'hooks'),JOINT_STRATEGY=strategy,CONTROL_LOG=str(folder/'events.jsonl'),CONTROL_VERIFY='1' if gate else '0',CONTROL_POLICY='suffix_p95',SERVICEKV_NATIVE_HOTPATH='1',SERVICEKV_DECODE_RESERVE='1' if strategy=='ours' else '0',SERVICEKV_STREAM_STAGING='1' if strategy=='ours' else '0',SERVICEKV_STREAM_MAX_WAIT_MS='100' if strategy=='ours' else '0',CONTROL_SSD_BYTES=str(256*2**30),NATIVE_SSD_ROOT=str(cache),HBM_MODE='mean1024',HBM_CAPACITY_BYTES=str(int(cfg['hbm_GiB']*2**30)),RUN_DIR=str(folder),TRACE_INPUTS=str(ROOT/('gate_inputs.json' if gate else 'inputs.json')))
 if strategy=='lmcache':
  lmc=dict(chunk_size=16,local_cpu=True,max_local_cpu_size=dram,local_disk=str(cache),max_local_disk_size=256,save_decode_cache=True,use_layerwise=False,enable_async_loading=False,extra_config=dict(use_odirect=True))
  import yaml
  (folder/'lmcache.yaml').write_text(yaml.safe_dump(lmc));env.update(LMCACHE_CONFIG_FILE=str(folder/'lmcache.yaml'),LMCACHE_USE_EXPERIMENTAL='True')
 sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'run_suite.py',ROOT/'FROZEN_CONFIG.json',*sorted((ROOT/'hooks').glob('*.py'))]}
 save(folder/'command.json',dict(argv=argv,env=env,sources=sources,versions={k:importlib.metadata.version(k) for k in ['vllm','lmcache']},epoch=time.time(),stage='gate' if gate else 'main'))
 log=(folder/'server.log').open('w');proc=subprocess.Popen([PY,str(ROOT/'numa_exec.py'),*argv],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);status(state='starting',run=name,pid=proc.pid)
 monitor=None
 try:
  async with client.aiohttp.ClientSession(timeout=client.aiohttp.ClientTimeout(total=10800),connector=client.aiohttp.TCPConnector(limit=0,force_close=True)) as session:
   for _ in range(600):
    assert proc.poll() is None,('server_exit',proc.returncode)
    try:
     async with session.get(BASE+'/health',timeout=client.aiohttp.ClientTimeout(total=2)) as response:
      if response.status==200:break
    except (client.aiohttp.ClientError,asyncio.TimeoutError):pass
    await asyncio.sleep(1)
   else:raise TimeoutError('startup')
   io0=proc_io(proc.pid);save(folder/'process_io_start.json',io0)
   async def observe():
    while True:
     assert proc.poll() is None,('server_exit_during_workload',proc.returncode)
     assert shutil.disk_usage(ROOT/'cache').free>8*2**30
     async with session.get(BASE+'/metrics',timeout=client.aiohttp.ClientTimeout(total=15)) as response:text=await response.text()
     append(folder/'metrics.jsonl',dict(ns=time.monotonic_ns(),text=text));n=sum(1 for _ in (folder/'requests.jsonl').open()) if (folder/'requests.jsonl').exists() else 0
     status(state='running',run=name,pid=proc.pid,completed=n,requests=len(rows));await asyncio.sleep(10)
   monitor=asyncio.create_task(observe())
   warm=dict(rows[0],source_index=-1,prompt_token_ids=[900]*256,prompt_sha256=hashlib.sha256(json.dumps([900]*256).encode()).hexdigest(),output_length=4)
   result=await client.request(session,folder/'requests.jsonl',warm,'compile_warmup',time.perf_counter_ns());assert result['status']=='OK'
   save(folder/'CPU_TRACE_START.json',cpu(proc.pid))
   start=time.perf_counter_ns()+1_000_000_000;plans=[dict(index=r['source_index'],offset_s=(r['timestamp']-rows[0]['timestamp'])*(1 if gate else cfg['alpha'])) for r in rows];save(folder/'arrival_plan.json',plans)
   async def send(r,p):
    planned=start+int(p['offset_s']*1e9);await asyncio.sleep(max(0,(planned-time.perf_counter_ns())/1e9));return await client.request(session,folder/'requests.jsonl',r,'trace_warmup' if r['source_index']<18 else 'measurement',planned)
   if gate:
    # Sequential seed/reuse requests; the small gate CPU pool forces disk reuse.
    results=[]
    for i,r in enumerate(rows):
     if i==4:
      async with session.post(BASE+'/collective_rpc',json=dict(method='joint_drain',timeout=900),timeout=client.aiohttp.ClientTimeout(total=1000)) as response:
       assert response.status==200,await response.text()
      async with session.post(BASE+'/reset_prefix_cache') as response:assert response.status==200
     results.append(await client.request(session,folder/'requests.jsonl',r,'measurement',time.perf_counter_ns()))
     if i<4:
      async with session.post(BASE+'/collective_rpc',json=dict(method='joint_drain',timeout=1200),timeout=client.aiohttp.ClientTimeout(total=1300)) as response:
       assert response.status==200,('gate_seed_drain',await response.text())
   else:
    tasks=asyncio.gather(*(send(r,p) for r,p in zip(rows,plans)));done,_=await asyncio.wait([tasks,monitor],return_when=asyncio.FIRST_COMPLETED)
    if monitor in done:await monitor
    results=await tasks
   assert all(r['status']=='OK' and r['output_tokens']==r['target_output_tokens'] for r in results),'incomplete requests'
   save(folder/'CPU_TRACE_END.json',cpu(proc.pid))
   save(folder/'process_io_end_measurement.json',proc_io(proc.pid))
   status(state='draining',run=name,completed=len(results),pid=proc.pid)
   drain_start_ns=time.monotonic_ns()
   async with session.post(BASE+'/collective_rpc',json=dict(method='joint_drain',timeout=1200),timeout=client.aiohttp.ClientTimeout(total=1300)) as response:
    text=await response.text();assert response.status==200,('drain',response.status,text);(folder/'drain_rpc.json').write_text(text)
   save(folder/'PERSISTENCE_COMPLETION.json',dict(drain_ms=(time.monotonic_ns()-drain_start_ns)/1e6,cpu=cpu(proc.pid)))
   save(folder/'RUN_COMPLETE.json',dict(epoch=time.time(),requests=len(results),complete_decode=True))
 finally:
  if monitor:monitor.cancel();await asyncio.gather(monitor,return_exceptions=True)
  if proc.poll() is None:
   os.killpg(proc.pid,signal.SIGTERM)
   try:await asyncio.to_thread(proc.wait,60)
   except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);await asyncio.to_thread(proc.wait)
  log.close();save(folder/'CACHE_PRESERVED.json',dict(path=str(cache),KV_files_preserved=True))
 return summarize(folder,strategy,cfg)

def report(results):
 save(ROOT/'RESULTS.json',results)
 text='# Qwen alpha5/time_scale5 NVMe联合缓存对照\n\n相同HBM3GiB，DRAM8GiB，Qwen2.5-1.5B BF16，2000请求完整Decode，alpha5/time_scale5，每组1轮。vLLM为官方CPU offloading；联合策略为均值1024/W32及仅后缀P95/W128准入。\n\n| 策略 | 平均TTFT ms | P95 | P99 | 平均TPOT ms | 输出Token/s | NVMe读取GiB |\n|---|---:|---:|---:|---:|---:|---:|\n'
 for r in results:text+=f"| {r['strategy']} | {r['TTFT_ms']['mean']:.2f} | {r['TTFT_ms']['p95']:.2f} | {r['TTFT_ms']['p99']:.2f} | {r['TPOT_ms']['mean']:.2f} | {r['output_tokens_per_s']:.2f} | {r['kv_device_read_bytes']/2**30:.3f} |\n"
 text+='\n单轮无误差范围，不挑选轮次。本轮为真实NVMe。vLLM CPU offload没有磁盘KV备份，0磁盘读取可能对应重计算，不能用读盘数单独比较优劣。其余两组完整块持久化审计见各run/drain_rpc.json。完整输出、Token时序、配置、KV缓存目录均保留。\n'
 (ROOT/'REPORT.md').write_text(text)

async def suite():
 cfg=json.loads((ROOT/'FROZEN_CONFIG.json').read_text());status(state='waiting_gpu_lock',check_interval_seconds=1800)
 lock=open('/mnt/data/hcy/ssd_attribution_gpu.lock','a');await asyncio.to_thread(fcntl.flock,lock,fcntl.LOCK_EX)
 if not (ROOT/'inputs.json').exists():
  original=Path(cfg['input_source']);rows=json.loads(original.read_text())[:cfg['requests']]
  assert len(rows)==cfg['requests'];save(ROOT/'inputs.json',rows)
  save(ROOT/'INPUT_SOURCE.json',dict(path=str(original),sha256=hashlib.sha256(original.read_bytes()).hexdigest(),requests=len(rows),subset_sha256=hashlib.sha256((ROOT/'inputs.json').read_bytes()).hexdigest()))
 rows=json.loads((ROOT/'inputs.json').read_text());gates=json.loads((ROOT/'gate_inputs.json').read_text());reference=None;gate_results=[]
 for strategy in ['ours']:
  summary=await run(strategy,gates,cfg,True);gate_results.append(summary)
  requests=[r for r in map(json.loads,(ROOT/'runs'/('gate_'+strategy)/'requests.jsonl').open()) if r['phase']!='compile_warmup'];outputs={r['index']:r['output_sha256'] for r in requests}
  assert reference is None or outputs==reference,('gate_output_mismatch',strategy)
  old_gate=[json.loads(x) for x in Path('/mnt/data/hcy/ServiceKVPressure3_20261115/runs/gate_ours/requests.jsonl').read_text().splitlines()]
  assert outputs=={r['index']:r['output_sha256'] for r in old_gate if r['phase']!='compile_warmup'},'Frozen gate output mismatch'
  assert any(json.loads(x).get('kind')=='diagnostic_snapshot' for x in (ROOT/'runs/gate_ours/events.jsonl').open()),'observer not exercised'
  reference=outputs
  if strategy in ['lmcache','ours']:assert summary['kv_read_calls']>0 and not summary['io_path_counts'].get('buffered',0),'disk gate not exercised'
 save(ROOT/'GATE_PASS.json',gate_results)
 results=[]
 for strategy in ['ours']:
  results.append(await run(strategy,rows,cfg));report(results)
 status(state='complete',groups=1);save(ROOT/'ALL_COMPLETE.json',dict(epoch=time.time(),groups=1,requests_per_group=len(rows)))

async def main():
 task=asyncio.create_task(suite())
 while not task.done():
  await asyncio.wait([task],timeout=1800)
  if not task.done():append(ROOT/'CHECKS_30MIN.jsonl',dict(epoch=time.time(),status=json.loads((ROOT/'STATUS.json').read_text())))
 await task
if __name__=='__main__':
 try:asyncio.run(main())
 except BaseException as e:
  save(ROOT/'FAILED.json',dict(epoch=time.time(),error=repr(e),traceback=traceback.format_exc()));status(state='failed',error=repr(e));raise

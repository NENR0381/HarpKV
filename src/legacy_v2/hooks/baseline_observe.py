"""Read-only baseline I/O observation and after-run persistence audit."""
import hashlib,json,os,threading,time
from pathlib import Path
DISKS=[];ENGINES=[];LOCK=threading.Lock();DIGEST={};EXPECTED=set()
def install_official(module):
 import torch
 from vllm.v1.kv_offload.mediums import GPULoadStoreSpec
 from vllm.v1.kv_offload.worker.cpu_gpu import CpuGpuOffloadingHandler
 original=CpuGpuOffloadingHandler.transfer_async
 def ordered(self,job_id,spec):
  if isinstance(spec[0],GPULoadStoreSpec):self.d2h_stream.wait_stream(torch.cuda.current_stream())
  return original(self,job_id,spec)
 CpuGpuOffloadingHandler.transfer_async=ordered
 emit('official_correctness_dependency',D2H_waits_compute_stream=True,LRU_unchanged=True,CPU_offloading_unchanged=True)
def emit(kind,**kw):
 with LOCK:
  with open(os.environ['CONTROL_LOG'],'a') as f:f.write(json.dumps(dict(kind=kind,ns=time.monotonic_ns(),**kw),default=str)+'\n')
def install_disk(module):
 cls=module.LocalDiskBackend;init=cls.__init__;write=cls.write_file;read=cls.read_file;submit=cls.submit_put_task
 def start(self,*a,**kw):
  init(self,*a,**kw);DISKS.append(self);emit('lmcache_backend',use_odirect=self.use_odirect,max_bytes=self.max_cache_size)
 def put(self,key,*a,**kw):
  EXPECTED.add(key);return submit(self,key,*a,**kw)
 def wr(self,buffer,path):
  t=time.monotonic_ns();result=write(self,buffer,path)
  if os.environ.get('CONTROL_VERIFY')=='1':DIGEST[str(path)]=hashlib.sha256(buffer).hexdigest()
  emit('lmcache_io',is_write=True,path=str(path),bytes=len(buffer),direct=bool(self.use_odirect and len(buffer)%self.os_disk_bs==0),start_ns=t,end_ns=time.monotonic_ns());return result
 def rd(self,key,buffer,path):
  t=time.monotonic_ns();result=read(self,key,buffer,path)
  if os.environ.get('CONTROL_VERIFY')=='1':assert hashlib.sha256(buffer).hexdigest()==DIGEST[str(path)],'LMCache disk content mismatch'
  emit('lmcache_io',is_write=False,path=str(path),bytes=len(buffer),direct=bool(self.use_odirect and len(buffer)%self.os_disk_bs==0),start_ns=t,end_ns=time.monotonic_ns());return result
 cls.__init__=start;cls.submit_put_task=put;cls.write_file=wr;cls.read_file=rd
def install_engine(module):
 cls=module.LMCacheEngine;init=cls.__init__
 def start(self,*a,**kw):init(self,*a,**kw);ENGINES.append(self)
 cls.__init__=start
def install_worker(module):
 def drain(worker):
  import torch
  torch.cuda.synchronize()
  strategy=os.environ['JOINT_STRATEGY']
  if strategy=='ours':
   import controlled_ssd
   m=controlled_ssd._manager;assert m is not None;m.drain();return dict(strategy=strategy,counts=dict(m.counts))
  if strategy=='vllm':return dict(strategy=strategy,official_CPU_offloading=True)
  assert len(DISKS)==1,('disk_backends',len(DISKS));disk=DISKS[0]
  engine=next(x for x in ENGINES if getattr(x,'storage_manager',None) and disk in x.storage_manager.storage_backends.values())
  expected=set();folder=Path(os.environ['RUN_DIR']);inputs=json.loads(Path(os.environ['TRACE_INPUTS']).read_text());byindex={r['source_index']:r for r in inputs};maxprefix={}
  for r in map(json.loads,(folder/'requests.jsonl').open()):
   if r['phase']=='compile_warmup':continue
   tokens=byindex[r['index']]['prompt_token_ids']+r['token_ids'][:-1];tokens=tokens[:len(tokens)//16*16]
   for item in engine.token_database.process_tokens(tokens=tokens):expected.add(item[2])
   maxprefix[r['index']]=len(tokens)
  deadline=time.monotonic()+900
  while True:
   with disk.disk_worker.put_lock:pending=len(disk.disk_worker.put_tasks)
   missing=expected-set(disk.dict)
   if pending==0 and not missing:break
   assert time.monotonic()<deadline,('incomplete_LMCache_persistence',pending,len(missing))
   time.sleep(.2)
  assert all(k in disk.dict for k in EXPECTED),('submitted_not_persisted',len(EXPECTED-set(disk.dict)))
  # After the measured interval, synchronize files without changing serving I/O.
  for key in disk.dict:
   fd=os.open(disk._key_to_path(key),os.O_RDONLY)
   try:os.fsync(fd)
   finally:os.close(fd)
  result=dict(strategy=strategy,expected_full_blocks=len(expected),persistent_blocks=len(disk.dict),missing=0,pending=0,all_full_Prefill_Decode_checked=True,requests=len(maxprefix))
  emit('baseline_drain',**result);return result
 module.Worker.joint_drain=drain

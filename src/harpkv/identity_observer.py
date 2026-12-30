"""Observation only: identity lifecycle and logical IO/task timing. No policy decisions."""
import os,json,time,threading,itertools
from pathlib import Path
class Trace:
 def __init__(self,path):
  self.path=Path(path);self.file=self.path.open('a',buffering=1024*1024);self.lock=threading.Lock();self.rows=0;self.cpu_ns=0;self.wall_ns=0;self.seq=itertools.count();self.last_flush=0
 def emit(self,kind,**kw):
  cpu=time.thread_time_ns();start=time.monotonic_ns();row={'kind':kind,'ns':start,**kw};line=json.dumps(row,separators=(',',':'))+'\n'
  with self.lock:
   self.file.write(line);self.rows+=1;self.cpu_ns+=time.thread_time_ns()-cpu;self.wall_ns+=time.monotonic_ns()-start
 def flush(self):
  with self.lock:
   self.file.flush();data={'rows':self.rows,'observer_thread_cpu_ns':self.cpu_ns,'observer_call_wall_ns':self.wall_ns,'observational_only':True}
  (self.path.parent/'observer_stats.json').write_text(json.dumps(data))
def install(m):
 if os.environ.get('SERVICEKV_ENABLE_OBSERVER')!='1' or not os.environ.get('SERVICEKV_IDENTITY_TRACE'):return
 assert not hasattr(m,'sk_identity_trace');t=Trace(os.environ['SERVICEKV_IDENTITY_TRACE']);m.sk_identity_trace=t
 if os.environ.get('SERVICEKV_EXTRA_OBSERVATION')=='1':
  from .parameter_hbm_observer import install as install_hbm
  from vllm.v1.core.block_pool import BlockPool
  from vllm.v1.core.kv_cache_manager import KVCacheManager
  install_hbm(BlockPool,KVCacheManager,t)
 def key_id(k):return bytes(k).hex() if isinstance(k,(bytes,bytearray)) else repr(k)
 def kk(keys):return [key_id(k) for k in keys]
 def role(k):return 'generated_retained' if k in m.sk_retained else ('consumed_read' if k in m.sk_read and k in m.sk_consumed else ('unconsumed_read' if k in m.sk_read else ('generated_staging' if k in m.sk_generated else 'other')))
 block_bytes=m.sk_block_bytes or getattr(m.primary_tier,'_block_size',0)
 t.emit('init',capacity_blocks=m.sk_capacity,block_bytes=block_bytes,scope='Full identity metadata only; no payload copies or cache decisions')
 old=m.sk_evicted
 def evicted(keys,cause):
  keys=tuple(keys);t.emit('evict',keys=kk(keys),roles=[role(k) for k in keys],cause=cause);return old(keys,cause)
 m.sk_evicted=evicted
 old_prepare=m.prepare_store
 def prepare(keys,ctx):
  result=old_prepare(keys,ctx)
  if result is not None:
   ks=tuple(result.keys_to_store);t.emit('generate_allocate',keys=kk(ks),end_tokens=[ctx.get_offload_key_position(k) for k in ks],req_id=getattr(ctx,'req_id',None),eligible=[m.sk_generated.get(k) for k in ks])
  return result
 m.prepare_store=prepare
 old_drop=m.sk_drop_idle
 def drop(key):
  chunk=m.primary_tier._policy.get(key);refs=None if chunk is None else chunk.ref_cnt;result=old_drop(key);t.emit('generation_drop',key=key_id(key),ref_before=refs,present_after=m.primary_tier._policy.get(key) is not None,pinned_pending=key in m.sk_reject_pending);return result
 m.sk_drop_idle=drop
 old_commit=m.sk_after_persist
 def commit(keys):
  keys=tuple(keys);before=[m.sk_generated.get(k) for k in keys];consumed=[k in m.sk_consumed for k in keys];result=old_commit(keys);actions=[]
  for k,eligible,was_consumed in zip(keys,before,consumed):
   if eligible is None:action='not_current_generation'
   elif was_consumed:action='already_consumed_read'
   elif k in m.sk_retained:action='admit'
   else:action='reject_budget' if eligible else 'reject_hbm_prefix'
   actions.append(action)
  t.emit('commit_admission',keys=kk(keys),actions=actions,pending=[k in m.sk_reject_pending for k in keys],budget=m.sk_budget(),retained=len(m.sk_retained),staging=len(m.sk_generated),reserve=m.sk_reserve.reserve,phase=m.sk_phase)
  return result
 m.sk_after_persist=commit
 old_load=m.complete_load
 def load(keys,ctx):
  keys=tuple(keys);roles=[role(k) for k in keys];result=old_load(keys,ctx);t.emit('consume',keys=kk(keys),roles_before=roles,req_id=getattr(ctx,'req_id',None));return result
 m.complete_load=load
 for tier in m.secondary_tiers:
  old_submit=tier.submit_load
  def submit(job,old_submit=old_submit):
   t.emit('ssd_restore_submit',job_id=job.job_id,keys=kk(job.keys),req_id=job.req_context.req_id);return old_submit(job)
  tier.submit_load=submit
  old_store=tier.submit_store
  def store(job,old_store=old_store):
   t.emit('ssd_store_submit',job_id=job.job_id,keys=kk(job.keys),req_id=job.req_context.req_id);return old_store(job)
  tier.submit_store=store
  old_finished=tier.get_finished_jobs
  def finished(old_finished=old_finished):
   for result in old_finished():
    t.emit('ssd_job_finish',job_id=result.job_id,success=result.success);yield result
  tier.get_finished_jobs=finished
  pool=tier._pool
  for direction in ['load','store']:
   enqueue=getattr(pool,'enqueue_'+direction)
   def enq(job_id,n_tasks,tasks,enqueue=enqueue,direction=direction):
    queued=time.monotonic_ns();wrapped=[];ids=[]
    for task in tasks:
     tid=next(t.seq);ids.append(tid)
     def work(task=task,tid=tid,job_id=job_id,queued=queued,direction=direction,pool=pool):
      start=time.monotonic_ns();t.emit('task_start',task_id=tid,job_id=job_id,direction=direction,queued_ns=queued,start_ns=start,queue_wait_ns=start-queued,worker_name=threading.current_thread().name,worker_native_id=threading.get_native_id(),worker_count=len(pool._threads),load_depth_approx=len(pool._load_q),store_depth_approx=len(pool._store_q));success=False
      try:
       value=task();success=True;return value
      finally:t.emit('task_end',task_id=tid,job_id=job_id,direction=direction,start_ns=start,end_ns=time.monotonic_ns(),success=success,worker_name=threading.current_thread().name,worker_native_id=threading.get_native_id())
     wrapped.append(work)
    assert len(wrapped)==n_tasks;t.emit('task_enqueue',job_id=job_id,direction=direction,task_ids=ids,queued_ns=queued);return enqueue(job_id,n_tasks,wrapped)
   setattr(pool,'enqueue_'+direction,enq)
 old_snapshot=m.sk_snapshot
 def snapshot(force=False):
  result=old_snapshot(force)
  now=time.monotonic()
  if force or now-t.last_flush>=2:t.last_flush=now;t.flush()
  return result
 m.sk_snapshot=snapshot

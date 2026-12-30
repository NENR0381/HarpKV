"""Experimental UniProc/TP1 block-job completion bridge; native GPU release unchanged."""
import os,queue,collections,time

def install(module):
 import controlled_ssd as cs
 native_fast=os.environ.get('SERVICEKV_NATIVE_HOTPATH')=='1'
 from vllm.v1.kv_offload.worker.worker import OffloadingWorker
 cls=cs.DiskManager
 init=cls.__init__;allocate=cls.allocate;complete=cls.complete_store;poll=cls.poll;drain=cls.drain;lookup=cls.lookup
 def start(self,*a,**kw):
  init(self,*a,**kw)
  self.stream_pid=os.getpid();self.stream_events=queue.SimpleQueue()
  self.stream_ready=collections.OrderedDict();self.stream_epoch={};self.stream_slots={}
  self.stream_chunk=32;self.stream_limit=128;self.stream_polling=False
  self.stream_wait_ns=int(float(os.environ.get('SERVICEKV_STREAM_MAX_WAIT_MS','0'))*1e6)
  assert 0<=self.stream_wait_ns<=100_000_000
  self.stream_ready_since={};self.stream_clock=time.monotonic_ns;self.stream_force=False
  self.stream_urgent_keys=()
  cs.emit('stream_staging_config',chunk_blocks=32,max_write_inflight_blocks=128,
          completion='successful actual D2H job event',native_GPU_request_release=True,
          extra_payload_buffers=0,scope='UniProc TP1 only',max_coalesce_ms=self.stream_wait_ns/1e6)
 def alloc(self,hashes,cause):
  out=allocate(self,hashes,cause)
  if out:
   for key in out.block_hashes_to_store:
    slot=self.blocks[key].block_id;epoch=self.stream_epoch.get(slot,0)+1
    self.stream_epoch[slot]=epoch;self.stream_slots[slot]=(key,epoch)
  return out
 def validate(self,ticket):
  key,slot,epoch=ticket
  assert self.stream_slots.get(slot)==(key,epoch),'Stale completion slot epoch'
  assert key in self.blocks and self.blocks[key].block_id==slot,'Completion identity mismatch'
  assert key in self.staging and self.blocks[key].ref_cnt==-1,'Unsafe staging completion'
 def ready(self,tickets,origin):
  for ticket in tickets:
   key=ticket[0]
   if key in self.disk or key in self.writing or key in self.stream_ready:continue
   validate(self,ticket);self.stream_ready[key]=ticket;self.stream_ready_since[key]=self.stream_clock()
  cs.emit('stream_ready',origin=origin,keys=[cs.identity(t[0]) for t in tickets],queued=len(self.stream_ready))
 def finish(self,hashes,success=True):
  assert success,'Failed GPU store'
  tickets=[]
  for key in hashes:
   if key in self.disk or key in self.writing or key in self.stream_ready:continue
   block=self.blocks[key];slot=block.block_id
   tickets.append((key,slot,self.stream_epoch[slot]))
  ready(self,tickets,'native_finished_sending')
  self.poll()
 def flush(self):
  if native_fast and not self.stream_ready:return
  in_flight=self.write_inflight_blocks
  while self.stream_ready and in_flight<self.stream_limit:
   oldest=next(iter(self.stream_ready))
   age=self.stream_clock()-self.stream_ready_since[oldest]
   if len(self.stream_ready)<self.stream_chunk and age<self.stream_wait_ns and not self.stream_force:
    break
   n=min(self.stream_chunk,self.stream_limit-in_flight,len(self.stream_ready));keys=[]
   for _ in range(n):
    key,ticket=self.stream_ready.popitem(last=False);validate(self,ticket);keys.append(ticket[0])
    wait=self.stream_clock()-self.stream_ready_since.pop(key)
    self.counts['stream_coalesce_wait_ns_sum']+=wait
    self.counts['stream_coalesce_wait_ns_max']=max(self.counts['stream_coalesce_wait_ns_max'],wait)
    self.counts['stream_coalesce_wait_samples']+=1
   self.counts['stream_write_batches']+=1
   self.counts['stream_forced_batches']+=int(self.stream_force)
   start=time.thread_time_ns();complete(self,keys,True)
   self.counts['stream_batch_submit_cpu_ns']+=time.thread_time_ns()-start
   in_flight+=n
 def polling(self):
  if self.stream_polling:return
  started=time.thread_time_ns()
  self.stream_polling=True
  try:
   while True:
    try:tickets=self.stream_events.get_nowait()
    except queue.Empty:break
    ready(self,tickets,'D2H_job')
   if native_fast and not self.pending and not self.stream_ready:
    self.sample()
    return
   poll(self)
   previous=self.stream_force
   if self.stream_wait_ns and any(k in self.stream_ready for k in self.stream_urgent_keys):self.stream_force=True
   try:flush(self)
   finally:self.stream_force=previous
  finally:
   self.stream_polling=False
   self.counts['stream_poll_cpu_ns']+=time.thread_time_ns()-started
 def draining(self):
  previous=self.stream_force;self.stream_force=True
  try:
   self.poll()
   while self.pending or self.stream_ready or not self.stream_events.empty():
    for future,_,_ in list(self.pending):future.result()
    self.poll()
   return drain(self)
  finally:self.stream_force=previous
 def demand(self,hashes):
  if not self.stream_wait_ns:return lookup(self,hashes)
  hashes=list(hashes);previous=self.stream_urgent_keys;self.stream_urgent_keys=hashes
  try:return lookup(self,hashes)
  finally:self.stream_urgent_keys=previous
 cls.__init__=start;cls.allocate=alloc;cls.complete_store=finish;cls.poll=polling;cls.drain=draining
 cls.lookup=demand

 sched=module.OffloadingConnectorScheduler;build=sched.build_connector_meta;update=sched.update_connector_output
 def scheduler_poll(self):
  m=self.manager;previous=m.stream_force
  if m.stream_wait_ns and not self._requests:m.stream_force=True
  try:m.poll()
  finally:m.stream_force=previous
 def metadata(self,*a,**kw):
  scheduler_poll(self);meta=build(self,*a,**kw);tickets={}
  for rid,(_,dst) in meta.reqs_to_store.items():
   batch=[]
   for raw in dst.block_ids:
    slot=int(raw);key,epoch=self.manager.stream_slots[slot];ticket=(key,slot,epoch)
    validate(self.manager,ticket);batch.append(ticket)
   tickets[rid]=batch
  meta.servicekv_store_tickets=tickets
  return meta
 def output(self,*a,**kw):
  result=update(self,*a,**kw);scheduler_poll(self);return result
 sched.build_connector_meta=metadata;sched.update_connector_output=output

 worker=module.OffloadingConnectorWorker
 def store(self,meta):
  m=cs._manager
  assert m is not None and m.stream_pid==os.getpid(),'Stream staging requires same-process UniProc TP1'
  if not hasattr(self.worker,'servicekv_tickets'):self.worker.servicekv_tickets={}
  for rid,spec in meta.reqs_to_store.items():
   job=self._generate_job_id();self._jobs[job]=(rid,True);self._store_jobs[rid].add(job)
   self.worker.servicekv_tickets[job]=meta.servicekv_store_tickets[rid]
   assert self.worker.transfer_async(job,spec)
 worker.start_store_kv=store
 get_finished=OffloadingWorker.get_finished
 def finished(self):
  results=get_finished(self)
  for job,success in results:
   tickets=getattr(self,'servicekv_tickets',{}).pop(job,None)
   if tickets is not None:
    assert success,'D2H failure must not publish staging'
    m=cs._manager;assert m is not None and m.stream_pid==os.getpid()
    m.stream_events.put(tickets)
    cs.emit('stream_D2H_complete',job=job,keys=[cs.identity(t[0]) for t in tickets])
  return results
 OffloadingWorker.get_finished=finished
 # Exposed only for CPU protocol tests.
 cls.stream_validate=validate;cls.stream_mark_ready=ready

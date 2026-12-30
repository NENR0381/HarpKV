"""Admission-only conservative target-length reservations; no queue reordering."""
import os,time,collections
context=None
totals=collections.Counter()

def reservation(manager,requests,candidate,new_computed_blocks=None):
 """One full-attention group, block16, no speculation/encoder. No allocator mutation."""
 mgr=manager.coordinator.single_type_managers[0];pool=manager.block_pool
 free=pool.get_num_free_blocks();future=0
 for rid,blocks in mgr.req_to_blocks.items():
  if not blocks:continue
  req=requests.get(rid)
  if req is None:continue # finished D2H-pinned GPU blocks remain charged by free
  target=(req.num_prompt_tokens+req.max_tokens-1+15)//16
  future+=max(0,target-len(blocks))
 own=mgr.req_to_blocks.get(candidate.request_id,[])
 if own:return True,dict(free=free,reserved=future,existing_owner=True)
 cached=[] if new_computed_blocks is None else new_computed_blocks.blocks[0]
 target=(candidate.num_prompt_tokens+candidate.max_tokens-1+15)//16
 incremental=max(0,target-len(cached))+sum(b.ref_cnt==0 and not b.is_null for b in cached)
 return incremental+future<=free,dict(free=free,reserved=future,candidate_increment=incremental,target=target)

def install(module,kind):
 if kind=='diagnostic_scheduler':
  cls=module.Scheduler;orig=cls.schedule
  def schedule(self,*a,**kw):
   global context
   context=self
   try:return orig(self,*a,**kw)
   finally:context=None
  cls.schedule=schedule
 else:
  cls=module.KVCacheManager;orig=cls.allocate_slots
  def allocate(self,request,num_new_tokens,*args,**kwargs):
   if context is not None and request.status.name!='RUNNING':
    assert len(self.coordinator.single_type_managers)==1
    assert not kwargs.get('num_lookahead_tokens',0) and not kwargs.get('num_encoder_tokens',0)
    blocks=kwargs.get('new_computed_blocks',args[1] if len(args)>1 else None)
    start=time.perf_counter_ns()
    ok,info=reservation(self,context.requests,request,blocks)
    import controlled_ssd as cs
    if cs._manager is not None:
     cs._manager.counts['decode_reserve_decision_ns']+=time.perf_counter_ns()-start
     cs._manager.counts['decode_reserve_decisions']+=1
    if not ok:
     totals['blocked']+=1
     if cs._manager is not None:cs._manager.counts['decode_reserve_blocked']+=1
     from controlled_ssd import emit
     now=time.monotonic_ns()
     if now-totals['last_log']>500_000_000:
      emit('decode_reserve_block',rid=request.request_id,blocked=totals['blocked'],**info)
      totals['last_log']=now
     return None
   return orig(self,request,num_new_tokens,*args,**kwargs)
  cls.allocate_slots=allocate

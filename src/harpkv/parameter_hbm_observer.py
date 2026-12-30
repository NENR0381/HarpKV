"""Observation-only HBM wrapper draft. Lease=allocation episode, never GPU completion."""
import contextvars,functools,threading,time
_ctx=contextvars.ContextVar('parameter_hbm_request',default=None)
_trace=None
_all_leases={}
def identity(k):return bytes(k).hex() if isinstance(k,(bytes,bytearray)) else repr(k)
def install(pool_cls,manager_cls,trace):
 global _trace
 _trace=trace
 if getattr(pool_cls,'_parameter_observer_installed',False):return
 pool_cls._parameter_observer_installed=True
 leases=_all_leases
 def emit(kind,**kw):trace.emit(kind,context=_ctx.get(),**kw)
 def wrap(cls,name,factory):setattr(cls,name,factory(getattr(cls,name)))
 def scope(original):
  @functools.wraps(original)
  def call(self,request,*a,**kw):
   token=_ctx.set(dict(request_id=getattr(request,'request_id',None),prompt_tokens=getattr(request,'num_prompt_tokens',None)))
   try:return original(self,request,*a,**kw)
   finally:_ctx.reset(token)
  return call
 for name in ['get_computed_blocks','allocate_slots','cache_blocks','free']:
  if hasattr(manager_cls,name):wrap(manager_cls,name,scope)
 # cache_full_blocks supplies request even if called outside manager request scope.
 wrap(pool_cls,'cache_full_blocks',scope)
 def alloc(original):
  def call(self,*a,**kw):
   result=original(self,*a,**kw)
   if result:
    for b in result:leases[(id(self),b.block_id)]=leases.get((id(self),b.block_id),0)+1
    emit('hbm_allocate',pool=id(self),blocks=[dict(block=b.block_id,lease=leases[(id(self),b.block_id)],refs=b.ref_cnt) for b in result])
   return result
  return call
 wrap(pool_cls,'get_new_blocks',alloc)
 def insert(original):
  def call(self,block_hash_with_group_id,block,num_tokens):
   key=block_hash_with_group_id
   existed=self.cached_block_hash_to_block.contain(key,block.block_id);result=original(self,key,block,num_tokens)
   if not existed:emit('hbm_hash_insert',pool=id(self),block=block.block_id,lease=leases.get((id(self),block.block_id)),key=identity(key),end_tokens=num_tokens,refs=block.ref_cnt)
   return result
  return call
 wrap(pool_cls,'_insert_block_hash',insert)
 def remove(original):
  def call(self,block):
   result=original(self,block)
   if result:emit('hbm_hash_remove',pool=id(self),block=block.block_id,lease=leases.get((id(self),block.block_id)),keys=[identity(k) for k in result],refs=block.ref_cnt)
   return result
  return call
 wrap(pool_cls,'_remove_cached_block_hashes',remove)
 def lookup(original):
  def call(self,block_hash,kv_cache_group_ids):
   result=original(self,block_hash,kv_cache_group_ids)
   emit('hbm_lookup',pool=id(self),query=identity(block_hash),groups=kv_cache_group_ids,hit=result is not None,blocks=None if result is None else [dict(block=b.block_id,lease=leases.get((id(self),b.block_id))) for b in result]);return result
  return call
 wrap(pool_cls,'get_cached_block',lookup)
 for method,kind in [('touch','hbm_acquire'),('free_blocks','hbm_release')]:
  def factory(original,kind=kind):
   def call(self,blocks):
    blocks=list(blocks);result=original(self,blocks)
    if blocks:emit(kind,pool=id(self),blocks=[dict(block=b.block_id,lease=leases.get((id(self),b.block_id)),refs=b.ref_cnt) for b in blocks])
    return result
   return call
  wrap(pool_cls,method,factory)
 emit('hbm_observer_installed',scope='CPU hash publication/lookup/ref lifecycle only; allocation lease; no GPU timing, initial unobserved blocks left-censored')

def record_publication_rejection(pool,request,block,keep,index):
 if _trace is None:return
 keys=[block.block_hash,*getattr(pool,'cached_block_hashes_by_block',{}).get(block.block_id,())]
 _trace.emit('hbm_publication_reject',pool=id(pool),request_id=request.request_id,block=block.block_id,lease=_all_leases.get((id(pool),block.block_id)),keys=[identity(k) for k in keys if k is not None],keep_blocks=keep,position_block=index,refs=block.ref_cnt,scope='lookup publication rejected; not physical GPU block deallocation')

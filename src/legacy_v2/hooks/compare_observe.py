"""Common first-accepted GPU allocation coverage; no allocation or policy changes."""
def install(module,kind):
 if kind!='diagnostic_kv':return
 cls=module.KVCacheManager;original=cls.allocate_slots;seen=set()
 def allocate(self,request,num_new_tokens,*args,**kw):
  first=request.request_id not in seen and request.status.name!='RUNNING'
  hbm=request.num_computed_tokens+kw.get('num_new_computed_tokens',args[0] if args else 0)
  external=num_new_tokens if kw.get('delay_cache_blocks',False) else 0
  result=original(self,request,num_new_tokens,*args,**kw)
  if result is not None and first:
   seen.add(request.request_id)
   from pressure_observe import emit
   emit('first_admission',rid=request.request_id,hbm_tokens=hbm,external_tokens=external,
        prompt_tokens=request.num_prompt_tokens,scope='first accepted allocation, not all repeated prefix queries')
  return result
 cls.allocate_slots=allocate

"""Isolated HBM admission experiment; full active KV and SSD backing stay intact."""
import collections,math,os,statistics

class MeanController:
 def __init__(self,capacity_blocks,window=64):
  self.capacity=capacity_blocks;self.window=window;self.ledger=collections.deque(maxlen=window-1);self.samples=collections.deque();self.ghost=collections.OrderedDict();self.clock=0;self.ordinal=0
 def choose(self,keys,possible_blocks):
  i=self.ordinal;self.ordinal+=1
  while self.samples and self.samples[0][2]<i-self.window:self.samples.popleft()
  # One observed source/consumer pair, represented by its deepest matching key.
  pairs={}
  for key in keys:
   if key in self.ghost:
    oldclock,oldi=self.ghost[key]
    if i>oldi:pairs[oldi]=(max(0,self.clock-oldclock),i-oldi,i)
  self.samples.extend(pairs.values())
  distance=statistics.median(x[0] for x in self.samples) if self.samples else 0
  gap=statistics.median(x[1] for x in self.samples) if self.samples else 0
  target=32.0
  if distance>0 and gap>0:target=(self.capacity/distance)*(distance/gap)
  allowance=max(0,math.floor(target*(len(self.ledger)+1)-sum(self.ledger)))
  keep=min(possible_blocks,allowance)
  inherited=sum(self.ledger)>target*(len(self.ledger)+1)+1e-8
  assert inherited or sum(self.ledger)+keep<=target*(len(self.ledger)+1)+1e-8
  self.ledger.append(keep)
  for key in keys:
   self.ghost[key]=(self.clock,i);self.ghost.move_to_end(key)
  while len(self.ghost)>131072:self.ghost.popitem(last=False)
  return keep,dict(reference_tokens=target*16,competition_blocks=distance,reuse_request_gap=gap,samples=len(self.samples),inherited_overlimit=inherited,ordinal=i,reserved_prefix_tokens=keep*16)

def install(module):
 from controlled_ssd import emit
 from vllm.v1.core.block_pool import BlockPool
 mode=os.environ.get('HBM_MODE','none');assert mode in ('none','fixed512','ghostmean64','mean1024')
 controller=MeanController(int(os.environ['HBM_CAPACITY_BYTES'])//458752,window=32)
 decisions={};denied=set();counters=collections.defaultdict(collections.Counter);pending={};seen_alloc=set()
 cls=module.OffloadingConnectorScheduler;match=cls.get_num_new_matched_tokens;allocated=cls.update_state_after_alloc;finished=cls.request_finished
 def choose(request):
  if request.request_id in decisions:return decisions[request.request_id]
  possible=max(0,(request.num_prompt_tokens+request.max_tokens-1)//16)
  if mode=='none':keep=possible;info={}
  elif mode=='fixed512':keep=min(possible,32);info={}
  elif mode=='mean1024':
   keep=min(possible,max(0,64*(len(controller.ledger)+1)-sum(controller.ledger)))
   info=dict(reference_tokens=1024,prior_requests=len(controller.ledger),prior_retained_tokens=sum(controller.ledger)*16)
   controller.ledger.append(keep)

  else:keep,info=controller.choose(request.block_hashes,possible)
  decisions[request.request_id]=keep
  emit('hbm_cutoff',rid=request.request_id,mode=mode,cutoff_tokens=keep*16,prompt_tokens=request.num_prompt_tokens,max_output_tokens=request.max_tokens,**info)
  return keep
 def matched(self,request,computed):
  choose(request);pending[request.request_id]=computed
  return match(self,request,computed)
 def alloc(self,request,blocks,external):
  if request.request_id not in seen_alloc:
   seen_alloc.add(request.request_id);emit('hbm_admission',rid=request.request_id,hbm_hit_tokens=pending.get(request.request_id,0),external_tokens=external,prompt_tokens=request.num_prompt_tokens)
  return allocated(self,request,blocks,external)
 original_cache=BlockPool.cache_full_blocks;original_free=BlockPool.free_blocks;original_evict=BlockPool._maybe_evict_cached_block
 def cache(self,request,blocks,num_cached_blocks,num_full_blocks,block_size,kv_cache_group_id,*args,**kwargs):
  keep=choose(request)
  result=original_cache(self,request,blocks,num_cached_blocks,num_full_blocks,block_size,kv_cache_group_id,*args,**kwargs)
  accepted=max(0,min(num_full_blocks,keep)-num_cached_blocks);controller.clock+=accepted
  counters[request.request_id]['published']+=max(0,num_full_blocks-num_cached_blocks)
  counters[request.request_id]['admitted']+=accepted
  if mode!='none':
   for block in blocks[max(num_cached_blocks,keep):num_full_blocks]:
    if block.block_hash is not None:
     self.cached_block_hash_to_block.pop(block.block_hash,block.block_id);denied.add(block.block_id)
  return result
 def evict(self,block):
  if block.block_id in denied:
   denied.remove(block.block_id);block.reset_hash();return True
  return original_evict(self,block)
 def free(self,ordered_blocks):
  blocks=list(ordered_blocks);released=[b for b in blocks if b.block_id in denied and b.ref_cnt==1 and not b.is_null]
  original_free(self,blocks)
  # Only inactive, unadmitted empty slots are recycled first. Admitted LRU order is unchanged.
  for block in released:
   assert block.ref_cnt==0;self._maybe_evict_cached_block(block);self.free_block_queue.remove(block)
  if released:
   q=self.free_block_queue;head=q.fake_free_list_head;following=head.next_free_block
   for block in released:head.next_free_block=block;block.prev_free_block=head;head=block
   head.next_free_block=following;following.prev_free_block=head;q.num_free_blocks+=len(released)
 def finish(self,request,block_ids):
  result=finished(self,request,block_ids)
  emit('hbm_request_stats',rid=request.request_id,cutoff_tokens=decisions.get(request.request_id,0)*16,**dict(counters.pop(request.request_id,{})))
  return result
 cls.get_num_new_matched_tokens=matched;cls.update_state_after_alloc=alloc;cls.request_finished=finish
 BlockPool.cache_full_blocks=cache
 if mode!='none':BlockPool.free_blocks=free;BlockPool._maybe_evict_cached_block=evict
 if os.environ.get('CONTROL_POLICY') == 'suffix_p95':
  previous_hashes = cls._get_block_hashes
  native_hashes=os.environ.get('SERVICEKV_NATIVE_HOTPATH')=='1'
  from native_hotpath import HashSpan
  def suffix_hashes(self,request,*args,**kwargs):
   raw=previous_hashes(self,request,*args,**kwargs)
   if native_hashes:
    return HashSpan(raw,kwargs.get('start_idx',args[0] if args else 0),choose(request))
   result = list(raw)
   start = kwargs.get('start_idx',args[0] if args else 0)
   cutoff = choose(request)
   for i,key in enumerate(result):
    self.manager.suffix_candidates[key] = (start+i >= cutoff)
   return result
  cls._get_block_hashes = suffix_hashes
 emit('hbm_policy_config',mode=mode,capacity_blocks=controller.capacity,window_requests=32,fixed_tokens=1024,scope='all_requests_including_decode_prefix',active_KV_unchanged=True,full_SSD_backing=True)

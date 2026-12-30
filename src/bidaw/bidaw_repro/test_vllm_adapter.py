"""Run with the actual serving environment; no GPU allocations required."""
import unittest,time
from collections import defaultdict
from types import SimpleNamespace
from .online import OnlineState,STATE
from .vllm_adapter import BidawPolicy,BidawTieringManager
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus
from vllm.v1.kv_offload.base import ReqContext,make_offload_key
from vllm.v1.kv_offload.tiering.manager import PendingPromotion

class Integration(unittest.TestCase):
 def setUp(self):STATE.active.clear();STATE.requests.clear();STATE.answers.clear();STATE.predictor=None
 def key(self,n):return make_offload_key(n.to_bytes(8,'big'),0)
 def ctx(self,name,user=None):return ReqContext(req_id=name,kv_transfer_params={'bidaw_user':user or name})
 def policy(self):return BidawPolicy(cache_capacity=10)
 def put(self,p,n,user,persist=True):
  k=self.key(n);c=ChunkStatus(n);c.ref_cnt=0;p.insert(k,c,self.ctx(user))
  if persist:p.persisted.add(k)
  return k
 def test_actual_scheduler_patch_is_version_checked(self):
  from vllm.v1.core.sched.scheduler import Scheduler
  from .scheduling_patch import install_ready_scheduling
  original=Scheduler.schedule
  try:
   install_ready_scheduling(Scheduler)
   self.assertEqual(Scheduler.schedule.__code__.co_filename,'<bidaw-ready-scheduler>')
  finally:Scheduler.schedule=original
 def test_whole_group_and_actual_manager_accounting(self):
  m=CPUOffloadingManager(num_chunks=4,cache_policy='BidawPolicy',cache_policy_module_path='bidaw_repro.vllm_adapter')
  a=self.ctx('a');ks=[self.key(i) for i in range(3)]
  r=m.prepare_store(ks,a);self.assertIsNotNone(r);m.complete_store(ks,a);m._policy.persisted.update(ks)
  r=m.prepare_store([self.key(3),self.key(4)],self.ctx('b'))
  self.assertEqual(len(r.evicted_keys),3)
  self.assertGreaterEqual(m._get_num_free_chunks(),0)
  self.assertEqual(m._num_evictable_cache_chunks,0)
 def test_active_and_unpersisted_are_protected(self):
  p=self.policy();a=self.put(p,1,'a');b=self.put(p,2,'b',False);STATE.active['a']=1
  self.assertIsNone(p.evict(1,set()));self.assertIsNotNone(p.get(a));self.assertIsNotNone(p.get(b))
 def test_shared_prefix_is_protected_by_any_owner(self):
  p=self.policy();k=self.put(p,1,'a');p.touch([k],self.ctx('b'));STATE.active['b']=1
  self.assertIsNone(p.evict(1,set()))
 def test_failed_capacity_plan_is_atomic(self):
  p=self.policy();k=self.put(p,1,'a');self.assertIsNone(p.evict(2,set()));self.assertIsNotNone(p.get(k))
 def test_pinned_group_is_not_partially_evicted(self):
  p=self.policy();k=self.put(p,1,'a');z=self.put(p,2,'a');p.get(z).ref_cnt=1
  self.assertIsNone(p.evict(1,set()));self.assertIsNotNone(p.get(k))
 def test_hrrn_waits_for_actual_completion(self):
  m=object.__new__(BidawTieringManager);m._jobs={};m.bidaw_read_slots=1;m.bidaw_arrivals={'big':time.monotonic()-5,'small':time.monotonic()-5};m._job_id_counter=0
  dispatched=[];tier=SimpleNamespace(block_size_bytes=4096,submit_load=lambda j:dispatched.append(j))
  m.secondary_tiers=[tier];m._register_job=lambda job,i:m._jobs.update({job.job_id:SimpleNamespace(transfer_job=job)})
  m._pending_load_submissions={0:{'big':PendingPromotion(req_context=self.ctx('big'),keys=[self.key(i) for i in range(10)],chunk_ids=list(range(10))),'small':PendingPromotion(req_context=self.ctx('small'),keys=[self.key(11)],chunk_ids=[11])}}
  m._flush_pending_promotions();self.assertEqual(dispatched[0].req_context.req_id,'small');m._flush_pending_promotions();self.assertEqual(len(dispatched),1)
  m._jobs.clear();m._flush_pending_promotions();self.assertEqual(dispatched[1].req_context.req_id,'big')
 def test_shared_active_prefix_does_not_freeze_idle_private_suffix(self):
  p=self.policy();shared=self.put(p,1,'idle');private=self.put(p,2,'idle')
  p.touch([shared],self.ctx('active'));STATE.active['active']=1
  result=p.evict(1,set());self.assertEqual([k for k,c in result],[private]);self.assertIsNotNone(p.get(shared))
 def test_empty_candidate_index_fast_path_and_completion_invalidation(self):
  p=self.policy()
  for i in range(10000):
   user='u'+str(i//10);self.put(p,i,user);STATE.active[user]=1
  begin=time.perf_counter()
  for _ in range(1000):self.assertIsNone(p.evict(1,set()))
  elapsed=time.perf_counter()-begin
  self.assertLess(elapsed,.5,'Repeated failed admission must not rescan the complete cache')
  del STATE.active['u0'];STATE.active_epoch+=1
  self.assertEqual(len(p.evict(1,set())),10)
  print('1000 failed eviction attempts, 10000 chunks:',round(elapsed,6),'seconds')
 def test_persistence_ack_invalidates_no_candidate_result(self):
  p=self.policy();k=self.put(p,1,'idle',False)
  self.assertIsNone(p.evict(1,set()));p.persistence_ack([k]);self.assertIsNotNone(p.evict(1,set()))
 def test_only_real_completed_answer_updates_history(self):
  s=OnlineState(history_size=32,train_every=100);s.configure(4096,16)
  try:
   s.arrive('a','user',20,now=1);s.finish('a',7);s.arrive('b','user',30,now=2)
   self.assertEqual(s.history[-1].previous_answer_tokens,7)
   self.assertEqual(s.history[-1].size,480)
   self.assertEqual(s.active['user'],1)
  finally:s.close()

if __name__=='__main__':unittest.main(verbosity=2)

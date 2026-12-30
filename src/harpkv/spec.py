"""ServiceKV v2 policy port for vLLM 0.33.0 native tiering.

No vLLM installed files are modified. Native shared CPU pool, GPU/SSD
leases, O_DIRECT FS tier, request LRU, and D2H job completions are reused.
"""
import json,time,os
from collections import Counter, OrderedDict
from dataclasses import dataclass
from .quota_controller import ReadReserve
from .flags import ARM,FLAGS,ALL_GENERATED_R95
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec
from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager

PRIORITY_RETENTION = (FLAGS['hbm'] and FLAGS['suffix'] and FLAGS['dynamic']
                      and os.getenv('SERVICEKV_PRIORITY_RETENTION', '0') == '1')

@dataclass
class AdmissionContext:
    keep_tokens:int

class ServiceKVTieringManager(TieringOffloadingManager):
    def initialize_servicekv(self, config):
        self.sk_counts=Counter();self.sk_generated={};self.sk_retained=set()
        self.sk_optional = OrderedDict()  # subset of sk_retained, oldest first
        self.sk_read=set();self.sk_consumed=set();self.sk_persisted=set();self.sk_restored=set()
        self.sk_reject_pending=set();self.sk_phase=('bootstrap' if FLAGS['dynamic'] else ('suffix_eager' if FLAGS['suffix'] else 'native'));self.sk_reserve=ReadReserve()
        self.sk_block_bytes=int(config.get('servicekv_block_bytes') or getattr(self.primary_tier,'_block_size',0))
        self.sk_fixed_gib=os.environ.get('SERVICEKV_FIXED_RESERVE_GIB')
        self.sk_fixed_blocks=None if self.sk_fixed_gib is None else int(float(self.sk_fixed_gib)*2**30//max(1,self.sk_block_bytes))
        if self.sk_fixed_blocks is not None:
            assert self.sk_block_bytes > 0, 'servicekv_block_bytes required for fixed reserve'
            assert FLAGS['dynamic'] and not FLAGS['write_cap']  # Study: same read-shard IO for fixed/dynamic controls
            self.sk_phase='fixed'
        self.sk_live_requests=set()
        self.sk_log=config.get('servicekv_log');self.sk_last_log=0
        self.sk_capacity=self.primary_tier._num_chunks
        if FLAGS['dynamic'] and os.getenv('SERVICEKV_DRAM_OVERFLOW') == '1':
            from .lite import install_overflow, OrderedKeys
            self.sk_retained = OrderedKeys()
            install_overflow(self)
            self.sk_counts['overflow_enabled'] = 1
        original=self.primary_tier.prepare_write
        def prepare_write(keys,ctx):
            result=original(keys,ctx)
            if result is not None:self.sk_evicted(result.evicted_keys,'restore')
            return result
        self.primary_tier.prepare_write=prepare_write
        for tier in self.secondary_tiers:
            original_finished=tier.get_finished_jobs
            def finished(original_finished=original_finished):
                for result in original_finished():
                    job=self._jobs[result.job_id].transfer_job
                    if not result.success:
                        self.sk_counts['io_failures']+=1
                        raise RuntimeError(f'ServiceKV persistence/restore failed: {result.job_id}')
                    if not job.is_promotion:
                        self.sk_persisted.update(job.keys)
                    yield result  # native releases SSD lease or completes promotion
                    if job.is_promotion:
                        self.sk_read.update(job.keys)
                        self.sk_restored.update(job.keys)
                        self.sk_counts['ssd_read_blocks']+=len(job.keys)
                    else:
                        self.sk_counts['ssd_write_blocks']+=len(job.keys)
                        self.sk_after_persist(job.keys)
                    self.sk_snapshot(force=not self.sk_generated and not self.sk_live_requests)
            tier.get_finished_jobs=finished
        self.sk_snapshot(force=True)
        from .identity_observer import install as install_observer
        install_observer(self)

    def sk_evicted(self, keys,cause):
        for key in keys:
            if key in self.sk_read and key in self.sk_consumed:
                self.sk_counts[f'consumed_restore_evicted_by_{cause}']+=1
                if FLAGS['dynamic'] and cause=='generation' and key in self.sk_restored and self.sk_phase=='bootstrap':
                    self.sk_phase='p95'
                    self.sk_counts['phase_switches']+=1
            self.sk_optional.pop(key, None)
            self.sk_read.discard(key);self.sk_retained.discard(key)
            self.sk_generated.pop(key,None);self.sk_reject_pending.discard(key)
        self.sk_counts[f'evicted_by_{cause}']+=len(keys)

    def sk_budget(self):
        # Staging = generated data whose SSD lease has not completed.
        staging=len(self.sk_generated)
        reserve=self.sk_fixed_blocks if self.sk_fixed_blocks is not None else (0 if self.sk_phase=='bootstrap' else self.sk_reserve.reserve)
        return max(0,self.sk_capacity-staging-reserve)

    def _should_store_to_tier(self,tier,num_blocks):
        return super()._should_store_to_tier(tier,num_blocks)  # native defaults, same for every arm

    def on_new_request(self,req_context):
        result=super().on_new_request(req_context)
        self.sk_live_requests.add(req_context.req_id)
        return result

    def prepare_store(self,keys,req_context):
        result=super().prepare_store(keys,req_context)
        if result is None and os.environ.get('SERVICEKV_BACKPRESSURE_WAIT','1')!='0':
            t0=time.monotonic()
            waited=False
            if os.environ.get('SERVICEKV_ADAPTIVE_WRITE','0')=='1':
                from .adaptive_write import notify_staging
                notify_staging(len(self.sk_generated)/max(1,self.sk_capacity), backpressure_hit=True)
            while result is None and getattr(self,'_jobs',None) and (time.monotonic()-t0)<60.0:
                waited=True
                time.sleep(0.002)
                result=super().prepare_store(keys,req_context)
            if waited:
                self.sk_counts['backpressure_waits']+=1
                self.sk_counts['backpressure_ms']+=int((time.monotonic()-t0)*1000)
        if result is None:
            self.sk_counts['allocation_failures']+=1
            # Native scheduler retries active requests on later steps. Do not
            # turn temporary pressure into a crash; the finish-time hook below
            # rejects runs that actually leave a persistence hole.
            return None
        if result is not None:
            self.sk_evicted(result.evicted_keys,'generation')
            admission=req_context.get_state(AdmissionContext)
            if admission is None:
                raise RuntimeError('Missing HBM admission context; refuse silent all-generation admission')
            for key in result.keys_to_store:
                end=req_context.get_offload_key_position(key)
                if end is None:raise RuntimeError('Missing KV end-token position')
                self.sk_generated[key]=ALL_GENERATED_R95 or os.getenv('SERVICEKV_DRAM_ADMIT_ALL')=='1' or end>admission.keep_tokens
                self.sk_counts['generated_suffix_blocks' if end>admission.keep_tokens else 'generated_prefix_blocks']+=1
            self.sk_counts['generated_staging_blocks']+=len(result.keys_to_store)
            if os.environ.get('SERVICEKV_ADAPTIVE_WRITE','0')=='1':
                from .adaptive_write import notify_staging
                notify_staging(len(self.sk_generated)/max(1,self.sk_capacity), backpressure_hit=False)
        return result

    def sk_drop_idle(self,key):
        p=self.primary_tier;chunk=p._policy.get(key)
        if chunk is None:
            self.sk_reject_pending.discard(key);return
        if chunk.ref_cnt!=0:
            self.sk_reject_pending.add(key);return
        p._policy.remove(key);p._num_evictable_cache_chunks-=1;p._free_chunk(chunk)
        assert p._num_evictable_cache_chunks>=0
        self.sk_reject_pending.discard(key)
        if key in self.sk_optional:
            self.sk_optional.pop(key)
            self.sk_retained.discard(key)
            self.sk_counts['optional_replaced_blocks'] += 1
        else:
            self.sk_counts['generated_bypassed_blocks']+=1
        return True

    def sk_replace_optional(self):
        # Scheduler thread: never reclaim a pinned block or a pending SSD write.
        policy = self.primary_tier._policy
        victim = None
        for key in self.sk_optional:
            chunk = policy.get(key)
            if (chunk is not None and chunk.ref_cnt == 0
                    and key not in self.sk_generated and key not in self.sk_consumed
                    and key in self.sk_retained):
                victim = key
                break
        return victim is not None and self.sk_drop_idle(victim)

    def sk_keep_candidate(self, key, preferred, budget):
        if key in self.sk_retained:
            return
        used = len(self.sk_retained)
        if used >= budget:
            # A shrinking budget blocks new retention; no forced contraction.
            if not (preferred and used == budget and budget > 0
                    and self.sk_replace_optional()):
                self.sk_drop_idle(key)
                return
        self.sk_retained.add(key)
        if not preferred:
            self.sk_optional[key] = None
        cls = 'preferred' if preferred else 'optional'
        self.sk_counts[cls + '_retained_blocks'] += 1
        self.sk_counts['generated_admitted_blocks'] += 1

    def sk_after_persist(self,keys):
        eligibility=[(key,self.sk_generated.pop(key,None)) for key in keys]
        if PRIORITY_RETENTION:
            # Process suffixes first within a completion, even if keys are prefix-first.
            budget = self.sk_budget()
            eligibility.sort(key=lambda pair: not pair[1])
        for key,eligible in eligibility:
            if eligible is None:continue
            if key in self.sk_consumed:
                self.sk_read.add(key);continue
            if PRIORITY_RETENTION:
                self.sk_keep_candidate(key, eligible, budget)
                continue
            admit=(not FLAGS['suffix']) or (eligible and ((not FLAGS['dynamic']) or len(self.sk_retained)<self.sk_budget()))
            if admit:
                self.sk_retained.add(key);self.sk_counts['generated_admitted_blocks']+=1
            else:self.sk_drop_idle(key)
        if os.environ.get('SERVICEKV_ADAPTIVE_WRITE','0')=='1':
            from .adaptive_write import notify_staging
            notify_staging(len(self.sk_generated)/max(1,self.sk_capacity), backpressure_hit=False)

    def complete_load(self,keys,req_context):
        super().complete_load(keys,req_context)
        for key in keys:
            if key in self.sk_retained:
                if PRIORITY_RETENTION:
                    cls = 'optional' if key in self.sk_optional else 'preferred'
                    self.sk_counts[cls + '_first_reused_blocks'] += 1
                    self.sk_optional.pop(key, None)
                self.sk_retained.remove(key);self.sk_counts['retained_first_consumed_blocks']+=1
            self.sk_consumed.add(key);self.sk_read.add(key);self.sk_reserve.observe(key)
            # A consumed copy becomes normal read-back LRU and releases generation quota.
            self.sk_reject_pending.discard(key)
        self.sk_counts['h2d_consumed_blocks']+=len(keys)

    def on_request_finished(self,req_context,**kwargs):
        super().on_request_finished(req_context,**kwargs)
        self.sk_live_requests.discard(req_context.req_id)
        self.sk_reserve.finish();self.sk_counts['finished_requests']+=1
        self.sk_snapshot(force=True)

    def sk_snapshot(self,force=False):
        now=time.monotonic()
        if not force and now-self.sk_last_log<1:return
        self.sk_last_log=now;p=self.primary_tier
        row={'study_hbm_retention_tokens':int(os.environ.get('SERVICEKV_HBM_RETENTION_TOKENS','512')),'study_quantile':float(os.environ.get('SERVICEKV_RESERVE_QUANTILE','.75')),'study_read_threads':int(os.environ.get('SERVICEKV_NATIVE_READ_THREADS','4')),'study_write_threads':int(os.environ.get('SERVICEKV_NATIVE_WRITE_THREADS','0')),'time':time.time(),'phase':self.sk_phase,'capacity_blocks':self.sk_capacity,
             'staging_blocks':len(self.sk_generated),'retained_blocks':len(self.sk_retained),
             'read_reserve_blocks':self.sk_reserve.reserve,'budget_blocks':self.sk_budget(),
             'evictable_blocks':p._num_evictable_cache_chunks,'write_pending_blocks':p._num_write_pending_chunks,
             'counts':dict(self.sk_counts)}
        from .hooks import hbm_stats
        row.update(generation_candidate_policy=('all_generated' if ALL_GENERATED_R95 else 'hbm_rejected_suffix'),fixed_reserve_blocks=self.sk_fixed_blocks,applied_reserve_blocks=(self.sk_fixed_blocks if self.sk_fixed_blocks is not None else (0 if self.sk_phase=='bootstrap' else self.sk_reserve.reserve)),ablation_group=ARM,flags=FLAGS,hbm=dict(hbm_stats),pending_reject_blocks=len(self.sk_reject_pending),budget_applied=FLAGS['dynamic'])
        if PRIORITY_RETENTION:
            row.update(generation_candidate_policy='demoted_first',
                       optional_blocks=len(self.sk_optional),
                       preferred_blocks=len(self.sk_retained)-len(self.sk_optional))
        if FLAGS['read_shards']:
            from .read_shards import counts as read_counts
            row['read_shards']=dict(read_counts)
        if FLAGS['write_cap']:
            from .write_cap import counts as write_counts
            row['io_pool']=dict(write_counts)
        if os.environ.get('SERVICEKV_ADAPTIVE_WRITE','0')=='1':
            from .adaptive_write import counts as aw_counts
            row['adaptive_write']=dict(aw_counts)
        if self.sk_log:
            with open(self.sk_log,'a') as f:f.write(json.dumps(row)+'\n')

class ServiceKVSpec(TieringOffloadingSpec):
    def __init__(self,*args,**kwargs):
        if os.environ.get('SERVICEKV_ADAPTIVE_WRITE','0')=='1':
            from .adaptive_write import install as install_aw
            install_aw()
        from .hooks import install
        install()
        super().__init__(*args,**kwargs)

    def get_manager(self):
        m=super().get_manager()
        if not isinstance(m,ServiceKVTieringManager):
            # Pause native poller while installing scheduler-only policy callbacks.
            with m.lock:
                m.__class__=ServiceKVTieringManager
                m.initialize_servicekv(self.extra_config)
        return m

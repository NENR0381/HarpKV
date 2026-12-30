"""Observation only: no allocation, touch, synchronization or policy changes."""
import time, os, collections, atexit, json
ctx = None
last = 0
counts = collections.defaultdict(collections.Counter)
cost_ns = 0
log = None

def emit(kind, **kw):
    global log
    if log is None:
        log=open(os.environ['CONTROL_LOG'],'a',buffering=1)
    log.write(json.dumps(dict(kind='diagnostic_'+kind,ns=time.monotonic_ns(),**kw),separators=(',',':'))+'\n')

def snapshot(s):
    pool = s.kv_cache_manager.block_pool
    groups = collections.defaultdict(set)
    rows = []
    for rid, req in s.requests.items():
        blocks = set()
        for mgr in s.kv_cache_manager.coordinator.single_type_managers:
            blocks.update(b.block_id for b in mgr.req_to_blocks.get(rid, []) if not b.is_null)
        status = req.status.name
        groups[status].update(blocks)
        rows.append(dict(rid=rid,status=status,blocks=len(blocks),computed=req.num_computed_tokens,
                         prompt=len(req.prompt_token_ids or []),output=len(req.output_token_ids),
                         preemptions=getattr(req,'num_preemptions',0)))
    union=set().union(*groups.values()) if groups else set()
    return dict(free=pool.get_num_free_blocks(),owned_unique=len(union),
                status_unique={k:len(v) for k,v in groups.items()},running=len(s.running),
                waiting=len(s.waiting),requests=rows)

def install(module, kind):
    global cost_ns
    if kind == 'diagnostic_kv':
        cls=module.KVCacheManager; orig=cls.allocate_slots
        def allocate(self, request, num_new_tokens, *args, **kwargs):
            global cost_ns
            start=time.perf_counter_ns()
            before=self.block_pool.get_num_free_blocks()
            cost_ns+=time.perf_counter_ns()-start
            result=orig(self,request,num_new_tokens,*args,**kwargs)
            t=time.perf_counter_ns()
            c=counts[request.request_id]
            c['calls']+=1
            if result is None:
                c['failures']+=1
                c['restore_failures' if kwargs.get('delay_cache_blocks',False) else 'compute_failures']+=1
                c['last_free']=before;c['last_tokens']=num_new_tokens
                c['last_ns']=time.monotonic_ns()
                c['last_status']=request.status.name
            cost_ns+=time.perf_counter_ns()-t
            return result
        cls.allocate_slots=allocate
        free_orig=cls.free
        def free(self,request):
            global cost_ns
            start=time.perf_counter_ns()
            if ctx is not None:
                emit('schedule_free',rid=request.request_id,status=request.status.name,
                     computed=request.num_computed_tokens,output=len(request.output_token_ids),
                     snapshot=snapshot(ctx))
            cost_ns+=time.perf_counter_ns()-start
            return free_orig(self,request)
        cls.free=free
    else:
        cls=module.Scheduler;orig=cls.schedule
        add_orig=cls.add_request
        def add(self,request,*args,**kwargs):
            result=add_orig(self,request,*args,**kwargs)
            emit('enqueue',rid=request.request_id,prompt=len(request.prompt_token_ids or []))
            return result
        cls.add_request=add
        def schedule(self,*args,**kwargs):
            global ctx,last,cost_ns
            ctx=self
            native_start=time.perf_counter_ns()
            out=orig(self,*args,**kwargs)
            native_ns=time.perf_counter_ns()-native_start
            t=time.perf_counter_ns();now=time.monotonic_ns()
            if now-last>=500_000_000:
                emit('snapshot',**snapshot(self),scheduled=dict(out.num_scheduled_tokens),
                     counters={k:dict(v) for k,v in counts.items() if v['failures']},observer_cpu_ns=cost_ns,
                     latest_schedule_including_allocation_observer_ns=native_ns)
                last=now
            cost_ns+=time.perf_counter_ns()-t
            ctx=None
            return out
        cls.schedule=schedule
    emit('installed',component=kind)

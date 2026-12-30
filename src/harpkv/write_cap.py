"""Bound FS writes in service; existing FIFO queues and read priority remain."""
import time,os
MAX_WRITES=int(os.environ.get("SERVICEKV_MAX_FS_WRITES","4"))
assert MAX_WRITES in [2,4]
from collections import Counter
from vllm.logger import init_logger
logger=init_logger(__name__);counts=Counter();installed=False
def install():
    global installed
    if installed:return
    installed=True
    from vllm.v1.kv_offload.tiering.fs.thread_pool import DualQueueThreadPool
    original_init=DualQueueThreadPool.__init__
    def init(self,*a,**kw):
        self._sk_active_stores=0
        return original_init(self,*a,**kw)
    DualQueueThreadPool.__init__=init
    def worker(self,load_priority):
        while True:
            with self._condition:
                self._condition.wait_for(lambda:self._stop or self._load_q or (self._store_q and self._sk_active_stores<MAX_WRITES))
                if self._stop:return
                can_store=bool(self._store_q) and self._sk_active_stores<MAX_WRITES
                is_store=can_store and (not load_priority or not self._load_q)
                task,state=(self._store_q if is_store else self._load_q).popleft()
                if is_store:
                    self._sk_active_stores+=1
                    counts['max_active_stores']=max(counts['max_active_stores'],self._sk_active_stores)
                    counts['active_stores']=self._sk_active_stores
                counts['max_store_queue_tasks']=max(counts['max_store_queue_tasks'],len(self._store_q))
            started=time.monotonic()
            try:
                task();success=True
            except Exception as exc:
                success=False;logger.error('Job %s block I/O failed: %s',state.job_id,exc)
            elapsed=time.monotonic()-started
            done,success,total=state.task_done(success,elapsed)
            with self._condition:
                if is_store:
                    self._sk_active_stores-=1;counts['active_stores']=self._sk_active_stores
                    counts['completed_store_tasks']+=1;counts['store_task_wall_us']+=round(elapsed*1e6)
                else:counts['completed_load_tasks']+=1
                if done:
                    self._finished_q.append((state.job_id,success,total));self._inflight_jobs-=1
                if done or is_store:self._condition.notify_all()
    DualQueueThreadPool._worker=worker

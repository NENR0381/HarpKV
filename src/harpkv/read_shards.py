"""Bounded fanout within one logical FS promotion. No partial publication."""
from collections import Counter
import math,os
FANOUT=int(os.environ.get("SERVICEKV_READ_FANOUT","4"))
assert FANOUT in [1,2,4,8]
SPLIT_THRESHOLD=int(os.environ.get("SERVICEKV_SPLIT_THRESHOLD","128"))
assert SPLIT_THRESHOLD in [64,128]
from vllm.v1.kv_offload.tiering.fs.io import batch_load_block
counts=Counter();installed=False
def submit_sharded(self,job):
    keys=list(job.keys);jid=job.job_id
    self._load_job_keys[jid]=keys;self._job_block_counts[jid]=len(keys)
    paths=[self.file_mapper.get_file_name(k) for k in keys]
    offsets=[int(c)*self._block_size for c in job.chunk_ids]
    width=math.ceil(len(keys)/FANOUT);tasks=[]
    for start in range(0,len(keys),width):
        end=min(start+width,len(keys))
        def task(start=start,end=end):
            try:batch_load_block(paths[start:end],self._primary_kv_view,offsets[start:end],self._block_size,self._use_o_direct)
            except OSError:
                # Parallel groups may fail out of prefix order. Conservatively
                # reject the entire logical promotion, never publish holes.
                # Native JobState waits for ALL groups before releasing slots.
                self._load_progress[jid]=0
                raise
        tasks.append(task)
    counts['split_jobs']+=1;counts['split_blocks']+=len(keys);counts['subtasks']+=len(tasks)
    self._pool.enqueue_load(jid,len(tasks),tasks)
def install():
    global installed
    if installed:return
    installed=True
    from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager
    original=FileSystemTierManager.submit_load
    def submit(self,job):
        counts['all_load_jobs']+=1
        if len(job.keys)<SPLIT_THRESHOLD:return original(self,job)
        return submit_sharded(self,job)
    FileSystemTierManager.submit_load=submit

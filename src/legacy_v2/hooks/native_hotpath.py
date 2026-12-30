"""Engineering-only fast path; native LRU/touch order and retention choices unchanged."""
import time
import sys

class HashSpan:
 __slots__=('raw','start','cutoff')
 def __init__(self,raw,start,cutoff):self.raw=raw;self.start=start;self.cutoff=cutoff
 def __iter__(self):return iter(self.raw)

def install(module=None):
 import controlled_ssd as cs
 cls=cs.DiskManager;prepare=cls.prepare_store
 def sample(self,force=False):
  now=time.monotonic_ns()
  if not force and now-self.last_sample<100_000_000:return
  self.last_sample=now
  assert len(self.blocks)+self.backend.get_num_free_blocks()==self.backend.num_blocks
  if self.verify or force:
   assert self.write_inflight_blocks == sum(len(keys) for _,write,keys in self.pending if write)
   assert self.retained.isdisjoint(self.read_origin)
   assert self.retained.issubset(self.blocks) and self.read_origin.issubset(self.blocks)
  assert len(self.blocks)==len(self.retained)+len(self.read_origin)+len(self.staging)+len(self.reading)
  cs.emit('state',capacity=self.backend.num_blocks,occupied=len(self.blocks),generation=len(self.retained),read=len(self.read_origin),staging=len(self.staging),inflight_read=len(self.reading),free=self.backend.get_num_free_blocks(),stage_peak=self.stage_peak,W=len(self.window_count),window_events=len(self.window),budget=self.budget(),pending=len(self.pending),reserve_p95=self.read_reserve.reserve,phase2=self.bootstrap_closed,completed_requests=self.read_reserve.completed)
 def store(self,hashes):
  if isinstance(hashes,HashSpan):
   start,cut=hashes.start,hashes.cutoff;keys=list(hashes)
   if self.policy=='suffix_p95':
    for pos,key in enumerate(keys,start):
     if key not in self.disk and key not in self.blocks:self.suffix_candidates[key]=pos>=cut
   hashes=keys
  return prepare(self,hashes)
 cls.sample=sample;cls.prepare_store=store
 cs.emit('native_hotpath_config',LRU='native unchanged',collection_audit='verification gates or forced drain',hashes='native lazy iterator; classify only newly generated stores',payload_copies_added=0)

def observe():
 import controlled_ssd as cs
 cls=cs.DiskManager;drain=cls.drain
 def finish(self):
  result=drain(self)
  cs.emit('hotpath_metadata',suffix_candidate_entries=len(self.suffix_candidates),suffix_candidate_dict_bytes=sys.getsizeof(self.suffix_candidates))
  return result
 cls.drain=finish

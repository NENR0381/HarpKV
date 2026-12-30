import mmap,os,time,json,random,tempfile,threading,glob,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from vllm.v1.kv_offload.tiering.fs import io
B=16*160*1024
clock=time.perf_counter
src=Path(glob.glob('../servicekv-14b-18-54/ta20_off/runs/*/requests.jsonl')[0])
lens=[r['input_tokens'] for r in map(json.loads,src.open()) if r['phase']=='measurement']
assert len(lens)==1400
rng=random.Random(20261218)
sizes=[0,16,32,64,128,256,512]
def log(v):
 print(time.strftime('%F %T'),v,flush=True)
def buf(n):return memoryview(mmap.mmap(-1,B*n))
def batch(paths,v,write=False):
 (io.batch_store_block if write else io.batch_load_block)(paths,v,[i*B for i in range(len(paths))],B,True)
def read(paths,v,gate=None):
 if gate:gate.wait()
 t=clock();batch(paths,v);return t,clock()
def writer(j,gate,stop):
 v=buf(4);v[:]=os.urandom(len(v));paths=[str(root/f'w{j}_{i}') for i in range(4)]
 gate.wait(timeout=30);n=0
 while not stop.is_set():
  batch(paths,v,True);n+=4
  for f in paths:os.unlink(f)
 return n
def run(rep,mode,n):
 samples=[];writes=0
 with ThreadPoolExecutor(max_workers=20) as pool:
  stop=threading.Event();gate=threading.Barrier(n+1 if mode=='write' else 1)
  writers=[pool.submit(writer,j,gate,stop) for j in range(n if mode=='write' else 0)]
  gate.wait(timeout=30);start=clock()
  try:
   while clock()-start<32 or len(samples)<32:
    fg=rng.sample(paths,52 if mode=='write' else 12)
    bg=[]
    if mode!='write' and n:
     count=int(mode[-1]);bar=threading.Barrier(count+1)
     for j in range(count):bg.append(readers.submit(read,rng.sample(paths,n),large[j],bar))
     bar.wait(timeout=20);time.sleep(.002)
    t=clock();q,f=read(fg,small) if mode=='write' else readers.submit(read,fg,small).result()
    spans=[z.result() for z in bg]
    if t-start>=2:samples.append([(q-t)*1000,(f-q)*1000,(f-t)*1000,sum(l<=t<h for l,h in spans)])
  finally:stop.set()
  writes=sum(j.result() for j in writers)
  dur=clock()-start
 v=np.array(samples)
 info=dict(round=rep,mode=mode,level=n,count=len(v),elapsed=dur,written_blocks=writes,mean_ms=v[:,2].mean(),p50_ms=np.median(v[:,2]),p95_ms=np.percentile(v[:,2],95),p99_ms=np.percentile(v[:,2],99),mean_queue_ms=v[:,0].mean())
 with open('samples.jsonl','a') as f:print(json.dumps(dict(**info,samples=samples)),file=f,flush=True)
 log(info)
with tempfile.TemporaryDirectory(dir='.') as tmp, ThreadPoolExecutor(max_workers=4) as readers:
 root=Path(tmp);assert io.probe_o_direct(str(root))
 meta=dict(block_bytes=B,trace=str(src),input_percentiles=np.percentile(lens,[25,50,75,90,95,99]).tolist(),direct=True,backend=io.__file__,cpp=io._HAS_FSIO_C,columns=['queue_ms','service_ms','total_ms','active_competitors'],write='52 block foreground, 4 blocks per writer batch, level=writer count',restore='12 block foreground, level=blocks per competing restore, 4 FIFO read workers, 1 or 4 competitors, foreground 2ms after barrier',seed=20261218)
 Path('metadata.json').write_text(json.dumps(meta,indent=2));log(meta)
 paths=[str(root/f'r{i}') for i in range(4096)]
 v=buf(16)
 for i in range(0,len(paths),16):
  v[:]=os.urandom(len(v));batch(paths[i:i+16],v,True)
 large=[buf(512) for j in range(4)];small=buf(52)
 for u in large+[small]:u[::4096]=bytes(len(u)//4096)
 log('read pool ready')
 for rep in range(1,4):
  jobs=[('write',n) for n in (0,1,2,4,8,16)]+[(mode,n) for mode in ('restore1','restore4') for n in sizes]
  rng.shuffle(jobs)
  for mode,n in jobs:
   if Path('samples.jsonl').exists() and any((r['round'],r['mode'],r['level'])==(rep,mode,n) for r in map(json.loads,open('samples.jsonl'))):continue
   log(('start',rep,mode,n));run(rep,mode,n)
Path('complete.json').write_text(json.dumps(dict(groups=60,time=time.strftime('%F %T'))))

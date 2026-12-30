import json,sys,time,shutil,urllib.request,os
from pathlib import Path
run,cache=map(Path,sys.argv[1:3])
url=sys.argv[3]
parent=os.getppid()
try:
 import pynvml as nv
 nv.nvmlInit()
 h=nv.nvmlDeviceGetHandleByIndex(0)
except Exception:h=None
def timed(k,func):
 t=time.monotonic()
 try:return func()
 finally:cost[k]=round(1000*(time.monotonic()-t),3)
def gpu():
 if h is None:return None
 return dict(utilization_pct=nv.nvmlDeviceGetUtilizationRates(h).gpu,memory_used_bytes=nv.nvmlDeviceGetMemoryInfo(h).used,power_mW=nv.nvmlDeviceGetPowerUsage(h))
while os.getppid()==parent:
 cost={}
 free=timed('disk',lambda:shutil.disk_usage(cache).free)
 assert free>int(sys.argv[4])*1024**3,'disk reserve'
 with timed('http',lambda:urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url+'/metrics',timeout=120)) as res:
  metrics=timed('read',lambda:res.read().decode())
 data=dict(epoch=time.time(),metrics=metrics,free=free,gpu=timed('gpu',gpu))
 for k in ['io.stat','memory.current','memory.events']:
  data[k.replace('.','_')]=timed(k,lambda:Path('/sys/fs/cgroup',k).read_text())
 with (run/'metrics.jsonl').open('a') as f:timed('log',lambda:f.write(json.dumps(data)+'\n'))
 with (run/'observer_times.jsonl').open('a') as f:f.write(json.dumps(dict(epoch=time.time(),pid=os.getpid(),ms=cost))+'\n')
 if sys.argv[5:]==['lmcache']:
  with urllib.request.build_opener(urllib.request.ProxyHandler({})).open('http://127.0.0.1:18080/metrics',timeout=120) as res:
   with (run/'lmcache_metrics.jsonl').open('a') as f:f.write(json.dumps(dict(epoch=time.time(),http_status=res.status,metrics=res.read().decode()))+'\n')
 time.sleep(10)

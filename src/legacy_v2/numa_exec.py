"""Exec with inherited CPU node0 affinity and strict node0 memory policy."""
import os,sys,ctypes,json
cpus=[]
for span in open('/sys/devices/system/node/node0/cpulist').read().strip().split(','):
 a,*b=map(int,span.split('-'));cpus.extend(range(a,(b[0] if b else a)+1))
os.sched_setaffinity(0,set(cpus)&os.sched_getaffinity(0))
lib=ctypes.CDLL(None,use_errno=True);mask=ctypes.c_ulong(1)
if lib.syscall(238,2,ctypes.byref(mask),64)!=0:raise OSError(ctypes.get_errno(),'set_mempolicy MPOL_BIND node0 failed')
print(json.dumps(dict(numa_cpu_affinity=sorted(os.sched_getaffinity(0)),memory_policy='MPOL_BIND node0',pid=os.getpid())),flush=True)
os.execvpe(sys.argv[1],sys.argv[1:],os.environ)

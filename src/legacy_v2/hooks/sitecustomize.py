import importlib.abc,importlib.machinery,os,sys
TARGETS={'vllm.v1.worker.gpu_worker':'worker','lmcache.v1.storage_backend.local_disk_backend':'disk','lmcache.v1.cache_engine':'engine','vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector':'official'}
TARGETS.update({'vllm.v1.core.sched.scheduler':'diagnostic_scheduler','vllm.v1.core.kv_cache_manager':'diagnostic_kv'})
class Loader(importlib.machinery.SourceFileLoader):
 def exec_module(self,module):
  super().exec_module(module);kind=TARGETS[module.__name__]
  if kind.startswith('diagnostic_'):
   import pressure_observe
   pressure_observe.install(module,kind)
   import compare_observe
   compare_observe.install(module,kind)
   if os.environ.get("SERVICEKV_DECODE_RESERVE")=="1":
    import decode_reserve
    decode_reserve.install(module,kind)
  elif kind=='official':
   if os.environ.get('JOINT_STRATEGY')=='ours':
    import controlled_ssd,hbm_experiment
    controlled_ssd.install(module);hbm_experiment.install(module)
    if os.environ.get("SERVICEKV_STREAM_STAGING")=="1":
     import stream_staging
     stream_staging.install(module)
    import native_hotpath
    if os.environ.get('SERVICEKV_NATIVE_HOTPATH')=='1':native_hotpath.install(module)
    native_hotpath.observe()
   elif os.environ.get('JOINT_STRATEGY')=='vllm':
    import baseline_observe
    baseline_observe.install_official(module)
  else:
   import baseline_observe
   {'worker':baseline_observe.install_worker,'disk':baseline_observe.install_disk,'engine':baseline_observe.install_engine}[kind](module)
class Finder(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname not in TARGETS:return None
  spec=importlib.machinery.PathFinder.find_spec(fullname,path);spec.loader=Loader(fullname,spec.origin);return spec
sys.meta_path.insert(0,Finder())

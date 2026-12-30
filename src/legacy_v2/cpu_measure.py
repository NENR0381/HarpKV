import pathlib,os,time
def cpu(pgid):
 processes={}
 for p in pathlib.Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:
   text=(p/'stat').read_text();tail=text.rsplit(') ',1)[1].split()
   if int(tail[2])!=pgid:continue
   processes[p.name]=dict(name=text.split('(',1)[1].rsplit(')',1)[0],seconds=(int(tail[11])+int(tail[12]))/os.sysconf('SC_CLK_TCK'))
  except (FileNotFoundError,ProcessLookupError,PermissionError):pass
 return dict(ns=time.monotonic_ns(),seconds=sum(x['seconds'] for x in processes.values()),processes=processes)

import os
"""Frozen causal read-consumption stack-P95 controller, no future accesses."""
from array import array
from collections import deque
import math,sys

class ReadReserve:
 def __init__(self,window=128,limit=1000000):
  self.window=window;self.bit=array('i',[0])*(limit+1);self.limit=limit;self.clock=0;self.last={};self.unique=0;self.completed=0;self.samples=deque();self.reserve=0
 def add(self,i,v):
  while i<=self.limit:self.bit[i]+=v;i+=i&-i
 def prefix(self,i):
  n=0
  while i:n+=self.bit[i];i-=i&-i
  return n
 def observe(self,key):
  old=self.last.get(key)
  if old is not None:
   self.samples.append((self.completed,self.unique-self.prefix(old)));self.add(old,-1)
  else:self.unique+=1
  self.clock+=1;assert self.clock<=self.limit,'Controller observation bound exceeded'
  self.last[key]=self.clock;self.add(self.clock,1)
 def finish(self):
  self.completed+=1
  while self.samples and self.samples[0][0]<self.completed-self.window:self.samples.popleft()
  if self.completed%16==0:
   values=sorted(v for _,v in self.samples);self.reserve=values[max(0,math.ceil(float(os.environ.get('SERVICEKV_RESERVE_QUANTILE','0.95'))*len(values))-1)] if values else 0
   return True
  return False
 def metadata_bytes(self):return sys.getsizeof(self.bit)+sys.getsizeof(self.last)+sum(sys.getsizeof(k)+sys.getsizeof(v) for k,v in self.last.items())+sys.getsizeof(self.samples)+sum(sys.getsizeof(v) for v in self.samples)

"""Optional native CPU recurrence. Mathematical parity, not bitwise parity."""
import ctypes as C, pathlib, subprocess, glob, os, torch, types
from torch import nn
from foundation import load
ROOT=pathlib.Path(__file__).resolve().parent

def compile_native():
 import scipy
 lib=next(iter(glob.glob(str(pathlib.Path(scipy.__file__).parent.parent/'scipy.libs/libscipy_openblas-*.so'))),None)
 if not lib:raise RuntimeError('SciPy OpenBLAS shared library required')
 subprocess.run(['g++','-O3','-march=native','-ffast-math','-shared','-fPIC',str(ROOT/'kernels.cpp'),lib,'-Wl,-rpath,'+str(pathlib.Path(lib).parent),'-o',str(ROOT/'kernels.so')],check=True)
if not (ROOT/'kernels.so').exists():compile_native()
L=C.CDLL(str(ROOT/'kernels.so'))
for name,nptr,nint in [('gru_f',8,3),('gru_b',10,3),('scan_f',3,2),('scan_b',7,2)]:
 fn=getattr(L,name);fn.argtypes=[C.c_void_p]*nptr+[C.c_int]*nint;fn.restype=None

def ptr(x):return x.data_ptr()
class GRU(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,s,W,U,bi,bh):
  x=x.T.contiguous();T,B=x.shape;H=s.shape[-1];I=x[...,None]*U[:,0]+bi;h=x.new_empty(T+1,B,H);h[0].copy_(s);r,z,n,q=[x.new_empty(T,B,H) for _ in range(4)]
  L.gru_f(*map(ptr,(I,W,bh,h,r,z,n,q)),T,B,H);ctx.save_for_backward(x,W,U,h,r,z,n,q);return h[1:].transpose(0,1),h[-1:]
 @staticmethod
 def backward(ctx,dy,ds):
  x,W,U,h,r,z,n,q=ctx.saved_tensors;T,B=x.shape;H=W.shape[1];dy=dy.transpose(0,1).contiguous();dh=ds[0].contiguous().clone();gi=x.new_empty(T,B,3*H);gh=torch.empty_like(gi)
  L.gru_b(*map(ptr,(W,h,r,z,n,q,dy,dh,gi,gh)),T,B,H);i=gi.view(-1,3*H);g=gh.view(-1,3*H);return None,dh,g.T@h[:-1].reshape(-1,H),i.T@x.reshape(-1,1),i.sum(0),g.sum(0)
class Scan(torch.autograd.Function):
 @staticmethod
 def forward(ctx,w,a,s):
  w=w.transpose(0,1).contiguous();a=a.transpose(0,1).contiguous();T,B,D=w.shape;h=w.new_empty(T+1,B,D);h[0].copy_(s);L.scan_f(*map(ptr,(w,a,h)),T,B*D);ctx.save_for_backward(w,a,h);return h[1:].transpose(0,1),h[-1]
 @staticmethod
 def backward(ctx,dy,ds):
  w,a,h=ctx.saved_tensors;T,B,D=w.shape;dy=dy.transpose(0,1).contiguous();ds=ds.contiguous().clone();dw=torch.empty_like(w);da=torch.empty_like(a);L.scan_b(*map(ptr,(w,a,h,dy,ds,dw,da)),T,B*D);return dw.transpose(0,1),da.transpose(0,1),ds

def forward(self,x,h=None):
 zero=x.new_zeros(x.shape[0],16);s=x.new_zeros(x.shape[0],48) if h is None else h[0,:,:48].contiguous();r=self.rnn
 z,fast=GRU.apply(x,s,r.weight_hh_l0,r.weight_ih_l0,r.bias_ih_l0,r.bias_hh_l0)
 prev=z;seq=[];ends=[]
 for i,(w,g) in enumerate(zip([self.write,*self.writes,*self.new_writes],[self.gate,*self.gates,*self.new_gates])):
  if i==3 and self.topology=='branching':prev=seq[1]
  s=zero if h is None else h[0,:,48+16*i:64+16*i];a=(.001+.249*torch.sigmoid(g(prev))) if i==0 else (.0001+.2499*torch.sigmoid(g(prev)));prev,s=Scan.apply(torch.tanh(w(prev)),a,s);seq.append(prev);ends.append(s)
 return (self.readout(z)+self.memory_read(seq[0])+self.abstract_read(torch.cat(seq[1:3],-1))+self.new_read(torch.cat(seq[3:5],-1))).squeeze(-1),torch.cat([fast,*[s[None] for s in ends]],-1)

def enable(f):f.forward=types.MethodType(forward,f);return f

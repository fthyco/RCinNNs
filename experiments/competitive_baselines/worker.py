"""E12.1: fixed width search and structured hard-concrete gates (independent adaptation)."""
import argparse, hashlib, json, math, os, sys, time, traceback
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'code').exists(): ROOT=ROOT.parent
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'code'/'src')]
import torch
from torch import nn
from torch.nn import functional as F
from synthetic_data import data
from diva.multilayer import generator
from fixed_mlp import metrics
BETA=2/3; GAMMA=-.1; ZETA=1.1

def connections(w): return 2*w[0]+w[0]*w[1]+w[1]*w[2]+w[2]

class Net(nn.Module):
    def __init__(self,w,gated):
        super().__init__(); self.w=w; self.gated=gated
        self.layers=nn.ModuleList([nn.Linear(a,b).double() for a,b in zip((2,w,w,w),(w,w,w,1))]); self.log_alpha=nn.ParameterList([nn.Parameter(torch.full((w,),2.,dtype=torch.float64)) for _ in range(3)] if gated else [])
    def probs(self):return [(a-BETA*math.log(-GAMMA/ZETA)).sigmoid() for a in self.log_alpha]
    def expected(self):return connections([p.sum() for p in self.probs()]) if self.gated else connections([self.w]*3)
    def gates(self,g=None,det=False):
        if not self.gated:return None
        out=[]
        for a in self.log_alpha:
            if det:s=a.sigmoid()
            else:
                u=torch.rand(a.shape,dtype=a.dtype,generator=g).clamp(1e-12,1-1e-12);s=((u.log()-(-u).log1p()+a)/BETA).sigmoid()
            out.append((s*(ZETA-GAMMA)+GAMMA).clamp(0,1))
        return out
    def forward(self,x,mask=None):
        for i,l in enumerate(self.layers):
            x=l(x)
            if i<3:
                x=x.relu()
                if mask is not None:x=x*mask[i]
        return x.squeeze(-1)

@torch.no_grad()
def ev(m,xy,seed,samples=128):
    x,y=xy;g=generator(seed);p=torch.zeros_like(y);cond=0.
    for i in range(samples if m.gated else 1):
        z=m(x,m.gates(g));p+=z.sigmoid();cond+=float(F.binary_cross_entropy_with_logits(z,y))
    n=samples if m.gated else 1;v=metrics(p/n,y,cond/n)
    z=m(x,m.gates(det=True));d=metrics(z.sigmoid(),y,float(F.binary_cross_entropy_with_logits(z,y)))
    return dict(predictive=v,deterministic=d)

def run(a):
    torch.set_num_threads(1);torch.manual_seed(42);tr,va,_,hashes=data('SpiralHard',42);x,y=tr;n=len(y);m=Net(a.width,a.mode=='l0');opt=torch.optim.Adam(m.parameters(),lr=a.lr);g=generator(42123);bh=hashlib.sha256();trace=[];start=time.perf_counter();work=0;t=0;dense=connections([a.width]*3)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    d=dict(mode=a.mode,width=a.width,alpha=a.alpha,lr=a.lr,seed=42,requested_steps=a.steps,hashes=hashes,trace=trace,dense_connections=dense,torch=str(torch.__version__))
    try:
        for t in range(1,a.steps+1):
            ids=torch.randperm(n,generator=generator(42+300000+t))[:32];bh.update(ids.numpy().tobytes());opt.zero_grad(set_to_none=True);z=m(x[ids],m.gates(g));fit=F.binary_cross_entropy_with_logits(z,y[ids]);obj=fit+a.alpha*m.expected()
            if not torch.isfinite(obj):raise FloatingPointError('nonfinite objective')
            obj.backward();opt.step();work+=32*dense
            if t%400==0 or t==a.steps:
                mask=m.gates(det=True);widths=[int((v>0).sum()) for v in mask] if mask is not None else [a.width]*3
                row=dict(step=t,validation=ev(m,va,919191+42),expected_connections=float(m.expected().detach()) if m.gated else dense,deterministic_widths=widths,deterministic_connections=connections(widths),forward_proxy=work)
                trace.append(row);print(t,row['validation']['predictive']['accuracy'],row['expected_connections'],flush=True)
        d.update(status='completed',steps=t,train=ev(m,tr,555+42),final=trace[-1])
    except Exception as e:
        d.update(status='failed',steps=t,error=str(e),traceback=traceback.format_exc());raise
    finally:
        d.update(wall=time.perf_counter()-start,batch_hash=bh.hexdigest(),forward_proxy=work);out.write_text(json.dumps(d,indent=2,allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['fixed','l0'],required=True);p.add_argument('--width',type=int,required=True);p.add_argument('--alpha',type=float,default=0);p.add_argument('--lr',type=float,default=.01);p.add_argument('--steps',type=int,default=8000);p.add_argument('--out',required=True);run(p.parse_args())

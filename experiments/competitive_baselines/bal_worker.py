"""BAL-inspired relaxed prefix masks; adapted from Dikov & Bayer 2019 equations.
Independent task-specific implementation, not the original paper experiments.
"""
import argparse, hashlib, json, math, os, sys, time, traceback
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'code').exists():ROOT=ROOT.parent
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'code'/'src')]
import torch
from torch import nn
from torch.nn import functional as F
from synthetic_data import data
from diva.multilayer import generator
from fixed_mlp import metrics
from worker import connections

def logits(loc,scale,cat):
    # Density evaluated at discrete sizes, as in AdaptiveSize reference.
    mass=(torch.special.ndtr((cat[-1]-loc)/scale)-torch.special.ndtr((cat[0]-loc)/scale)).clamp_min(1e-100)
    return (-.5*((cat-loc)/scale).square()-scale.log()-.5*math.log(2*math.pi)-mass.log()).clamp_min(math.log(1e-8))

def log_sample(a,g,temp=1.):
    u=torch.rand(a.shape,generator=g,dtype=a.dtype).clamp(1e-12,1-1e-12)
    return ((a-(-u.log()).log())/temp).log_softmax(-1)

def density_part(a,logz,temp):
    # Terms -sum(logz) and lgamma(K) cancel in the log density ratio.
    v=a-temp*logz; k=a.shape[-1]
    return (k-1)*math.log(temp)+v.sum(-1)-k*v.logsumexp(-1)

class Net(nn.Module):
    def __init__(self,loc,scale):
        super().__init__();w=48;self.cat=torch.arange(1,w+1,dtype=torch.float64)
        self.loc=nn.Parameter(torch.full((3,1),loc,dtype=torch.float64));self.raw=nn.Parameter(torch.full_like(self.loc,math.log(math.expm1(scale))))
        self.prior=logits(self.loc.detach(),F.softplus(self.raw.detach()),self.cat)
        self.layers=nn.ModuleList([nn.Linear(a,b).double() for a,b in zip((2,w,w,w),(w,w,w,1))])
    def q(self):return logits(self.loc.clamp(0,49),F.softplus(self.raw).clamp_min(.001),self.cat)
    def mask(self,g):return log_sample(self.q(),g).exp().flip(-1).cumsum(-1).flip(-1)
    def kl(self,g):
        q=self.q();z=log_sample(q,g);return (density_part(q,z,1.)-density_part(self.prior,z,.001)).sum()
    def width(self):return (self.q().softmax(-1)*self.cat).sum(-1)
    def hard(self):return (self.cat<=self.q().argmax(-1,keepdim=True)+1).double()
    def forward(self,x,mask):
        for i,l in enumerate(self.layers):
            x=l(x)
            if i<3:x=x.relu()*mask[i]
        return x.squeeze(-1)

@torch.no_grad()
def ev(m,xy,seed):
    x,y=xy;g=generator(seed);p=torch.zeros_like(y);cond=0.
    for i in range(128):
        z=m(x,m.mask(g));p+=z.sigmoid()/128;cond+=float(F.binary_cross_entropy_with_logits(z,y))/128
    z=m(x,m.hard());return dict(predictive=metrics(p,y,cond),deterministic=metrics(z.sigmoid(),y,float(F.binary_cross_entropy_with_logits(z,y))))

def check():
    from torch.distributions import RelaxedOneHotCategorical
    a=torch.tensor([.1,1.2,-.3],dtype=torch.float64);b=torch.tensor([.4,-.5,.2],dtype=torch.float64);z=log_sample(a,generator(42),.7)
    q=RelaxedOneHotCategorical(torch.tensor(.7,dtype=a.dtype),logits=a);p=RelaxedOneHotCategorical(torch.tensor(.4,dtype=a.dtype),logits=b)
    torch.testing.assert_close(density_part(a,z,.7)-density_part(b,z,.4),q.log_prob(z.exp())-p.log_prob(z.exp()),atol=1e-10,rtol=1e-10)
    print('KL density ratio check PASS',flush=True)

def run(a):
    torch.set_num_threads(1);check();torch.manual_seed(42);tr,va,_,h=data('SpiralHard',42);x,y=tr;n=len(y);m=Net(a.loc,a.scale);opt=torch.optim.Adam(m.parameters(),lr=.003);g=generator(42123);bh=hashlib.sha256();trace=[];t=0;st=time.perf_counter();out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    d=dict(mode='bal_diagnostic',loc=a.loc,scale=a.scale,seed=42,requested_steps=a.steps,hashes=h,trace=trace,dense_connections=4752,torch=str(torch.__version__))
    try:
        for t in range(1,a.steps+1):
            ids=torch.randperm(n,generator=generator(42+300000+t))[:32];bh.update(ids.numpy().tobytes());opt.zero_grad(set_to_none=True);fit=F.binary_cross_entropy_with_logits(m(x[ids],m.mask(g)),y[ids]);obj=fit+m.kl(g)/n
            if not torch.isfinite(obj):raise FloatingPointError('nonfinite objective')
            obj.backward();opt.step()
            if t%400==0 or t==a.steps:
                widths=m.width().detach().tolist();hard=m.hard().sum(-1).int().tolist();row=dict(step=t,validation=ev(m,va,919233),expected_connections=connections(widths),expected_widths=widths,deterministic_widths=hard,deterministic_connections=connections(hard),forward_proxy=t*32*4752);trace.append(row);print(t,row['validation']['predictive']['accuracy'],row['expected_connections'],flush=True)
        d.update(status='completed',steps=t,train=ev(m,tr,597),final=trace[-1])
    except Exception as e:
        d.update(status='failed',steps=t,error=str(e),traceback=traceback.format_exc());raise
    finally:
        d.update(wall=time.perf_counter()-st,batch_hash=bh.hexdigest(),forward_proxy=t*32*4752);out.write_text(json.dumps(d,indent=2,allow_nan=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--loc',type=float,required=True);p.add_argument('--scale',type=float,required=True);p.add_argument('--steps',type=int,default=8000);p.add_argument('--out',required=True);run(p.parse_args())

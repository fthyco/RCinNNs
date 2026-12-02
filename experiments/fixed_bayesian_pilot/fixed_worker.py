"""P5c.1 fixed Bayesian capacity baseline; no held-out scoring."""
import argparse,json,time,resource,hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
from coordinate_identity import Model as Stable
from diva.multilayer import CoordinateAdam,DualConstraint,FLOOR,generator
from diva.model import normal_kl
from synthetic_data import data
from predictive_evaluation import evaluate
import fused_cpu
class Fixed(Stable):
    def laws(self):
        q=[torch.zeros(w,dtype=torch.float64) for w in self.widths]
        for a in q:a[-1]=1
        return q
    def kl(self):return sum(normal_kl(a,F.softplus(b)+FLOOR).sum() for a,b in zip(self.mu,self.rho))
def run(seed,width,steps,out):
    torch.set_num_threads(1);fused_cpu.install('fused')
    tr,va,_,hashes=data('SpiralHard',seed);x,y=tr;n=len(y)
    m=Fixed(seed,width,width);m.rate_mu.requires_grad_(False);m.rate_rho.requires_grad_(False)
    opt=CoordinateAdam([dict(params=m.mu,lr=.035),dict(params=m.rho,lr=.0105)])
    dual=DualConstraint(target=.15);ds=torch.tensor(m.widths).expand(8,-1);work=0;trace=[];start=time.process_time();wall=time.perf_counter();bh=hashlib.sha256();conn=2*width**2+3*width
    out.mkdir(exist_ok=True,parents=True);p=out/f'seed{seed}_w{width}.json';partial=out/f'seed{seed}_w{width}_partial.json';assert not p.exists()
    for t in range(1,steps+1):
        ids=torch.randperm(n,generator=generator(seed+300000+t))[:32];bh.update(ids.numpy().tobytes());opt.zero_grad(set_to_none=True)
        z=m.logits(x[ids],ds,m.draws(8000000+seed+t,8));fit=F.binary_cross_entropy_with_logits(z,y[ids].expand_as(z));obj=dual.multiplier*n*fit+m.kl();obj.backward()
        if not torch.isfinite(obj) or any(p.grad is None or not torch.isfinite(p.grad).all() for p in [*m.mu,*m.rho]):raise FloatingPointError(f'nonfinite at {t}')
        opt.step();dual.observe_train_nll(float(fit.detach()));work+=32*8*conn
        if t%400==0 or t==steps:
            v=evaluate(m,va,919191+seed,'DIVA-current',128);row=dict(step=t,validation=v,total_kl=float(m.kl().detach()),dual=dual.multiplier,ema=dual.ema,forward_proxy=work);trace.append(row);partial.write_text(json.dumps(dict(trace=trace),allow_nan=False));print(seed,width,t,v['accuracy'],v['nll'],flush=True)
    train=evaluate(m,tr,555+seed,'DIVA-current',128);r=dict(seed=seed,width=width,widths=list(m.widths),steps=steps,epsilon=.15,status='completed',hashes=hashes,batch_sha256=bh.hexdigest(),train=train,validation=trace[-1]['validation'],structural_kl=0.,weight_kl=float(m.kl().detach()),expected_connections=conn,physical_connections=conn,forward_proxy=work,backward_proxy=work,dual=dual.multiplier,trace=trace,feasible=train['conditional_nll']<=.15,cpu=time.process_time()-start,wall=time.perf_counter()-wall,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,torch_version=str(torch.__version__))
    p.write_text(json.dumps(r,indent=2,allow_nan=False));partial.unlink();print('DONE',seed,width,train['conditional_nll'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('seed',type=int);a.add_argument('width',type=int);a.add_argument('--steps',type=int,default=8000);a.add_argument('--out',type=Path,default=Path('fixed_runs'));args=a.parse_args();run(args.seed,args.width,args.steps,args.out)

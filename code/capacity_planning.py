"""Matched G6 allocation screening, validation only; not reproductions of published methods."""
import argparse, concurrent.futures as cf, json, time, math
from pathlib import Path
import torch
from torch.nn import functional as F
import structural_timescale as g3
from conditional_gradients import conditional
from diva.multilayer import MultilayerDIVA, DualConstraint
from diva.model import log_width_mass
class Model(g3.Audit):
    def __init__(self,seed,initial=8,budget=48,refkl=False,input_dim=2):
        MultilayerDIVA.__init__(self,input_dim,(initial,)*3,seed,budget,'restore')
        self.lr_mu,self.lr_rho,self.structural_lr,self.variant=.005,.003,.007,'birth01'
        self.scales=[1.]*8;self.refkl=refkl
    def costs(self,weighting='inclusion'):
        k=super().costs(weighting)
        if not self.refkl:return k
        c=self.cuts(self.budget);prior=log_width_mass(c,-.7,1.);s=0*self.rate_mu.sum()
        for i in range(self.depth):
            lq=log_width_mass(c,self.rate_mu[i],F.softplus(self.rate_rho[i])+g3.FLOOR);s=s+(lq.exp()*(lq-prior)).sum()
        return s,k[1],k[2]
def plan(m,mode,ema,*,epsilon=.15):
    cap=24 if mode=='direct24' else getattr(m,'allocation_cap',m.budget)
    targets=tuple(min(cap,m.required(i)) for i in range(3))
    if mode in ('direct24','direct48','refkl'):return targets
    out=[]
    for i,(w,t) in enumerate(zip(m.widths,targets)):
        if t>w:out.append(min(t,w+max(2,math.ceil(.25*w))))
        elif mode=='hold' and (ema is None or ema>epsilon):out.append(w)
        elif mode=='hysteresis' and (w<=2 or m.tail(i,w-2)>.005):out.append(w)
        else:out.append(max(t,w-2))
    return tuple(out)
def step(m,opt,dual,x,y,n,seed,t):
    q=m.laws();ds=m.sample(q,24,seed+13859);w=m.draws(seed,24);opt.zero_grad(set_to_none=True)
    z=m.logits(x,ds,w);loss=F.binary_cross_entropy_with_logits(z,y.expand_as(z),reduction='none').mean(1);d=loss.detach();b=(d.sum()-d)/23;fit=loss.mean()
    parts=[((d-b)*v.clamp_min(1e-300).log()[ds[:,j]-1]).mean() for j,v in enumerate(q)];i=(t-1)%m.depth;parts[i]=conditional(m,x,y,seed,q,i)
    sur=sum(parts);obj=dual.multiplier*n*(fit+sur-sur.detach())+sum(m.costs());obj.backward()
    if not torch.isfinite(obj) or any(p.grad is None or not torch.isfinite(p.grad).all() for p in m.parameters()):raise FloatingPointError('nonfinite')
    opt.step();dual.observe_train_nll(float(fit.detach()));w=m.widths;return len(x)*(24+2*w[i])*(2*w[0]+sum(a*b for a,b in zip(w,w[1:]))+w[-1])
def check():
    m=Model(42);o=m.optimizer();k=m.costs()[0].item();m.refkl=True;k0=m.costs()[0].item();o=m.resize(o,(16,12,8));k1=m.costs()[0].item();assert abs(k0-k1)<1e-12
    for mode in ['direct24','direct48','staged','hold','hysteresis','refkl']:
        w=plan(m,mode,.4);assert all(1<=v<=m.budget for v in w)
    print('fixed-reference KL invariance and allocation bounds PASS', k,k0,k1,flush=True)
def run(job):
    task,mode,seed,steps,initial,out,*limits=job;torch.set_num_threads(1);tr,va,_,hashes=g3.data(task,seed);x,y=tr;n=len(y);m=Model(seed,initial,budget=limits[0] if limits else 48,refkl=mode=='refkl');m.allocation_cap=limits[1] if limits else m.budget;opt=m.optimizer();dual=DualConstraint();trace=[];events=[];work=0;peak=sum(m.widths);peakmem=0;cpu=time.process_time();traincpu=0.
    for t in range(1,steps+1):
        ts=time.process_time();ids=torch.randperm(n,generator=g3.generator(seed+300000+t))[:32]
        if t%20==0:
            old=m.widths;target=plan(m,mode,dual.ema);opt=m.resize(opt,target)
            if old!=m.widths:events.append([t,old,m.widths])
        work+=step(m,opt,dual,x[ids],y[ids],n,8000000+seed+t,t);peak=max(peak,sum(m.widths));peakmem=max(peakmem,sum(m.memory(opt).values()));traincpu+=time.process_time()-ts
        if t%400==0 or t==steps:
            v=g3.evaluate(m,va,919191+seed,'DIVA-current',128);trace.append(dict(step=t,validation=v,dual=dual.multiplier,ema=dual.ema,cap_tail=[m.tail(i,m.budget) for i in range(3)],**g3.snap(m,opt,'DIVA-current')));print(task,mode,seed,t,round(v['accuracy'],4),round(v['nll'],4),m.widths,flush=True)
    train=g3.evaluate(m,tr,555+seed,'DIVA-current',128)
    r=dict(task=task,mode=mode,seed=seed,steps=steps,initial=initial,noise_envelope=m.budget,allocation_cap=(24 if mode=='direct24' else m.allocation_cap),hashes=hashes,trace=trace,events=events,work=work,peak_width=peak,peak_memory=peakmem,train=train,train_cpu=traincpu,total_cpu=time.process_time()-cpu)
    Path(out,f'{task}_{mode}_{seed}_i{initial}.json').write_text(json.dumps(r,indent=2,allow_nan=False));return task,mode,seed,trace[-1]['validation']
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--modes',nargs='+',default=['direct24','direct48','staged','hold','hysteresis','refkl']);p.add_argument('--seeds',nargs='+',type=int,default=[42]);p.add_argument('--tasks',nargs='+',default=['SpiralHard']);p.add_argument('--steps',type=int,default=4000);p.add_argument('--initial',type=int,default=8);p.add_argument('--out',default='/mnt/data/diva_g6_runs');p.add_argument('--workers',type=int,default=4);p.add_argument('--envelope',type=int,default=48);p.add_argument('--cap',type=int,default=None);a=p.parse_args();torch.set_num_threads(1);check();Path(a.out).mkdir(exist_ok=True)
    jobs=[(t,m,s,a.steps,a.initial,a.out,a.envelope,a.cap or a.envelope) for s in a.seeds for t in a.tasks for m in a.modes if not Path(a.out,f'{t}_{m}_{s}_i{a.initial}.json').exists()]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for f in cf.as_completed([pool.submit(run,j) for j in jobs]):print('DONE',f.result(),flush=True)

import argparse, concurrent.futures as cf, json, math, time
from pathlib import Path
import torch
from torch.nn import functional as F
from diva.multilayer import MultilayerDIVA, CoordinateAdam, DualConstraint, generator, inclusion, update, FLOOR
from diva.model import normal_kl, log_width_mass, _inv_softplus
from synthetic_data import data
from predictive_evaluation import evaluate,snap
RATES={'T0':.007,'T1':.003,'T2':.001,'T3':.0003}
MODES={k:(.005,.003,'birth01') for k in RATES}
class Audit(MultilayerDIVA):
    def __init__(self,seed,mode):
        super().__init__(2,(8,)*3,seed,24,'restore'); self.lr_mu,self.lr_rho,self.variant=MODES[mode]; self.structural_lr=RATES[mode]
        self.scales=[1.,.25,.5,.25,.5,.25,1/math.sqrt(8),.25] if self.variant=='scaled' else [1.]*8
    def optimizer(self):
        return CoordinateAdam([dict(params=self.mu,lr=self.lr_mu),dict(params=self.rho,lr=self.lr_rho),dict(params=[self.rate_mu,self.rate_rho],lr=self.structural_lr)])
    def costs(self,weighting='inclusion'):
        if self.variant!='scaled':return super().costs(weighting)
        q=self.laws();p=[inclusion(v) for v in q]
        k=[normal_kl(a,F.softplus(b)+FLOOR,prior_std=s) for a,b,s in zip(self.mu,self.rho,self.scales)]
        structural=0*self.rate_mu.sum()
        for i,m in enumerate(self.widths):
            if m>1:structural=structural+(q[i]*(q[i].clamp_min(1e-300).log()-log_width_mass(self.cuts(m),-.7,1.))).sum()
        hidden=sum((k[2*i]*p[i]*(p[i-1][:,None] if i else 1)).sum()+(k[2*i+1]*p[i]).sum() for i in range(self.depth))+(k[-2]*p[-1]).sum()
        return structural,k[-1],hidden
    @torch.no_grad()
    def resize(self,opt,widths):
        old=self.widths
        if tuple(widths)==old:return opt
        def keys(s,g):
            if not s:return torch.zeros(1,dtype=torch.long)
            if len(s)==1:return torch.arange(s[0])
            return (torch.arange(s[0])[:,None]*g[1]+torch.arange(s[1])[None,:]).flatten()
        gs=self.shapes((self.budget,)*self.depth)
        seen=[torch.cat((keys(s,g),a[0])) for s,g,a in zip(self.shapes(old),gs,self.retired)]
        opt=super().resize(opt,widths)
        if self.variant!='unit':
            for j,(r,s,g,k) in enumerate(zip(self.rho,self.shapes(widths),gs,seen)):
                fresh=~torch.isin(keys(s,g),k)
                std=.1 if self.variant=='birth01' else self.scales[j]
                r.view(-1)[fresh]=_inv_softplus(std-FLOOR)
                if self.variant=='scaled' and fresh.any():
                    torch.testing.assert_close(normal_kl(self.mu[j].flatten()[fresh],F.softplus(r.flatten()[fresh])+FLOOR,prior_std=std),torch.zeros(int(fresh.sum()),dtype=r.dtype),atol=1e-12,rtol=0)
        return opt

@torch.no_grad()
def common_law(m):
    return torch.stack([log_width_mass(m.cuts(m.budget),m.rate_mu[i],F.softplus(m.rate_rho[i])+FLOOR).exp() for i in range(m.depth)])

def run(job):
    task,mode,seed,steps,out=job;torch.set_num_threads(1);tr,va,_,h=data(task,seed);x,y=tr;n=len(y);m=Audit(seed,mode);opt=m.optimizer();dual=DualConstraint();trace=[];work=0;start=time.process_time();events=[];prev=common_law(m);init=prev.clone();path=torch.zeros(3,dtype=torch.float64);pressure=0;peak=sum(m.widths)
    for t in range(1,steps+1):
        ids=torch.randperm(n,generator=generator(seed+300000+t))[:32]
        if t%20==0:
            old=m.widths;opt=m.resize(opt,tuple(m.required(i) for i in range(3)))
            if old!=m.widths:events.append([t,old,m.widths])
        fit=update(m,opt,x[ids],y[ids],n,8000000+seed+t,dual,24,'inclusion');w=m.widths;work+=32*24*(2*w[0]+sum(a*b for a,b in zip(w,w[1:]))+w[-1])
        peak=max(peak,sum(w))
        if t%20==0 or t==steps:
            q=common_law(m);path+=(q-prev).abs().sum(-1)/2;prev=q;pressure+=int(any(m.tail(i,m.budget)>.01 for i in range(3)));assert opt.param_groups[-1]["lr"]==RATES[mode]
        if t%400==0 or t==steps:
            v=evaluate(m,va,919191+seed,'DIVA-current',128);trace.append(dict(step=t,validation=v,dual=dual.multiplier,tv_path_20=path.tolist(),tv_from_initial=((prev-init).abs().sum(-1)/2).tolist(),cap_tail=[m.tail(i,m.budget) for i in range(3)],**snap(m,opt,'DIVA-current')))
            print(task,mode,seed,t,round(v['accuracy'],4),round(v['nll'],4),w,flush=True)
    train=evaluate(m,tr,555+seed,'DIVA-current',128)
    r=dict(task=task,mode=mode,seed=seed,steps=steps,lr=MODES[mode],structural_lr=RATES[mode],peak_width=peak,pressure_checks=pressure,prior_scales=m.scales,hashes=h,trace=trace,train=train,events=events,work=work,cpu=time.process_time()-start)
    Path(out,f'{task}_{mode}_{seed}.json').write_text(json.dumps(r,indent=2,allow_nan=False));return task,mode,seed,trace[-1]['validation']
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES));p.add_argument('--seeds',nargs='+',type=int,default=[42,123]);p.add_argument('--tasks',nargs='+',default=['SpiralHard']);p.add_argument('--steps',type=int,default=4000);p.add_argument('--out',default='/mnt/data/diva_g3_runs');a=p.parse_args();Path(a.out).mkdir(exist_ok=True,parents=True)
    jobs=[(t,m,s,a.steps,a.out) for t in a.tasks for s in a.seeds for m in a.modes if not Path(a.out,f'{t}_{m}_{s}.json').exists()]
    with cf.ProcessPoolExecutor(max_workers=4) as pool:
        for f in cf.as_completed([pool.submit(run,j) for j in jobs]):print('DONE',f.result(),flush=True)

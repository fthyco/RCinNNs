"""G6.7: calibrate initial q, leave p, loss, and progressive Hold unchanged."""
import argparse, concurrent.futures as cf, json, math, time
from pathlib import Path
import torch
from torch.nn import functional as F
from coordinate_identity import Model as Base
from capacity_planning import g3, DualConstraint, step, plan
from diva.model import _inv_softplus, log_width_mass, normal_kl
from conditional_gradients import conditional
from diva.multilayer import FLOOR
ROOT=Path('/mnt/data/diva_g68_runs')
MODES={k:(.01,.3) for k in ('ref128','latent','reserve','frontier','scheduled')}
class Model(Base):
    def costs(self,weighting='inclusion'):
        k=super().costs(weighting)
        if self.mode=='ref128':
            c=self.cuts(128);lp=log_width_mass(c,-.7,1.);s=sum((lq.exp()*(lq-lp)).sum() for lq in [log_width_mass(c,self.rate_mu[i],F.softplus(self.rate_rho[i])+FLOOR) for i in range(self.depth)])
        elif self.mode=='latent':s=normal_kl(self.rate_mu,F.softplus(self.rate_rho)+FLOOR,-.7,1.).sum()
        else:return k
        return s,k[1],k[2]
def allocate(m,ema,t=20,*,epsilon=.15):
    if m.mode not in ('reserve','frontier','scheduled'):return plan(m,'hold',ema,epsilon=epsilon)
    out=[]
    for i,w in enumerate(m.widths):
        target=min(m.budget,m.required(i)+(2 if ema is None or ema>epsilon else 0))
        if m.mode=='scheduled' and (ema is None or ema>epsilon):target=max(target,min(24,2+2*(t//200)))
        if target>w:out.append(min(target,w+max(2,math.ceil(.25*w))))
        elif ema is None or ema>epsilon:out.append(w)
        else:out.append(max(target,w-2))
    return tuple(out)
def train_step(m,opt,dual,x,y,n,seed,t):
    if m.mode not in ('frontier','scheduled') or (dual.ema is not None and dual.ema<=dual.target):return step(m,opt,dual,x,y,n,seed,t)
    q=m.laws();ds=m.sample(q,24,seed+13859);w=m.draws(seed,24);opt.zero_grad(set_to_none=True)
    z=m.logits(x,ds,w);loss=F.binary_cross_entropy_with_logits(z,y.expand_as(z),reduction='none').mean(1);d=loss.detach();b=(d.sum()-d)/23;fit=loss.mean()
    parts=[((d-b)*v.clamp_min(1e-300).log()[ds[:,j]-1]).mean() for j,v in enumerate(q)];i=(t-1)%m.depth;parts[i]=conditional(m,x,y,seed,q,i)
    # Auxiliary weight-only exposure; no direct structural gradient, original fit for dual.
    d2=torch.tensor(m.widths,dtype=torch.long).expand(4,-1);z2=m.logits(x,d2,m.draws(seed+981231,4));aux=F.binary_cross_entropy_with_logits(z2,y.expand_as(z2))
    sur=sum(parts);obj=dual.multiplier*n*(fit+sur-sur.detach()+.1*(aux-aux.detach()))+sum(m.costs());obj.backward()
    if not torch.isfinite(obj) or any(p.grad is None or not torch.isfinite(p.grad).all() for p in m.parameters()):raise FloatingPointError('nonfinite')
    opt.step();dual.observe_train_nll(float(fit.detach()));w=m.widths;return len(x)*(28+2*w[i])*(2*w[0]+sum(a*b for a,b in zip(w,w[1:]))+w[-1])
@torch.no_grad()
def initialize(m,mode):
    spec=MODES[mode]
    if spec is not None:
        tail,sigma=spec; cut=_inv_softplus(-math.log1p(-.9)/m.widths[0]);z=float(torch.special.ndtri(torch.tensor(tail,dtype=torch.float64)))
        m.rate_mu.fill_(cut-sigma*z);m.rate_rho.fill_(_inv_softplus(sigma-FLOOR))
        assert all(abs(m.tail(i,w)-tail)<1e-10 for i,w in enumerate(m.widths))
    return structural(m)
@torch.no_grad()
def structural(m):
    q=[log_width_mass(m.cuts(128),m.rate_mu[i],F.softplus(m.rate_rho[i])+FLOOR).exp() for i in range(m.depth)]
    return dict(rate_mu=m.rate_mu.tolist(),rate_sigma=(F.softplus(m.rate_rho)+FLOOR).tolist(),tail=[m.tail(i,w) for i,w in enumerate(m.widths)],tail_initial2=[m.tail(i,2) for i in range(m.depth)],q_first6=[v[:6].tolist() for v in q],expected_clipped128=[float((v*torch.arange(1,129)).sum()) for v in q],q99=[m.required(i) for i in range(m.depth)])
def run(job):
    task,mode,seed,steps=job;torch.set_num_threads(1);tr,va,_,hashes=g3.data(task,seed);x,y=tr;n=len(y);m=Model(seed,2,96);m.allocation_cap=96;m.mode=mode;initial=initialize(m,mode);opt=m.optimizer();dual=DualConstraint();trace=[];events=[];work=0;peak=sum(m.widths);cpu=time.process_time();viol=0;checks=0
    for t in range(1,steps+1):
        ids=torch.randperm(n,generator=g3.generator(seed+300000+t))[:32]
        if t%20==0:
            old=m.widths;target=allocate(m,dual.ema,t);opt=m.resize(opt,target);risk=1-math.prod(1-m.tail(i,w) for i,w in enumerate(m.widths));checks+=1;viol+=int(risk>.01)
            if old!=m.widths:events.append([t,old,m.widths,risk])
        work+=train_step(m,opt,dual,x[ids],y[ids],n,8000000+seed+t,t);peak=max(peak,sum(m.widths))
        if t in (20,100,200) or t%400==0 or t==steps:
            v=g3.evaluate(m,va,919191+seed,'DIVA-current',128);s=g3.snap(m,opt,'DIVA-current');trace.append(dict(step=t,validation=v,dual=dual.multiplier,ema=dual.ema,work=work,structural=structural(m),**s));print(task,mode,seed,t,round(v['accuracy'],4),round(v['nll'],4),m.widths,flush=True)
            (ROOT/f'{task}_{mode}_{seed}_partial.json').write_text(json.dumps(trace,allow_nan=False))
    train=g3.evaluate(m,tr,555+seed,'DIVA-current',128)
    saved=m.laws
    def full_laws():
        q=[torch.zeros(w,dtype=torch.float64) for w in m.widths]
        for v in q:v[-1]=1.
        return q
    m.laws=full_laws
    full_val=g3.evaluate(m,va,919191+seed,'DIVA-current',128)
    m.laws=saved
    r=dict(full_width_validation=full_val,task=task,mode=mode,seed=seed,steps=steps,initial=initial,hashes=hashes,trace=trace,events=events,work=work,peak_width=peak,train=train,total_cpu=time.process_time()-cpu,allocation_checks=checks,violating_checks=viol)
    (ROOT/f'{task}_{mode}_{seed}.json').write_text(json.dumps(r,indent=2,allow_nan=False));(ROOT/f'{task}_{mode}_{seed}_partial.json').unlink(missing_ok=True);return task,mode,seed,train
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[42,123]);p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES));p.add_argument('--tasks',nargs='+',default=['SpiralHard']);p.add_argument('--steps',type=int,default=4000);p.add_argument('--workers',type=int,default=4);a=p.parse_args();ROOT.mkdir(exist_ok=True);torch.set_num_threads(1)
    for mode in MODES:print('INIT',mode,initialize(Model(42,2,96),mode),flush=True)
    jobs=[(task,mode,s,a.steps) for task in a.tasks for mode in a.modes for s in a.seeds if not (ROOT/f'{task}_{mode}_{s}.json').exists()]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for f in cf.as_completed([pool.submit(run,j) for j in jobs]):print('DONE',f.result(),flush=True)

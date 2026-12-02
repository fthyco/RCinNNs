"""Independent T1–T5 smoke adapter. No modification of frozen code files."""
import argparse, hashlib, inspect, json, math, os, sys, time, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'code'/'src')]
import torch
from torch.nn import functional as F
import certified_screening as c
from diva.data import dataset_fingerprint
from diva.model import log_width_mass
from diva.multilayer import FLOOR

def entropy(r):
    return 0. if r==0 else -r*math.log(r)-(1-r)*math.log1p(-r)

def make_data(m,noise,n,seed):
    def split(count,s):
        x=torch.rand((count,),generator=torch.Generator().manual_seed(s),dtype=torch.float64)
        clean=(torch.sin(2*math.pi*m*x)>0).double()
        p=clean*(1-noise)+(1-clean)*noise
        y=(torch.rand(count,generator=torch.Generator().manual_seed(s+100000),dtype=torch.float64)<p).double()
        return (torch.stack((x,torch.zeros_like(x)),1),y),p,clean
    tr,_,_=split(n,seed+1);va,_,_=split(1024,seed+2);te,p,clean=split(4096,seed+3)
    return (tr,va,te,{k:dataset_fingerprint(*v) for k,v in zip(('train_sha256','validation_sha256','evaluation_sha256'),(tr,va,te))}),p,clean

@torch.no_grad()
def population(model,xy,p,clean,samples=128):
    x,_=xy; q=model.laws(); ds=model.sample(q,samples,910001); pred=torch.zeros_like(p); cond=0.
    for i in range(0,samples,16):
        k=min(16,samples-i); w=model.draws(920001+i,k)
        for j in range(0,len(x),256):
            z=model.logits(x[j:j+256],ds[i:i+k],w); target=p[j:j+256].expand_as(z)
            pred[j:j+256]+=z.sigmoid().sum(0)/samples
            cond+=float(F.binary_cross_entropy_with_logits(z,target,reduction='sum'))/(samples*len(x))
    marginal=float(F.binary_cross_entropy(pred.clamp(1e-12,1-1e-12),p))
    return dict(conditional_nll=cond,marginal_nll=marginal,clean_accuracy=float(((pred>=.5)==clean.bool()).double().mean()),population_brier=float(((pred-p)**2+p*(1-p)).mean()))

@torch.no_grad()
def structural(model):
    sig=F.softplus(model.rate_rho)+FLOOR; latent=float(model.costs()[0]); induced=0.
    for i,k in enumerate(model.widths):
        if k>1:
            lq=log_width_mass(model.cuts(k),model.rate_mu[i],sig[i]);lp=log_width_mass(model.cuts(k),-.7,1.)
            induced+=float((lq.exp()*(lq-lp)).sum())
    return dict(mu=model.rate_mu.tolist(),sigma=sig.tolist(),widths=list(model.widths),risk=model.risk(),latent_kl=latent,induced_kl=induced,kl_gap=latent-induced)

def run(a):
    if not 0<a.epsilon<math.log(2): raise ValueError('stable dual requires 0 < epsilon < log(2)')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);c.AUDIT=True;c.o.install('fused');c.RefModel.formulation='latent';c.g.proposal=c.pairwise;c.g.ROOT=out
    counters=c.monte_carlo_gradients.install(c.g,8,8,True)
    data,p,clean=make_data(a.m,a.noise,a.n,a.data_seed); captured={}; init=c.g.initialize; snap=c.g.g3.snap
    class Capture(c.RefModel):
        def __init__(self,seed,initial,budget):
            super().__init__(seed,a.initial,budget);captured['model']=self;captured['constructed']=list(self.widths)
        def enforce(self,opt):
            opt=super().enforce(opt)
            if 'post_risk' not in captured: captured['post_risk']=structural(self)
            return opt
    def initialize(model,mode):
        if a.initial!=2:
            # Use the same posterior as the width-2 reference, not the width-calibrated default.
            ref=c.RefModel(a.seed,2,96);init(ref,mode)
            with torch.no_grad():
                model.rate_mu.copy_(ref.rate_mu);model.rate_rho.copy_(ref.rate_rho)
        else: init(model,mode)
        captured['pre_risk']=structural(model)
    def snapshot(model,opt,method):
        d=snap(model,opt,method);d['structural_audit']=structural(model);return d
    c.g.AblationModel=Capture;c.g.initialize=initialize;c.g.g3.snap=snapshot;c.g.g3.data=lambda task,seed:data
    start=time.perf_counter()
    try:
        c.g.run(('oscillatory',a.seed,'400',a.steps,'after','no_rb',a.epsilon))
        f=out/f'oscillatory_{a.seed}_no_rb_{a.steps}.json';raw=json.loads(f.read_text());model=captured.pop('model');pop=population(model,data[2],p,clean,a.mc)
        h=entropy(a.noise);pop.update(entropy_floor=h,conditional_excess=pop['conditional_nll']-h,marginal_excess=pop['marginal_nll']-h)
        result=dict(status='smoke_only' if a.steps<8000 else 'coverage_only',config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},initialization=captured,population=pop,final=raw['trace'][-1],train=raw['train'],feasible_population=pop['conditional_nll']<=a.epsilon,feasible_train=raw['train']['conditional_nll']<=a.epsilon,mc_counters=counters,wall_seconds=time.perf_counter()-start)
        (out/'summary.tmp').write_text(json.dumps(result,indent=2,allow_nan=False));(out/'summary.tmp').replace(out/'summary.json')
    except Exception:
        (out/'failure.json').write_text(json.dumps(dict(status='failed',traceback=traceback.format_exc()),indent=2));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--m',type=int,default=1);p.add_argument('--noise',type=float,default=0.);p.add_argument('--n',type=int,default=2048);p.add_argument('--seed',type=int,default=42);p.add_argument('--data-seed',type=int,default=314159);p.add_argument('--initial',type=int,default=2);p.add_argument('--steps',type=int,default=100);p.add_argument('--epsilon',type=float,default=.15);p.add_argument('--mc',type=int,default=128);run(p.parse_args())

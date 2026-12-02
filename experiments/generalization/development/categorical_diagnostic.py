"""E07.3: categorical adapter of pinned stable; no changes to stable files."""
import argparse, inspect, json, os, sys, time, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'code'/'src')]
import torch
from torch import nn
from torch.nn import functional as F
import certified_screening as c
import multiclass as mc
from diva.model import _inv_softplus, normal_kl
from diva.multilayer import FLOOR, inclusion

class Categorical(c.RefModel):
    def __init__(self,seed,initial=2,budget=96,input_dim=64,output_dim=10):
        self.output_dim=output_dim
        super().__init__(seed,initial,budget,input_dim=input_dim)
        self.mu[-1]=nn.Parameter(torch.full((output_dim,),-.25,dtype=torch.float64))
        self.rho[-1]=nn.Parameter(torch.full_like(self.mu[-1],_inv_softplus(.1-FLOOR)))
    shapes=mc.Model.shapes
    logits=mc.Model.logits

def replace(src, old, new, count=1):
    assert src.count(old)==count,(old,src.count(old))
    return src.replace(old,new)

def install():
    torch.set_num_threads(1);c.AUDIT=True;c.o.install('fused');c.RefModel.formulation='latent';c.g.AblationModel=Categorical
    src=replace(inspect.getsource(c.g.run),'m=AblationModel(seed,2,96);','m=AblationModel(seed,2,96,input_dim=x.shape[1],output_dim=classes(task));')
    c.g.classes=mc.classes
    exec(compile(src,'<categorical constructor>','exec'),c.g.__dict__)
    c.g.g3.data=mc.data;c.g.g3.evaluate=mc.evaluate;c.g.losses=mc.losses
    old_snap=c.g.g3.snap
    def snap(m,opt,method):
        v=old_snap(m,opt,method)
        v['physical_connections']+=(m.output_dim-1)*m.widths[-1]
        v['expected_connections']+=(m.output_dim-1)*v['expected_widths'][-1]
        return v
    c.g.g3.snap=snap
    # Use exactly the same candidate algorithm, changing only likelihood and output MAC count.
    src=replace(inspect.getsource(c.pairwise),'F.binary_cross_entropy_with_logits(z,yy.expand_as(z),reduction=\'none\')','categorical_losses(z,yy)',2)
    src=replace(src,'+w[-1]\n    # Candidate-only','+m.output_dim*w[-1]\n    # Candidate-only')
    c.categorical_losses=mc.losses
    exec(compile(src,'<categorical screening>','exec'),c.__dict__)
    c.g.proposal=c.pairwise
    return c.monte_carlo_gradients.install(c.g,8,8,False)

def check(out):
    install();m=Categorical(42,2,96,input_dim=64,output_dim=10);m.mode='scheduled';c.g.initialize(m,'scheduled');opt=m.enforce(m.optimizer())
    x=torch.randn(16,64,dtype=torch.float64,generator=torch.Generator().manual_seed(11));y=torch.arange(16)%10
    ds=torch.tensor(m.widths).expand(8,-1);z=m.logits(x,ds,m.draws(7,8));assert z.shape==(8,16,10)
    torch.testing.assert_close(mc.losses(z,y).mean(),F.cross_entropy(z.reshape(-1,10),y.repeat(8)),rtol=0,atol=1e-12)
    # Enumerate per-coordinate inclusion cost independently of optimized routine.
    q=m.laws();p=[inclusion(v) for v in q];ks=[normal_kl(a,F.softplus(b)+FLOOR) for a,b in zip(m.mu,m.rho)]
    h=0.
    for l in range(m.depth):
        for i in range(ks[2*l].shape[0]):
            for j in range(ks[2*l].shape[1]):h+=ks[2*l][i,j]*p[l][j]*(p[l-1][i] if l else 1.)
        for j in range(len(p[l])):h+=ks[2*l+1][j]*p[l][j]
    for i in range(m.widths[-1]):
        for j in range(m.output_dim):h+=ks[-2][i,j]*p[-1][i]
    s,b,v=m.costs();torch.testing.assert_close(h,v,rtol=1e-12,atol=1e-12);torch.testing.assert_close(b,ks[-1].sum());torch.testing.assert_close(s,normal_kl(m.rate_mu,F.softplus(m.rate_rho)+FLOOR,-.7,1.).sum())
    (sum(m.costs())+mc.losses(z,y).mean()).backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    old=m.widths;opt=m.resize(opt,tuple(w+3 for w in old));torch.testing.assert_close(z,m.logits(x,ds,m.draws(7,8)),rtol=0,atol=1e-12);opt=m.resize(opt,old);torch.testing.assert_close(z,m.logits(x,ds,m.draws(7,8)),rtol=0,atol=1e-12)
    before=[p.clone() for p in m.parameters()];p=c.pairwise(m,opt,c.g.DualConstraint(),x,y,42,800,False,'400');assert p['max_screen_risk']<=.01+1e-12 and len(p['ranks'])==2 and all(v['exact_name'] and v['regret']<=1e-10 for v in p['ranks']);assert all(torch.equal(a,b) for a,b in zip(before,m.parameters()))
    out.mkdir(parents=True,exist_ok=False);(out/'checks.json').write_text(json.dumps(dict(cross_entropy=True,manual_kl=True,finite_gradients=True,resize_restore=True,screen_no_mutation=True,screen=p),indent=2));print('CHECK PASS',flush=True)

def run(task,seed,steps,epsilon,out):
    out.mkdir(parents=True,exist_ok=False);counters=install();c.g.ROOT=out;start=time.perf_counter()
    try:
        c.g.run((task,seed,'400',steps,'after','no_rb',epsilon))
        f=out/f'{task}_{seed}_no_rb_{steps}.json';d=json.loads(f.read_text());d.update(formulation='latent_certified_risk_repair_constraint',adapter='categorical',mc_counters=counters,wall=time.perf_counter()-start);f.write_text(json.dumps(d,indent=2,allow_nan=False));print('DONE',task,seed,flush=True)
    except Exception as e:
        (out/'failure.json').write_text(json.dumps(dict(task=task,seed=seed,steps=steps,epsilon=epsilon,error=str(e),traceback=traceback.format_exc()),indent=2));raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',choices=['Digits10','Digits9Rare']);p.add_argument('--seed',type=int,default=42);p.add_argument('--steps',type=int,default=4000);p.add_argument('--epsilon',type=float,default=.15);p.add_argument('--out',type=Path,required=True);p.add_argument('--check',action='store_true');a=p.parse_args()
    if a.check:check(a.out)
    else:run(a.task,a.seed,a.steps,a.epsilon,a.out)

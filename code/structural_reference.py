"""G9.1: independent structural reference, and common-support proposal audit."""
import argparse, copy, math, json, time, concurrent.futures as cf
from pathlib import Path
import torch
from torch.nn import functional as F
from diva.model import _inv_softplus, log_width_mass, normal_kl
from diva.multilayer import FLOOR
import binary_training as g, fused_cpu as o, coordinate_cache as cache, monte_carlo_gradients
ROOT=Path('/mnt/data/diva_g91_runs')
Base=g.AblationModel
class RefModel(Base):
    formulation='fixed'
    def costs(self,weighting='inclusion'):
        k=super().costs(weighting)
        if self.formulation=='current':return k
        sig=F.softplus(self.rate_rho)+FLOOR
        if self.formulation=='latent':s=normal_kl(self.rate_mu,sig,-.7,1.).sum()
        else:
            c=self.cuts(self.budget);lp=cache.prior_log_mass(self.budget)
            s=sum((lq.exp()*(lq-lp)).sum() for lq in [log_width_mass(c,a,b) for a,b in zip(self.rate_mu,sig)])
        return s,k[1],k[2]

@torch.no_grad()
def common(m,opt,dual,x,y,seed,t,apply,mode):
    n=len(y);bm=m.rate_mu.clone();br=m.rate_rho.clone();L=m.depth;scale=dual.multiplier*n;old=m.widths;pool=[];excluded=[];requirements=[]
    def risk_for(mu,rho,w):
        sig=(F.softplus(rho)+FLOOR).tolist();return 1-math.prod(1-.5*math.erfc((a-m.cuts_cache[d-1])/(b*math.sqrt(2))) for a,b,d in zip(mu.tolist(),sig,w))
    for f in [.25,.5,.75,1.]:
        ds=[max(1,round(w*f)) for w in old]
        for name,ix,broad in [('joint',range(L),False),('joint_broad',range(L),True)]+[(f'single_{i}',[i],False) for i in range(L)]:
            mu=bm.clone();rho=br.clone()
            for i in ix:
                d=ds[i];lo=_inv_softplus(-math.log1p(-.9)/d);hi=_inv_softplus(-math.log1p(-.9)/max(1,d-1));a=hi+.5 if d==1 else (lo+hi)/2;b=.15 if d==1 else max(.015,min(.3,(hi-lo)/3));mu[i]=a;rho[i]=_inv_softplus((max(b,.25) if broad else b)-FLOOR)
            name=f'{name}_{f}'
            m.rate_mu.copy_(mu);m.rate_rho.copy_(rho);req=m.required_all()
            if risk_for(mu,rho,req)>.01+1e-12:excluded.append(name);continue
            pool.append((name,mu,rho));requirements.append(req)
    m.rate_mu.copy_(bm);m.rate_rho.copy_(br)
    w=tuple(max(v) for v in zip(old,*requirements))
    # Evaluation on a disposable expanded realization; no mutation of trained weights/optimizer.
    a=copy.deepcopy(m);ao=a.optimizer();a.resize(ao,w)
    def ctx(s,B,S):
        ids=torch.randperm(n,generator=g.g3.generator(s))[:B];return x[ids],y[ids],a.draws(s+1,S),torch.rand((S,L),generator=g.g3.generator(s+2),dtype=bm.dtype)
    def ev(mu,rho,c):
        a.rate_mu.copy_(mu);a.rate_rho.copy_(rho);q=a.laws();xx,yy,weights,u=c
        ds=torch.stack([torch.searchsorted(v.cumsum(0),u[:,i].contiguous()).clamp_max(len(v)-1)+1 for i,v in enumerate(q)],1);z=a.logits(xx,ds,weights);loss=F.binary_cross_entropy_with_logits(z,yy.expand_as(z),reduction='none').mean(1)
        return loss,float(sum(a.costs())),[float((v*torch.arange(1,len(v)+1)).sum()) for v in q]
    c=ctx(seed+9110000+t,128,24);vals=[]
    for name,mu,rho in pool:
        loss,k,_=ev(mu,rho,c);vals.append((float(loss.mean())+k/scale,name,mu,rho))
    c=ctx(seed+9220000+t,512,64);b,bk,bew=ev(bm,br,c);rs=[]
    for kind in ['single','joint']:
        group=[v for v in vals if v[1].startswith(kind)]
        if not group:continue
        _,name,mu,rho=min(group,key=lambda v:v[0]);loss,k,ew=ev(mu,rho,c);d=b-loss+(bk-k)/scale
        rs.append(dict(name=name,loss=float(loss.mean()),kl=k,expected_widths=ew,gain=float(d.mean()),se=float(d.std()/math.sqrt(len(d))),mu=mu.tolist(),rho=rho.tolist(),evaluation_risk=risk_for(mu,rho,w)))
    win=max(rs,key=lambda r:r['gain']) if rs else None
    base_risk=risk_for(bm,br,w);accepted=bool(apply and win and base_risk<=.01+1e-12 and win['evaluation_risk']<=.01+1e-12 and win['gain']>max(.001,2*win['se']))
    if accepted:
        m.rate_mu.copy_(torch.tensor(win['mu'],dtype=bm.dtype));m.rate_rho.copy_(torch.tensor(win['rho'],dtype=br.dtype));opt.state.pop(m.rate_mu,None);opt.state.pop(m.rate_rho,None)
    unit=m.input_dim*w[0]+sum(v*z for v,z in zip(w,w[1:]))+w[-1]
    return dict(step=t,widths=old,evaluated_widths=w,dual=dual.multiplier,baseline_loss=float(b.mean()),baseline_kl=bk,baseline_expected_widths=bew,baseline_risk=base_risk,candidates=rs,accepted=accepted,winner=win['name'] if win else None,screen_candidates=len(pool),excluded=excluded,max_screen_risk=max([base_risk]+[risk_for(mu,rho,w) for _,mu,rho in pool]),proposal_work=(len(pool)*128*24+(1+len(rs))*512*64)*unit)

def run(job):
    form,seed,steps=job;torch.set_num_threads(1);o.install('fused');g.AblationModel=RefModel;RefModel.formulation=form;monte_carlo_gradients.install(g,8,8,True)
    if form=='common':g.proposal=common
    g.ROOT=ROOT/form;g.ROOT.mkdir(parents=True,exist_ok=True)
    f=g.ROOT/f'SpiralHard_{seed}_no_rb_{steps}.json'
    if f.exists():return
    start=time.perf_counter();g.run(('SpiralHard',seed,'400',steps,'after','no_rb'));d=json.loads(f.read_text());d.update(formulation=form,wall=time.perf_counter()-start);f.write_text(json.dumps(d,indent=2,allow_nan=False));print('DONE',job,flush=True)

def check():
    torch.set_num_threads(1);o.install('fused');out=[]
    for form in ['current','fixed','latent']:
        RefModel.formulation=form;m=RefModel(42,2,96);m.mode='scheduled';g.initialize(m,'scheduled');opt=m.optimizer();ks=[];gs=[]
        for w in [2,3,6,12,96]:
            opt=m.resize(opt,(w,)*3);k=m.costs()[0];grad=torch.cat(torch.autograd.grad(k,(m.rate_mu,m.rate_rho)));ks.append(float(k.detach()));gs.append(grad.tolist())
        if form!='current':assert max(ks)-min(ks)==0 and all(v==gs[0] for v in gs)
        out.append(dict(formulation=form,widths=[2,3,6,12,96],kl=ks,gradients=gs))
    # Common proposal checked with real model state, forced apply=False.
    RefModel.formulation='common';m=RefModel(42,2,96);m.mode='scheduled';g.initialize(m,'scheduled');opt=m.enforce(m.optimizer());x=torch.randn(256,2,dtype=torch.float64);y=(x[:,0]>0).double();before=[p.clone() for p in m.parameters()];p=common(m,opt,g.DualConstraint(),x,y,42,800,False,'400');assert p['max_screen_risk']<=.01 and all(torch.equal(a,b) for a,b in zip(before,m.parameters()));out.append(dict(common_rejected_no_mutation=True,proposal=p))
    ROOT.mkdir(exist_ok=True);(ROOT/'checks.json').write_text(json.dumps(out,indent=2));print('CHECKS PASS',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=4000);p.add_argument('--seeds',nargs='+',type=int,default=[42,123]);p.add_argument('--forms',nargs='+',default=['fixed','latent','common']);p.add_argument('--workers',type=int,default=4);a=p.parse_args();torch.set_num_threads(1);o.fused_noise(42,0,(2,2),24);check()
    # Processes inherit reference functions; each worker handles a single job to avoid monkeypatch leakage.
    with cf.ProcessPoolExecutor(max_workers=a.workers,mp_context=__import__('multiprocessing').get_context('spawn'),max_tasks_per_child=1) as ex:
        for f in cf.as_completed([ex.submit(run,(v,s,a.steps)) for s in a.seeds for v in a.forms]):f.result()

"""Pairwise common support screening; final joint confirmation, latent KL."""
import argparse, copy, math, json, time, concurrent.futures as cf
from pathlib import Path
from collections import defaultdict
import torch
from torch.nn import functional as F
from diva.model import _inv_softplus
from diva.multilayer import FLOOR
import structural_reference as r
from structural_reference import RefModel,g,o,monte_carlo_gradients
ROOT=Path('runs')
from risk_repair import repair, RepresentationInfeasible
AUDIT=True

@torch.no_grad()
def pairwise(m,opt,dual,x,y,seed,t,apply,mode):
    n=len(y);bm=m.rate_mu.clone();br=m.rate_rho.clone();L=m.depth;scale=dual.multiplier*n;old=m.widths
    def risk(mu,rho,w):
        sig=(F.softplus(rho)+FLOOR).tolist()
        return 1-math.prod(1-.5*math.erfc((a-m.cuts_cache[d-1])/(b*math.sqrt(2))) for a,b,d in zip(mu.tolist(),sig,w))
    def req(mu,rho):
        # Pure calculation: no modification of the base model.
        return tuple(next((i+1 for i,c in enumerate(m.cuts_cache) if c<=a+b*m.z),m.budget) for a,b in zip(mu.tolist(),(F.softplus(rho)+FLOOR).tolist()))
    groups=defaultdict(list);excluded=[]
    for f in [.25,.5,.75,1.]:
        ds=[max(1,round(w*f)) for w in old]
        for name,ix,broad in [('joint',range(L),False),('joint_broad',range(L),True)]+[(f'single_{i}',[i],False) for i in range(L)]:
            mu=bm.clone();rho=br.clone()
            for i in ix:
                d=ds[i];lo=_inv_softplus(-math.log1p(-.9)/d);hi=_inv_softplus(-math.log1p(-.9)/max(1,d-1));a=hi+.5 if d==1 else (lo+hi)/2;b=.15 if d==1 else max(.015,min(.3,(hi-lo)/3));mu[i]=a;rho[i]=_inv_softplus((max(b,.25) if broad else b)-FLOOR)
            name=f'{name}_{f}';w=tuple(max(a,b) for a,b in zip(old,req(mu,rho)))
            if max(risk(mu,rho,w),risk(bm,br,w))>.01+1e-12:
                rr=repair(mu.tolist(),(F.softplus(rho)+FLOOR).tolist(),m.cuts_cache,w)
                if rr.status=='infeasible':excluded.append(name);continue
                rb=repair(bm.tolist(),(F.softplus(br)+FLOOR).tolist(),m.cuts_cache,rr.widths)
                if rb.status=='infeasible':excluded.append(name);continue
                w=rb.widths
                assert max(risk(mu,rho,w),risk(bm,br,w))<=.01+1e-12
            groups[w].append((name,mu,rho))
    def realization(w):
        a=copy.deepcopy(m);a.resize(a.optimizer(),w);return a
    def ctx(a,s,B,S):
        ids=torch.randperm(n,generator=g.g3.generator(s))[:B];return x[ids],y[ids],a.draws(s+1,S),torch.rand((S,L),generator=g.g3.generator(s+2),dtype=bm.dtype)
    def ev(a,mu,rho,c):
        a.rate_mu.copy_(mu);a.rate_rho.copy_(rho);q=a.laws();xx,yy,weights,u=c
        ds=torch.stack([torch.searchsorted(v.cumsum(0),u[:,i].contiguous()).clamp_max(len(v)-1)+1 for i,v in enumerate(q)],1);z=a.logits(xx,ds,weights);loss=F.binary_cross_entropy_with_logits(z,yy.expand_as(z),reduction='none').mean(1)
        return loss,float(sum(a.costs())),[float((v*torch.arange(1,len(v)+1)).sum()) for v in q]
    def unit(w):return m.input_dim*w[0]+sum(a*b for a,b in zip(w,w[1:]))+w[-1]
    # Candidate-only ranking: baseline cancels on common support.
    start=time.perf_counter();globalw=tuple(max(v) for v in zip(old,*groups.keys()));full=realization(globalw)
    sid=seed+9110000+t;ids=torch.randperm(n,generator=g.g3.generator(sid))[:128];xx,yy=x[ids],y[ids];u=torch.rand((24,L),generator=g.g3.generator(sid+2),dtype=bm.dtype);S=len(u);B=len(yy)
    work=0;rows=[];screen=[];maxrisk=risk(bm,br,old);fw=None
    def losses(a,ds,weights):
        z=a.logits(xx,ds,weights);return F.binary_cross_entropy_with_logits(z,yy.expand_as(z),reduction='none').mean(1)
    def global_weights():
        nonlocal fw
        if fw is None:fw=full.draws(sid+1,S)
        return fw
    for w,pool in groups.items():
        a=realization(w);weights=a.draws(sid+1,S)
        for name,mu,rho in pool:
            full.rate_mu.copy_(mu);full.rate_rho.copy_(rho);q=full.laws();kl=float(sum(full.costs()))/scale
            ds=torch.stack([torch.searchsorted(v.cumsum(0),u[:,i].contiguous()).clamp_max(len(v)-1)+1 for i,v in enumerate(q)],1)
            mask=(ds>torch.tensor(w)).any(1);known=~mask
            local=losses(a,ds[known],[v[known] for v in weights]) if bool(known.any()) else torch.empty(0,dtype=bm.dtype)
            work+=B*int(known.sum())*unit(w);low=float(local.sum())/S+kl
            rr=max(risk(mu,rho,w),risk(bm,br,w));maxrisk=max(maxrisk,rr)
            rows.append(dict(name=name,mu=mu,rho=rho,w=w,ds=ds,mask=mask,kl=kl,low=low,score=low if not bool(mask.any()) else None,index=len(rows),risk=rr))
    localwork=work;finalists=[];ranks=[];eps=1e-10
    for kind in ['single','joint']:
        cand=[r for r in rows if r['name'].startswith(kind)];best=None;resolved=pruned=0
        for r in sorted(cand,key=lambda r:(r['low'],r['index'])):
            if best is not None and r['low']>best['score']+eps:
                pruned+=int(r['score'] is None);continue
            if r['score'] is None:
                mask=r['mask'];ls=losses(full,r['ds'][mask],[v[mask] for v in global_weights()]);r['score']=r['low']+float(ls.sum())/S;work+=B*int(mask.sum())*unit(globalw);resolved+=1
            if best is None or (r['score'],r['index'])<(best['score'],best['index']):best=r
        if best is not None:
            finalists.append((-best['score'],best['name'],best['mu'],best['rho'],best['w']));ranks.append(dict(kind=kind,selected=best['name'],resolved=resolved,pruned_overflow=pruned))
    screenwork=work;screen_seconds=time.perf_counter()-start;ast=time.perf_counter()
    # Exhaustive audit does not influence training decisions.
    if AUDIT:
        for r in rows:
            r['reference']=float(losses(full,r['ds'],global_weights()).mean())+r['kl'];assert r['reference']+eps>=r['low']
            if r['score'] is not None:assert abs(r['score']-r['reference'])<=eps
            screen.append(dict(name=r['name'],widths=r['w'],risk=r['risk'],overflow=int(r['mask'].sum()),low=r['low'],score=r['score'],reference=r['reference']))
        for rank in ranks:
            cand=[r for r in rows if r['name'].startswith(rank['kind'])];ref=min(cand,key=lambda r:(r['reference'],r['index']));selected=next(r for r in cand if r['name']==rank['selected']);regret=selected['reference']-ref['reference'];assert regret<=eps;rank.update(reference=ref['name'],exact_name=ref['name']==rank['selected'],regret=regret)
    else:
        screen=[dict(name=r['name'],widths=r['w'],risk=r['risk'],overflow=int(r['mask'].sum()),low=r['low'],score=r['score']) for r in rows]
    audit_seconds=time.perf_counter()-ast;vals=rows
    w=tuple(max(v) for v in zip(old,*(v[4] for v in finalists)))
    a=realization(w);c=ctx(a,seed+9220000+t,512,64);b,bk,bew=ev(a,bm,br,c);rs=[]
    work+=(1+len(finalists))*min(n,512)*64*unit(w)
    for _,name,mu,rho,sw in finalists:
        loss,k,ew=ev(a,mu,rho,c);d=b-loss+(bk-k)/scale
        rs.append(dict(name=name,loss=float(loss.mean()),kl=k,expected_widths=ew,gain=float(d.mean()),se=float(d.std()/math.sqrt(len(d))),mu=mu.tolist(),rho=rho.tolist(),evaluation_risk=risk(mu,rho,w),screen_widths=sw))
    win=max(rs,key=lambda v:v['gain']) if rs else None;base_risk=risk(bm,br,w)
    accepted=bool(apply and win and base_risk<=.01+1e-12 and win['evaluation_risk']<=.01+1e-12 and win['gain']>max(.001,2*win['se']))
    if accepted:
        m.rate_mu.copy_(torch.tensor(win['mu'],dtype=bm.dtype));m.rate_rho.copy_(torch.tensor(win['rho'],dtype=br.dtype));opt.state.pop(m.rate_mu,None);opt.state.pop(m.rate_rho,None)
    globalw=tuple(max(v) for v in zip(old,*groups.keys()))
    # Counterfactual screening work if same candidate pool was evaluated on global support.
    globalwork=(len(vals)*min(n,128)*24+(1+len(finalists))*min(n,512)*64)*unit(globalw)
    return dict(step=t,widths=old,evaluated_widths=w,global_widths=globalw,dual=dual.multiplier,baseline_loss=float(b.mean()),baseline_kl=bk,baseline_expected_widths=bew,baseline_risk=base_risk,candidates=rs,accepted=accepted,winner=win['name'] if win else None,screen_candidates=len(vals),excluded=excluded,max_screen_risk=maxrisk,screen_groups=len(groups),screen=screen,ranks=ranks,screen_work=screenwork,local_work=localwork,global_screen_work=len(rows)*B*S*unit(globalw),pairwise_screen_work=sum((1+len(pool))*B*S*unit(w) for w,pool in groups.items()),screen_seconds=screen_seconds,audit_seconds=audit_seconds,proposal_work=work,global_proxy_same_pool=globalwork)

def run(job):
    global AUDIT;seed,steps,audit,target=job;AUDIT=audit;torch.set_num_threads(1);o.install('fused');g.AblationModel=RefModel;RefModel.formulation='latent';counters=monte_carlo_gradients.install(g,8,8,True);g.proposal=pairwise;g.ROOT=ROOT/f'epsilon_{target:.17g}'/('pairwise' if AUDIT else 'no_audit');g.ROOT.mkdir(parents=True,exist_ok=True)
    f=g.ROOT/f'SpiralHard_{seed}_no_rb_{steps}.json'
    if f.exists():raise FileExistsError(f)
    start=time.perf_counter()
    try:g.run(('SpiralHard',seed,'400',steps,'after','no_rb',target))
    except RepresentationInfeasible as e:
        f.with_name(f.stem+'_failure.json').write_text(json.dumps(dict(seed=seed,steps=steps,status='representation_infeasible',predictive_constraint=target,error=str(e))))
        raise
    d=json.loads(f.read_text());d.update(formulation='latent_certified_risk_repair_constraint',mc_counters=counters,wall=time.perf_counter()-start);f.write_text(json.dumps(d,indent=2,allow_nan=False));print('DONE',job,flush=True)

def check():
    torch.set_num_threads(1);o.install('fused');RefModel.formulation='latent';m=RefModel(42,2,96);m.mode='scheduled';g.initialize(m,'scheduled');opt=m.enforce(m.optimizer());x=torch.randn(256,2,generator=torch.Generator().manual_seed(17),dtype=torch.float64);y=(x[:,0]>0).double();before=[p.clone() for p in m.parameters()];arc=[v.clone() for pair in m.retired for v in pair];p=pairwise(m,opt,g.DualConstraint(),x,y,42,800,False,'400');assert p['max_screen_risk']<=.01 and all(torch.equal(a,b) for a,b in zip(before,m.parameters()));assert all(torch.equal(a,b) for a,b in zip(arc,[v for pair in m.retired for v in pair]));assert all(c['evaluation_risk']<=.01 for c in p['candidates']);ROOT.mkdir(exist_ok=True);(ROOT/'checks.json').write_text(json.dumps(p,indent=2));print('CHECK PASS',p['screen_groups'],p['proposal_work'],p['global_proxy_same_pool'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=8000);p.add_argument('--seeds',nargs='+',type=int,default=[42,123]);p.add_argument('--workers',type=int,default=2);p.add_argument('--no-audit',action='store_true');p.add_argument('--target',type=float,default=.15);a=p.parse_args();g.DualConstraint(target=a.target);check()
    with cf.ProcessPoolExecutor(max_workers=a.workers,mp_context=__import__('multiprocessing').get_context('spawn'),max_tasks_per_child=1) as ex:
        for f in cf.as_completed([ex.submit(run,(s,a.steps,not a.no_audit,a.target)) for s in a.seeds]):f.result()

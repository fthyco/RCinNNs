"""S4 exact-profile toy reference + neural multistart reference."""
import argparse
import concurrent.futures as cf
import heapq
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri, logsumexp
import torch
import joint_optimality as j
from candidate_reoptimization import init, propose
from objective_switch import endpoint
from predictive_evaluation import evaluate, snap
from diva.model import _inv_softplus
from diva.multilayer import generator
from synthetic_data import data

SEEDS=(42,123,456,789,1000)
C=_inv_softplus(math.log(10))
D=C+.7
P0=float(ndtr(D))

def instance(seed,corr,signal):
    rng=np.random.default_rng(seed)
    n=48
    x=rng.standard_normal((n,2))
    x[:,1]=corr*x[:,0]+math.sqrt(1-corr*corr)*x[:,1]
    v=.5
    y=x@np.array([1.,signal])+math.sqrt(v)*rng.standard_normal(n)
    return x,y,v

def stats(x,y,v):
    G=x.T@x/v
    h=x.T@y/v
    return (1+G[0,0],1+G[1,1],G[0,1],h[0],h[1],
            float(y@y/v)+len(y)*math.log(2*math.pi*v))

def fit_profile(p,s):
    a,b,g,h1,h2,const=s
    m1=(h1-p*g*h2/b)/(a-p*g*g/b)
    m2=(h2-g*m1)/b
    return .5*(const-h1*m1-p*h2*m2+math.log(a)+p*math.log(b))

def latent_profile(p):
    if not 0<p<1:
        return math.inf,None,None
    z=float(ndtri(p))
    A=1+z*z
    B=D*z
    root=math.sqrt(B*B+4*A)
    sig=(B+root)/(2*A) if B>=0 else 2/(root-B)
    mu=C-z*sig
    return .5*((mu+.7)**2+sig*sig-1-2*math.log(sig)),mu,sig

def cert(s,tol=1e-5,limit=200000):
    def obj(p):
        return fit_profile(p,s)+latent_profile(p)[0]
    def bound(l,r):
        # F concave => minimum of its chord is at an endpoint.
        p=min(r,max(l,P0))
        return min(fit_profile(l,s),fit_profile(r,s))+latent_profile(p)[0]
    best_p=P0
    ub=obj(best_p)
    queue=[(bound(0.,1.),0.,1.)]
    splits=0
    while queue and ub-queue[0][0]>tol and splits<limit:
        lb,l,r=heapq.heappop(queue)
        if lb>=ub:
            continue
        m=(l+r)/2
        if not l<m<r:
            heapq.heappush(queue,(lb,l,r))
            break
        u=obj(m)
        if u<ub:
            ub,best_p=u,m
        for a,b in ((l,m),(m,r)):
            low=bound(a,b)
            if low<ub:
                heapq.heappush(queue,(low,a,b))
        splits+=1
    lb=min(ub,queue[0][0]) if queue else ub
    grid=np.linspace(1e-6,1-1e-6,1001)
    assert min(obj(float(p)) for p in grid)>=lb-1e-8
    k,mu,sig=latent_profile(best_p)
    return dict(lower=float(lb),upper=float(ub),gap=float(ub-lb),p=float(best_p),
                mu=mu,sigma=sig,splits=splits,converged=bool(ub-lb<=tol))

def evidence(x,y,v):
    logs=[]
    for k in (1,2):
        A=np.eye(k)+x[:,:k].T@x[:,:k]/v
        h=x[:,:k].T@y/v
        logev=-.5*(len(y)*math.log(2*math.pi*v)+y@y/v+
                   np.linalg.slogdet(A)[1]-h@np.linalg.solve(A,h))
        logs.append(logev+math.log(P0 if k==2 else 1-P0))
    logz=float(logsumexp(logs))
    return -logz,float(math.exp(logs[1]-logz))

def direct(s,mu0,sig0,steps):
    a,b,g,h1,h2,const=s
    t=torch.tensor([mu0,math.log(sig0),0.,0.,math.log(.7),math.log(.7)],
                   dtype=torch.float64,requires_grad=True)
    opt=torch.optim.Adam([t],lr=.025)
    def objective():
        mu,ls,m1,m2,l1,l2=t.unbind()
        sig=ls.exp()
        p=torch.special.ndtr((C-mu)/sig)
        # Full expected NLL plus inclusion-weighted normal KL.
        fit=.5*(const-2*h1*m1-2*p*h2*m2+(a-1)*(m1*m1+(2*l1).exp())+
                p*(2*g*m1*m2+(b-1)*(m2*m2+(2*l2).exp())))
        kl=.5*((mu+.7)**2+sig*sig-1-2*ls+
                 m1*m1+(2*l1).exp()-1-2*l1+
                 p*(m2*m2+(2*l2).exp()-1-2*l2))
        return fit+kl,p
    for _ in range(steps):
        opt.zero_grad()
        v,p=objective()
        v.backward()
        assert torch.isfinite(v) and torch.isfinite(t.grad).all()
        opt.step()
    opt.zero_grad()
    v,p=objective()
    v.backward()
    return dict(objective=float(v.detach()),p=float(p.detach()),
                gradient_norm=float(t.grad.norm()),parameters=t.detach().tolist())

def toy(job):
    seed,corr,signal,steps=job
    torch.set_num_threads(1)
    x,y,v=instance(seed,corr,signal)
    s=stats(x,y,v)
    ref=cert(s)
    exact,ptrue=evidence(x,y,v)
    assert exact<=ref["upper"]+1e-8
    rows=[]
    for name,mu,sig in (("prior",-.7,1.),("narrow",C+2,.3),("wide",C-2,.3)):
        r=direct(s,mu,sig,steps)
        r.update(start=name,gap_lower=max(0.,r["objective"]-ref["upper"]),
                 gap_upper=r["objective"]-ref["lower"])
        assert r["gap_upper"]>=-1e-7
        rows.append(r)
    return dict(seed=seed,correlation=corr,signal=signal,reference=ref,
                negative_log_evidence=exact,exact_p=ptrue,
                approximation_gap_interval=[ref["lower"]-exact,ref["upper"]-exact],
                trajectories=rows)

def neural(job):
    seed,w,steps,out=job
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    t0=time.perf_counter()
    trace=[]
    work=checks=0
    max_risk=0.
    try:
        m,opt=init(seed)
        m,opt=propose(m,opt,(w,)*m.depth,seed)
        tr,va,_,hashes=data("SpiralHard",seed)
        x,y=tr
        n=len(y)
        initial=snap(m,opt,"DIVA-current")
        for t in range(1,steps+1):
            m.risk_step=t
            if t%20==0:
                opt=m.resize(opt,m.safe_target(m.required_all()))
            ids=torch.randperm(n,generator=generator(seed+300000+t))[:32]
            work+=8*len(ids)*j.connections(m)
            j.step(m,opt,x[ids],y[ids],n,8000000+seed+t)
            opt=m.enforce(opt)
            risk=m.risk()
            checks+=1
            max_risk=max(max_risk,risk)
            assert risk<=j.DELTA+1e-12
            if t%400==0 or t==steps:
                val=evaluate(m,va,919191+seed,"DIVA-current",128)
                ss=snap(m,opt,"DIVA-current")
                trace.append(dict(step=t,validation=val,risk=risk,**ss))
                j.atomic_json(out/"partial.json",dict(trace=trace,work=work,risk_checks=checks))
                print("S4B",seed,w,t,val["nll"],m.widths,flush=True)
        fin=endpoint(m,opt,tr,va,seed,steps)
        estimates=[n*evaluate(m,tr,777000+seed+10000*k,"DIVA-current",256)["conditional_nll"]+
                   fin["joint_kl"] for k in range(4)]
        result=dict(seed=seed,start_width=w,steps=steps,initial=initial,final=fin,
                    hashes=hashes,trace=trace,objective_replicates=estimates,
                    objective_mean=float(np.mean(estimates)),
                    objective_mc_se=float(np.std(estimates,ddof=1)/2),
                    forward_proxy=work,backward_proxy=work,risk_checks=checks,
                    max_risk=max_risk,risk_violations=0,test_scored=False,
                    wall_seconds=time.perf_counter()-t0)
        j.atomic_json(out/"result.json",result)
        (out/"partial.json").unlink(missing_ok=True)
        return dict(seed=seed,start_width=w,status="completed",objective=fin["common_objective"],
                    objective_mean=result["objective_mean"],objective_mc_se=result["objective_mc_se"],
                    nll=fin["validation"]["nll"],accuracy=fin["validation"]["accuracy"],
                    kl=fin["joint_kl"],physical=fin["physical_connections"],
                    expected=fin["expected_connections"],forward_proxy=work,backward_proxy=work)
    except Exception as exc:
        j.atomic_json(out/"failure.json",dict(seed=seed,start_width=w,error=repr(exc),
                     trace=trace,work=work,risk_checks=checks))
        return dict(seed=seed,start_width=w,status="failed",error=repr(exc),forward_proxy=work)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=["toy","neural"],required=True)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    p.add_argument("--steps",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    if a.phase=="toy":
        jobs=[(s,c,k,a.steps) for s in a.seeds for c in (0.,.85,.995) for k in (0.,2.)]
        fn=toy
    else:
        jobs=[(s,w,a.steps,a.out/f"seed-{s}-width-{w}") for s in a.seeds for w in (8,16,24)]
        fn=neural
    rows=[]
    with cf.ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context("spawn")) as ex:
        fs={ex.submit(fn,job):job for job in jobs}
        for f in cf.as_completed(fs):
            try:
                rows.append(f.result())
            except Exception as exc:
                job=fs[f]
                rows.append(dict(seed=job[0],status="failed",job=str(job),error=repr(exc)))
            j.atomic_json(a.out/"summary.json",dict(phase=a.phase,workers=a.workers,
                         registered=len(jobs),rows=rows))
    if any(r.get("status")=="failed" for r in rows):
        raise SystemExit(1)

if __name__=="__main__":
    main()

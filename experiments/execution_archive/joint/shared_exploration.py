"""S2: shared-weight, target-free exploration with terminal pure ELBO."""
import argparse
import concurrent.futures as cf
import math
import multiprocessing as mp
import time
from pathlib import Path

import joint_optimality as j
import torch
from torch.nn import functional as F
from candidate_reoptimization import init
from objective_switch import clone_state, endpoint
from predictive_evaluation import evaluate, snap
from synthetic_data import data
from diva.multilayer import generator

MODES=("s2","no-exposure","no-search")
SEEDS=(42,123,456,789,1000)

def schedule(t):
    # Registered absolute schedule, independent of loss or predictive target.
    # Stable's progressive frontier, then a deterministic release.
    envelope=min(24,2+2*(t//200))
    decay=max(0.,min(1.,(7200-t)/2400))
    frontier=1+math.ceil((envelope-1)*decay)
    return frontier,.1*decay

def allocation(m,t):
    frontier,alpha=schedule(t)
    req=m.required_all()
    target=[]
    for w,r in zip(m.widths,req):
        need=max(r,frontier,min(m.budget,r+(2 if alpha>0 else 0)))
        need=min(m.budget,need)
        if need>w:
            need=min(need,w+max(2,math.ceil(.25*w)))
        else:
            need=max(need,w-2)
        target.append(max(r,need))
    return m.safe_target(tuple(target))

def exposure(m,x,y,seed):
    # Width law is not sampled and does not receive this gradient.
    d=torch.tensor(m.widths,dtype=torch.long).expand(4,-1)
    z=m.logits(x,d,m.draws(seed+981231,4))
    return j.loss_fn(z,y).mean()

def step(m,opt,x,y,n,seed,alpha):
    opt.zero_grad(set_to_none=True)
    obj,fit,kl=j.objective(m,x,y,n,seed,1.0)
    aux=None
    if alpha>0:
        a=exposure(m,x,y,seed)
        obj=obj+n*alpha*(a-a.detach())
        aux=float(a.detach())
    obj.backward()
    if not torch.isfinite(obj) or any(p.grad is None or not torch.isfinite(p.grad).all()
                                    for p in m.parameters()):
        raise FloatingPointError("nonfinite S2 objective or gradient")
    opt.step()
    return float(fit.detach()),float(kl.detach()),aux

def checks():
    m,o=init(42)
    x=torch.randn(32,2,dtype=torch.float64,generator=generator(17))
    y=(x[:,0]>0).double()
    a=exposure(m,x,y,123)
    assert all(g is None for g in torch.autograd.grad(a,(m.rate_mu,m.rate_rho),allow_unused=True))
    assert all(0<=schedule(t)[1]<=.1 and 1<=schedule(t)[0]<=24 for t in range(1,8001))
    assert schedule(7200)==(1,0.) and schedule(8000)==(1,0.)
    p,po=clone_state(m,o)
    j.step(p,po,x,y,7200,123)
    step(m,o,x,y,7200,123,0.)
    assert all(torch.equal(a,b) for a,b in zip(m.parameters(),p.parameters()))
    # With exploration active, the structural update is still identical
    # for this step from the same model and optimizer state.
    p,po=clone_state(m,o)
    step(p,po,x,y,7200,321,0.)
    step(m,o,x,y,7200,321,.1)
    assert torch.equal(m.rate_mu,p.rate_mu) and torch.equal(m.rate_rho,p.rate_rho)
    assert any(not torch.equal(a,b) for a,b in zip(m.mu,p.mu))
    assert m.risk()<=j.DELTA+1e-12
    print("S2 checks passed: exposure is weight-only; alpha=0 parity; finite schedule",flush=True)

def run_seed(job):
    seed,mode,steps,out,audit=job
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    t0=time.perf_counter()
    trace=[]
    proposals=[]
    events=[]
    main_work=aux_work=proposal_work=0
    count=0
    max_risk=0.
    peak=0
    connection_steps=0
    aux_updates=0
    try:
        m,opt=init(seed)
        j.screening.AUDIT=audit
        tr,va,_,hashes=data("SpiralHard",seed)
        x,y=tr
        n=len(y)
        scale=j.UnitScale()

        def check():
            nonlocal count,max_risk,peak
            r=m.risk()
            count+=1
            max_risk=max(max_risk,r)
            peak=max(peak,j.connections(m))
            assert r<=j.DELTA+1e-12, (seed,mode,r)
            return r

        check()
        for t in range(1,steps+1):
            m.risk_step=t
            frontier,weight=schedule(t)
            if mode=="no-exposure":
                weight=0.
            if t%20==0:
                old=m.widths
                opt=m.resize(opt,allocation(m,t))
                check()
                if old!=m.widths:
                    events.append(dict(step=t,kind="allocation",old=old,new=m.widths))
            ids=torch.randperm(n,generator=generator(seed+300000+t))[:32]
            unit=len(ids)*j.connections(m)
            connection_steps+=j.connections(m)
            main_work+=8*unit
            aux_work+=4*unit if weight>0 else 0
            aux_updates+=int(weight>0)
            fit,kl,aux=step(m,opt,x[ids],y[ids],n,8000000+seed+t,weight)
            old=m.widths
            opt=m.enforce(opt)
            check()
            if old!=m.widths:
                events.append(dict(step=t,kind="risk_repair",old=old,new=m.widths))
            if mode!="no-search" and t>=800 and t%400==0:
                # Reuse stable's tested candidate scorer; no predictive
                # threshold or multiplier adaptation, all scores use J/N.
                p=j.screening.pairwise(m,opt,scale,x,y,seed,t,t<steps,"400")
                proposals.append(p)
                proposal_work+=p["proposal_work"]
                old=m.widths
                if p["accepted"]:
                    opt=m.resize(opt,tuple(p["evaluated_widths"]))
                opt=m.enforce(opt)
                check()
                if old!=m.widths:
                    events.append(dict(step=t,kind="proposal",old=old,new=m.widths))
            if t%400==0 or t==steps:
                v=evaluate(m,va,919191+seed,"DIVA-current",128)
                s=snap(m,opt,"DIVA-current")
                trace.append(dict(step=t,validation=v,train_batch_nll=fit,
                    train_batch_kl=kl,exposure_batch_nll=aux,exposure_weight=weight,
                    frontier=frontier,risk=m.risk(),main_proxy=main_work,
                    auxiliary_proxy=aux_work,proposal_proxy=proposal_work,**s))
                j.atomic_json(out/"partial.json",dict(seed=seed,mode=mode,
                    trace=trace,proposals=proposals,events=events))
                print("S2",mode,seed,t,"NLL",v["nll"],"widths",m.widths,
                      "accepted",sum(p["accepted"] for p in proposals),flush=True)
        final=endpoint(m,opt,tr,va,seed,steps)
        result=dict(seed=seed,mode=mode,steps=steps,hashes=hashes,final=final,
            trace=trace,proposals=proposals,events=events,main_forward_proxy=main_work,
            auxiliary_forward_proxy=aux_work,proposal_forward_proxy=proposal_work,
            training_backward_proxy=main_work+aux_work,
            total_forward_proxy=main_work+aux_work+proposal_work,
            aux_updates=aux_updates,accepted=sum(p["accepted"] for p in proposals),
            risk_checks=count,risk_violations=0,max_risk=max_risk,
            peak_connections=peak,mean_training_connections=connection_steps/steps,
            predictive_target=None,likelihood_multiplier=1.,test_scored=False,
            screening_audit=audit,wall_seconds=time.perf_counter()-t0,
            torch_version=str(torch.__version__))
        j.atomic_json(out/"result.json",result)
        (out/"partial.json").unlink(missing_ok=True)
        return dict(seed=seed,mode=mode,status="completed",nll=final["validation"]["nll"],
            accuracy=final["validation"]["accuracy"],joint_objective=final["common_objective"],
            joint_kl=final["joint_kl"],physical_connections=final["physical_connections"],
            expected_connections=final["expected_connections"],accepted=result["accepted"],
            total_forward_proxy=result["total_forward_proxy"],
            training_backward_proxy=result["training_backward_proxy"],risk_checks=count)
    except Exception as exc:
        j.atomic_json(out/"failure.json",dict(seed=seed,mode=mode,error=repr(exc),
            trace=trace,proposals=proposals,events=events,accounting_complete=False,
            main_proxy=main_work,auxiliary_proxy=aux_work,proposal_proxy=proposal_work))
        return dict(seed=seed,mode=mode,status="failed",error=repr(exc))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    p.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    p.add_argument("--steps",type=int,default=8000)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--audit",action="store_true")
    p.add_argument("--check",action="store_true")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.check:
        checks()
        return
    if a.out is None or min(a.steps,a.workers)<1 or len(set(a.seeds))!=len(a.seeds) or len(set(a.modes))!=len(a.modes):
        p.error("output directory, positive budgets, unique seeds and modes required")
    a.out.mkdir(parents=True,exist_ok=False)
    jobs=[(s,m,a.steps,a.out/f"{m}-{s}",a.audit) for s in a.seeds for m in a.modes]
    rows=[]
    with cf.ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context("spawn")) as ex:
        futures={ex.submit(run_seed,z):(z[0],z[1]) for z in jobs}
        for f in cf.as_completed(futures):
            try:
                rows.append(f.result())
            except Exception as exc:
                s,m=futures[f]
                rows.append(dict(seed=s,mode=m,status="failed",error=repr(exc)))
            rows.sort(key=lambda v:(v["mode"],v["seed"]))
            j.atomic_json(a.out/"summary.json",dict(workers=a.workers,registered=len(jobs),rows=rows))
    if any(r["status"]!="completed" for r in rows):
        raise SystemExit(1)

if __name__=="__main__":
    main()

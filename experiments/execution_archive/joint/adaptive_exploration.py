"""S3: objective-progress-triggered shared exploration."""
import argparse
import concurrent.futures as cf
import math
import multiprocessing as mp
import time
from pathlib import Path

import joint_optimality as j
import torch
from candidate_reoptimization import init, scores
from objective_switch import endpoint
from predictive_evaluation import evaluate, snap
from shared_exploration import step, run_seed as s2_run
from synthetic_data import data
from diva.multilayer import generator

SEEDS=(42,123,456,789,1000)
MODES=("s2","adaptive-frontier","adaptive-search")

def progress(previous,current):
    d=previous-current
    gain=float(d.mean())
    se=float(d.std(unbiased=True)/math.sqrt(len(d)))
    return gain,se,gain<=2*se

def next_frontier(frontier,stalled,accepted,occupancy):
    if accepted:
        return frontier
    if stalled or occupancy>=.75:
        return min(24,frontier+max(2,math.ceil(.25*frontier)))
    return frontier

def expected(m):
    return [float((q.detach()*torch.arange(1,len(q)+1,dtype=q.dtype)).sum())
            for q in m.laws()]

def exposure_weight(m,frontier):
    if frontier<=1:
        return 0.
    slack=max(1-e/w for e,w in zip(expected(m),m.widths))
    return .1*min(1.,max(0.,2*slack))

def allocation(m,frontier):
    req=m.required_all()
    target=[]
    for w,r in zip(m.widths,req):
        need=min(m.budget,max(r,frontier,r+(2 if frontier>1 else 0)))
        if need>w:
            need=min(need,w+max(2,math.ceil(.25*w)))
        else:
            need=max(need,w-2)
        target.append(max(r,need))
    return m.safe_target(tuple(target))

def checks():
    a=torch.tensor([.5,.6,.7],dtype=torch.float64)
    assert progress(a,a)[2]
    assert not progress(a,a-.01)[2]
    assert next_frontier(8,True,False,.1)==10
    assert next_frontier(24,True,False,.1)==24
    assert next_frontier(8,True,True,.1)==8
    m,o=init(42)
    assert exposure_weight(m,1)==0.
    assert 0<=exposure_weight(m,8)<=.1
    for f in (1,8,24):
        o=m.resize(o,allocation(m,f))
        assert m.risk()<=j.DELTA+1e-12
    print("S3 decision and allocation checks passed",flush=True)

def run_seed(job):
    seed,mode,steps,out=job
    if mode=="s2":
        return s2_run((seed,mode,steps,out,False))
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    trace=[]
    proposals=[]
    decisions=[]
    events=[]
    work=auxwork=probe_work=proposal_work=0
    checks_count=aux_updates=peak=0
    max_risk=0.
    try:
        m,opt=init(seed)
        j.screening.AUDIT=False
        tr,va,_,hashes=data("SpiralHard",seed)
        x,y=tr
        n=len(y)
        scale=j.UnitScale()
        frontier=8
        # Fixed common-random-number probe, used ONLY for progress control.
        ids_probe=torch.randperm(n,generator=generator(seed+190000))[:min(n,512)]
        def probe():
            return scores(m,tr,ids_probe,seed+191000,32)
        prev,pw=probe()
        probe_work+=pw
        accepted_last=False
        alpha=exposure_weight(m,frontier)
        release=max(1,steps-800)
        def risk_check():
            nonlocal checks_count,max_risk,peak
            r=m.risk()
            checks_count+=1
            max_risk=max(max_risk,r)
            peak=max(peak,j.connections(m))
            assert r<=j.DELTA+1e-12
        risk_check()
        for t in range(1,steps+1):
            m.risk_step=t
            if t>release:
                frontier=1
                alpha=0.
            if t%20==0:
                old=m.widths
                opt=m.resize(opt,allocation(m,frontier))
                risk_check()
                if old!=m.widths:
                    events.append(dict(step=t,kind="allocation",old=old,new=m.widths))
                if t<=release:
                    alpha=exposure_weight(m,frontier)
            ids=torch.randperm(n,generator=generator(seed+300000+t))[:32]
            unit=len(ids)*j.connections(m)
            work+=8*unit
            auxwork+=4*unit if alpha>0 else 0
            aux_updates+=int(alpha>0)
            fit,kl,aux=step(m,opt,x[ids],y[ids],n,8000000+seed+t,alpha)
            opt=m.enforce(opt)
            risk_check()
            if t%400==0 or t==steps:
                cur,pw=probe()
                probe_work+=pw
                gain,se,stall=progress(prev,cur)
                prev=cur
                occupancy=max(e/w for e,w in zip(expected(m),m.widths))
                # Sparse arm searches when progress stalls, a previous search
                # accepted a move, or a nearly filled support signals capacity
                # pressure. First scheduled search and terminal diagnostic retained.
                search=t>=800 and (mode=="adaptive-frontier" or stall or
                                    accepted_last or occupancy>=.75 or t in (800,steps))
                accepted=False
                if search:
                    p=j.screening.pairwise(m,opt,scale,x,y,seed,t,t<steps,"400")
                    proposals.append(p)
                    proposal_work+=p["proposal_work"]
                    accepted=bool(p["accepted"])
                    if accepted:
                        opt=m.resize(opt,tuple(p["evaluated_widths"]))
                    opt=m.enforce(opt)
                    risk_check()
                # When a proposal changes the state, reset the probe baseline
                # to that committed state, rather than mixing proposal gain
                # with subsequent optimizer progress.
                if accepted:
                    prev,pw=probe()
                    probe_work+=pw
                before=frontier
                if t<release:
                    frontier=next_frontier(frontier,stall,accepted,occupancy)
                    alpha=exposure_weight(m,frontier)
                else:
                    frontier=1
                    alpha=0.
                accepted_last=accepted
                decisions.append(dict(step=t,gain=gain,paired_mc_se=se,
                    stalled=stall,occupancy=occupancy,frontier_before=before,
                    frontier_after=frontier,exposure_weight_next=alpha,
                    searched=search,accepted=accepted))
                val=evaluate(m,va,919191+seed,"DIVA-current",128)
                ss=snap(m,opt,"DIVA-current")
                trace.append(dict(step=t,validation=val,train_batch_nll=fit,
                    train_batch_kl=kl,exposure_batch_nll=aux,
                    risk=m.risk(),**ss))
                j.atomic_json(out/"partial.json",dict(seed=seed,mode=mode,
                    trace=trace,decisions=decisions,proposals=proposals,events=events,
                    main_proxy=work,aux_proxy=auxwork,probe_proxy=probe_work,
                    proposal_proxy=proposal_work))
                print("S3",mode,seed,t,"NLL",val["nll"],"frontier",frontier,
                      "search",search,"accepted",accepted,flush=True)
        final=endpoint(m,opt,tr,va,seed,steps)
        result=dict(seed=seed,mode=mode,steps=steps,hashes=hashes,final=final,
            trace=trace,decisions=decisions,proposals=proposals,events=events,
            main_forward_proxy=work,auxiliary_forward_proxy=auxwork,
            probe_forward_proxy=probe_work,proposal_forward_proxy=proposal_work,
            total_forward_proxy=work+auxwork+probe_work+proposal_work,
            training_backward_proxy=work+auxwork,aux_updates=aux_updates,
            accepted=sum(p["accepted"] for p in proposals),search_count=len(proposals),
            risk_checks=checks_count,max_risk=max_risk,risk_violations=0,
            peak_connections=peak,predictive_target=None,likelihood_multiplier=1.,
            test_scored=False,wall_seconds=time.perf_counter()-start)
        j.atomic_json(out/"result.json",result)
        (out/"partial.json").unlink(missing_ok=True)
        return dict(seed=seed,mode=mode,status="completed",nll=final["validation"]["nll"],
            accuracy=final["validation"]["accuracy"],joint_objective=final["common_objective"],
            joint_kl=final["joint_kl"],physical_connections=final["physical_connections"],
            expected_connections=final["expected_connections"],accepted=result["accepted"],
            search_count=result["search_count"],total_forward_proxy=result["total_forward_proxy"],
            training_backward_proxy=result["training_backward_proxy"],risk_checks=checks_count)
    except Exception as exc:
        j.atomic_json(out/"failure.json",dict(seed=seed,mode=mode,error=repr(exc),
            trace=trace,decisions=decisions,proposals=proposals,events=events,
            main_proxy=work,aux_proxy=auxwork,probe_proxy=probe_work,proposal_proxy=proposal_work))
        return dict(seed=seed,mode=mode,status="failed",error=repr(exc))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    p.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    p.add_argument("--steps",type=int,default=8000)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--check",action="store_true")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.check:
        checks()
        return
    if a.out is None or a.steps<1200 or a.workers<1:
        p.error("output, >=1200 steps and positive workers required")
    a.out.mkdir(parents=True,exist_ok=False)
    jobs=[(s,m,a.steps,a.out/f"{m}-{s}") for s in a.seeds for m in a.modes]
    rows=[]
    with cf.ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context("spawn")) as ex:
        fs={ex.submit(run_seed,z):z for z in jobs}
        for f in cf.as_completed(fs):
            try:
                rows.append(f.result())
            except Exception as exc:
                s,m,_,_=fs[f]
                rows.append(dict(seed=s,mode=m,status="failed",error=repr(exc)))
            rows.sort(key=lambda v:(v["mode"],v["seed"]))
            j.atomic_json(a.out/"summary.json",dict(workers=a.workers,registered=len(jobs),rows=rows))
    if any(r["status"]!="completed" for r in rows):
        raise SystemExit(1)

if __name__=="__main__":
    main()

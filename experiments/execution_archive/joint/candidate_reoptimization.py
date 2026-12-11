"""S1: target-free structure discovery by matched candidate reoptimization."""
import argparse
import concurrent.futures as cf
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import joint_optimality as j
import torch
from torch.nn import functional as F
import coordinate_identity as ci
from adaptive_capacity import initialize
from diva.model import _inv_softplus
from diva.multilayer import FLOOR, generator
from objective_switch import clone_state, endpoint
from predictive_evaluation import evaluate, snap
from risk_repair import RepresentationInfeasible
from structural_reference import RefModel
from synthetic_data import data

SEEDS=(42,123,456,789,1000)

def init(seed):
    torch.set_num_threads(1)
    j.fused_cpu.install("fused")
    RefModel.formulation="latent"
    m=RefModel(seed,2,96)
    m.mode="scheduled"
    m.allocation_cap=96
    m.risk_seed=seed
    m.ablation="no_rb"
    initialize(m,"scheduled")
    return m,m.enforce(m.optimizer())

def median_widths(m):
    return tuple(int(torch.searchsorted(q.detach().cumsum(0),q.new_tensor(.5)).clamp_max(len(q)-1))+1
                 for q in m.laws())

@torch.no_grad()
def propose(m,opt,widths,seed):
    """Change the width law, not just the allocated tensor sizes.
    Preserve active and archived coordinates; initialize only new means.
    """
    a,o=clone_state(m,opt)
    old_shapes=a.shapes(a.widths)
    seen=[torch.cat((ci.keys(s),r[0])) for s,r in zip(old_shapes,a.retired)]
    for i,d in enumerate(widths):
        low=a.cuts_cache[d-1]
        high=a.cuts_cache[d-2] if d>1 else low+1
        a.rate_mu[i]=(low+high)/2
        a.rate_rho[i]=_inv_softplus(.10-FLOOR)
    # Equal-risk physical support and coordinate restoration are from stable.
    o=a.resize(o,a.safe_target(a.required_all()))
    for k,(p,s,known) in enumerate(zip(a.mu,a.shapes(a.widths),seen)):
        mask=~torch.isin(ci.keys(s),known)
        if mask.any():
            # Stable's original coordinate-random mean initialization scale.
            z=.25*ci.noise(seed+910000,k,tuple(s),1)[0].reshape(-1)
            p.flatten()[mask]=z[mask]
    # Width-law intervention invalidates its old optimizer moments.
    o.state.pop(a.rate_mu,None)
    o.state.pop(a.rate_rho,None)
    assert a.risk()<=j.DELTA+1e-12
    return a,o

def pool(m,round_id):
    # Long-range proposals are deliberately included: S0 ruled out merely
    # enlarging storage while leaving a narrow width law intact.
    med=median_widths(m)
    if round_id==0 or max(med)<6:
        return [(8,)*3,(16,)*3,(24,)*3]
    grow=tuple(min(64,max(d+2,math.ceil(1.5*d))) for d in med)
    shrink=tuple(max(1,math.floor(d*2/3)) for d in med)
    layer=round_id%len(med)
    local=tuple(grow[i] if i==layer else d for i,d in enumerate(med))
    return list(dict.fromkeys(w for w in (grow,shrink,local) if w!=med))

def fit_step(m,opt,x,y,n,seed,freeze):
    opt.zero_grad(set_to_none=True)
    obj,fit,kl=j.objective(m,x,y,n,seed)
    obj.backward()
    if not torch.isfinite(obj) or any(p.grad is None or not torch.isfinite(p.grad).all()
                                     for p in m.parameters()):
        raise FloatingPointError("nonfinite objective or gradient")
    if freeze:
        # None, rather than zero: Adam momentum must not update the width law.
        m.rate_mu.grad=None
        m.rate_rho.grad=None
    opt.step()
    return float(fit.detach()),float(kl.detach())

def adapt(m,opt,tr,seed,round_id,steps):
    x,y=tr
    n=len(y)
    freeze_steps=int(.8*steps)
    frozen=[m.rate_mu.detach().clone(),m.rate_rho.detach().clone()]
    work=0
    max_risk=m.risk()
    peak=j.connections(m)
    checks=1
    for k in range(1,steps+1):
        t=round_id*steps+k
        m.risk_step=t
        ids=torch.randperm(n,generator=generator(seed+300000+t))[:32]
        work+=8*len(ids)*j.connections(m)
        fit_step(m,opt,x[ids],y[ids],n,8000000+seed+t,k<=freeze_steps)
        if k<=freeze_steps:
            assert torch.equal(m.rate_mu,frozen[0]) and torch.equal(m.rate_rho,frozen[1])
        opt=m.enforce(opt)
        risk=m.risk()
        assert risk<=j.DELTA+1e-12
        checks+=1
        max_risk=max(max_risk,risk)
        peak=max(peak,j.connections(m))
    # Score precisely the risk-safe realization that would be committed.
    opt=m.resize(opt,m.safe_target(m.required_all()))
    risk=m.risk()
    assert risk<=j.DELTA+1e-12
    return m,opt,dict(updates=steps,forward_proxy=work,backward_proxy=work,
                      risk_checks=checks+1,max_risk=max(max_risk,risk),
                      peak_connections=max(peak,j.connections(m)))

@torch.no_grad()
def scores(m,tr,ids,seed,samples):
    """Per-particle J/N on common data and common coordinate randomness.
    Each arm is evaluated on its own risk-safe clipped realization.
    """
    x,y=tr
    x,y=x[ids],y[ids]
    ds=m.sample(m.laws(),samples,seed+13859)
    # Draw all weights once; then stream example chunks.
    weights=m.draws(seed,samples)
    loss=torch.zeros(samples,dtype=x.dtype)
    for lo in range(0,samples,8):
        hi=min(samples,lo+8)
        for b in range(0,len(y),256):
            z=m.logits(x[b:b+256],ds[lo:hi],[v[lo:hi] for v in weights])
            loss[lo:hi]+=F.binary_cross_entropy_with_logits(
                z,y[b:b+256].expand_as(z),reduction="none").sum(1)
    kl=float(sum(m.costs()))
    return loss/len(y)+kl/len(tr[1]),len(ids)*samples*j.connections(m)

def record(m,opt):
    s=snap(m,opt,"DIVA-current")
    return dict(median_widths=median_widths(m),joint_kl=sum(s["kl"]),risk=m.risk(),**s)

def run_seed(job):
    seed,rounds,steps,out,screen_samples,confirm_samples=job
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    t0=time.perf_counter()
    rounds_log=[]
    total_forward=total_backward=total_eval=total_updates=checks=0
    try:
        m,opt=init(seed)
        tr,va,_,hashes=data("SpiralHard",seed)
        n=len(tr[1])
        initial=record(m,opt)
        for r in range(rounds):
            specs=[("incumbent",None)]+[(f"candidate-{i+1}",w) for i,w in enumerate(pool(m,r))]
            arms=[]
            screen_ids=torch.randperm(n,generator=generator(seed+610000+r))[:min(n,1024)]
            for name,w in specs:
                try:
                    a,o=clone_state(m,opt) if w is None else propose(m,opt,w,seed)
                    a,o,work=adapt(a,o,tr,seed,r,steps)
                except RepresentationInfeasible as exc:
                    # Failed scientific candidate is retained; no replacement.
                    if w is None:
                        raise
                    # Stop the run rather than silently undercount partial work.
                    raise RepresentationInfeasible(f"{name} {w}: {exc}") from exc
                sc,ew=scores(a,tr,screen_ids,seed+620000+r,screen_samples)
                rec=dict(name=name,requested_widths=w,screen_objective=float(sc.mean())*n,
                         **work,**record(a,o))
                arms.append((a,o,rec))
                total_updates+=work["updates"]
                total_forward+=work["forward_proxy"]
                total_backward+=work["backward_proxy"]
                total_eval+=ew
                checks+=work["risk_checks"]
            incumbent=arms[0]
            challenger=min(arms[1:],key=lambda p:p[2]["screen_objective"],default=None)
            chosen=incumbent
            confirmation=None
            if challenger is not None:
                # Independent MC stream and all training examples.
                ids=torch.arange(n)
                b,bw=scores(incumbent[0],tr,ids,seed+630000+r,confirm_samples)
                a,aw=scores(challenger[0],tr,ids,seed+630000+r,confirm_samples)
                total_eval+=bw+aw
                d=b-a
                gain=float(d.mean())
                se=float(d.std(unbiased=True)/math.sqrt(len(d)))
                accept=gain>2*se
                if accept:
                    chosen=challenger
                confirmation=dict(challenger=challenger[2]["name"],gain_per_example=gain,
                                  paired_mc_se=se,accepted=accept,
                                  incumbent_objective=float(b.mean())*n,
                                  candidate_objective=float(a.mean())*n,
                                  samples=confirm_samples)
            m,opt,_=chosen
            val=evaluate(m,va,919191+seed,"DIVA-current",128)
            rounds_log.append(dict(round=r+1,selected=chosen[2]["name"],arms=[p[2] for p in arms],
                                   confirmation=confirmation,validation=val,selected_state=record(m,opt)))
            j.atomic_json(out/"partial.json",dict(seed=seed,rounds=rounds_log,
                total_updates=total_updates,forward_proxy=total_forward,backward_proxy=total_backward,
                evaluation_proxy=total_eval,risk_checks=checks))
            print("S1",seed,"round",r+1,"selected",chosen[2]["name"],"val_nll",val["nll"],
                  "widths",m.widths,"confirmation",confirmation,flush=True)
        final=endpoint(m,opt,tr,va,seed,rounds*steps)
        result=dict(seed=seed,hashes=hashes,initial=initial,final=final,rounds=rounds_log,
                    selected_path_updates=rounds*steps,total_updates=total_updates,
                    forward_proxy=total_forward,backward_proxy=total_backward,
                    search_evaluation_proxy=total_eval,risk_checks=checks,risk_violations=0,
                    predictive_target=None,test_scored=False,wall_seconds=time.perf_counter()-t0,
                    torch_version=str(torch.__version__))
        j.atomic_json(out/"result.json",result)
        (out/"partial.json").unlink(missing_ok=True)
        return dict(seed=seed,status="completed",nll=final["validation"]["nll"],
                    accuracy=final["validation"]["accuracy"],joint_objective=final["common_objective"],
                    kl=final["joint_kl"],connections=final["physical_connections"],
                    total_updates=total_updates)
    except Exception as exc:
        j.atomic_json(out/"failure.json",dict(seed=seed,error=repr(exc),completed_rounds=rounds_log,
                    accounted_completed_arm_updates=total_updates,
                    accounted_forward_proxy=total_forward,
                    accounting_complete=False))
        return dict(seed=seed,status="failed",error=repr(exc))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    p.add_argument("--rounds",type=int,default=4)
    p.add_argument("--steps",type=int,default=2000)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--screen-samples",type=int,default=64)
    p.add_argument("--confirm-samples",type=int,default=128)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if min(a.rounds,a.steps,a.workers)<1 or min(a.screen_samples,a.confirm_samples)<2 or len(set(a.seeds))!=len(a.seeds):
        p.error("positive budgets, >=2 MC draws, unique seeds required")
    a.out.mkdir(parents=True,exist_ok=False)
    jobs=[(s,a.rounds,a.steps,a.out/f"seed-{s}",a.screen_samples,a.confirm_samples) for s in a.seeds]
    rows=[]
    with cf.ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context("spawn")) as ex:
        futures={ex.submit(run_seed,job):job[0] for job in jobs}
        for f in cf.as_completed(futures):
            try:
                rows.append(f.result())
            except Exception as exc:
                rows.append(dict(seed=futures[f],status="failed",error=repr(exc)))
            rows.sort(key=lambda v:v["seed"])
            j.atomic_json(a.out/"summary.json",dict(workers=a.workers,registered=len(jobs),rows=rows))
    if any(r["status"]!="completed" for r in rows):
        raise SystemExit(1)

if __name__=="__main__":
    main()

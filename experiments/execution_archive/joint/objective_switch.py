"""Paired objective-switch diagnosis. Reuse the stable training loop verbatim."""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import joint_optimality as j
import torch
import certified_screening as c
from adaptive_capacity import initialize
from structural_reference import RefModel
from predictive_evaluation import evaluate, snap
from synthetic_data import data
from diva.multilayer import generator

def clone_state(m,opt):
    # Copy together so optimizer parameter references map to the cloned model.
    a,b=copy.deepcopy((m,opt))
    orig=list(m.parameters())
    new=list(a.parameters())
    assert len(orig)==len(new)
    assert all(x is not y and torch.equal(x,y) for x,y in zip(orig,new))
    assert {id(p) for p in new}=={id(p) for group in b.param_groups for p in group["params"]}
    for x,y in zip(orig,new):
        sx,sy=opt.state.get(x,{}),b.state.get(y,{})
        assert sx.keys()==sy.keys()
        for k in sx:
            if torch.is_tensor(sx[k]):
                assert torch.equal(sx[k],sy[k]) and sx[k].data_ptr()!=sy[k].data_ptr()
            else:
                assert sx[k]==sy[k]
    for (x,y),(u,v) in zip(m.retired,a.retired):
        assert torch.equal(x,u) and torch.equal(y,v)
    return a,b

def save_state(path,m,opt,controller,seed,step):
    # Tensor-only model and optimizer payload, plus explicit resize metadata.
    torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),
                    retired=m.retired,widths=m.widths,seed=seed,step=step,
                    controller=vars(controller).copy(),budget=m.budget,
                    formulation=m.formulation),path)

def endpoint(m,opt,tr,va,seed,step):
    train=evaluate(m,tr,555+seed,"DIVA-current",256)
    val=evaluate(m,va,919191+seed,"DIVA-current",256)
    s=snap(m,opt,"DIVA-current")
    kl=sum(s["kl"])
    return dict(step=step,train=train,validation=val,joint_kl=kl,
                common_objective=len(tr[1])*train["conditional_nll"]+kl,
                risk=m.risk(),**s)

def stable_prefix_and_control(seed,prefix,tail,out):
    # Hook only to capture state. The sole decision override is the proposal
    # at the split: force apply=False, exactly as in a terminal stable replay.
    # Stable then continues using its unchanged allocation/aux/controller logic.
    saved={}
    original_snap=c.g.g3.snap
    original_pairwise=c.pairwise
    def proposal_hook(m,opt,dual,x,y,s,t,apply,mode):
        r=original_pairwise(m,opt,dual,x,y,s,t,False if t==prefix else apply,mode)
        if t==prefix:
            saved["controller"]=copy.deepcopy(dual)
        return r
    def snap_hook(m,opt,method,*args,**kwargs):
        result=original_snap(m,opt,method,*args,**kwargs)
        step=getattr(m,"risk_step",None)
        if step in (prefix,prefix+tail):
            saved[step]=clone_state(m,opt)
        return result
    c.g.g3.snap=snap_hook
    c.pairwise=proposal_hook
    c.ROOT=out/"stable"
    try:
        c.run((seed,prefix+tail,True,.15))
    finally:
        c.g.g3.snap=original_snap
        c.pairwise=original_pairwise
        c.g.proposal=original_pairwise
    assert prefix in saved and prefix+tail in saved and "controller" in saved
    return saved

def fresh(seed,widths):
    m=RefModel(seed,2,96)
    m.mode="scheduled"
    m.allocation_cap=96
    m.risk_seed=seed
    m.ablation="no_rb"
    initialize(m,"scheduled")
    opt=m.enforce(m.optimizer())
    # Only physical support is matched, not learned width law or weights.
    opt=m.resize(opt,m.safe_target(tuple(max(a,b) for a,b in zip(widths,m.widths))))
    return m,opt

def continue_plain(m,opt,tr,va,seed,start,steps,controller,out):
    """Diagnostic only: no auxiliary or search, no proactive shrink/grow.
    Hold physical support and repair overflow, learn posterior normally.
    Identical policy in both warm arms, isolating the multiplier/controller.
    """
    x,y=tr
    n=len(y)
    trace=[endpoint(m,opt,tr,va,seed,start)]
    trace[0]["multiplier"]=1.0 if controller is None else controller.multiplier
    work=0
    peak=j.connections(m)
    max_risk=m.risk()
    checks=1
    t0=time.perf_counter()
    for t in range(start+1,start+steps+1):
        m.risk_step=t
        ids=torch.randperm(n,generator=generator(seed+300000+t))[:32]
        work+=8*len(ids)*j.connections(m)
        j.step(m,opt,x[ids],y[ids],n,8000000+seed+t,controller)
        opt=m.enforce(opt)
        r=m.risk()
        assert r<=.01+1e-12
        checks+=1
        max_risk=max(r,max_risk)
        peak=max(peak,j.connections(m))
        if (t-start)%400==0 or t==start+steps:
            v=evaluate(m,va,919191+seed,"DIVA-current",128)
            s=snap(m,opt,"DIVA-current")
            trace.append(dict(step=t,validation=v,joint_kl=sum(s["kl"]),risk=r,
                              multiplier=1.0 if controller is None else controller.multiplier,**s))
            j.atomic_json(out/"partial.json",dict(trace=trace,work=work,risk_checks=checks))
            print(out.name,t,v["nll"],m.widths,flush=True)
    final=endpoint(m,opt,tr,va,seed,start+steps)
    result=dict(initial=trace[0],final=final,trace=trace,updates=steps,
                forward_proxy=work,backward_proxy=work,peak_connections=peak,
                risk_checks=checks,max_risk=max_risk,risk_violations=0,
                wall_seconds=time.perf_counter()-t0)
    j.atomic_json(out/"result.json",result)
    (out/"partial.json").unlink(missing_ok=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--prefix",type=int,default=8000)
    p.add_argument("--tail",type=int,default=4000)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--skip-cold",action="store_true")
    a=p.parse_args()
    if a.prefix<800 or a.prefix%400 or a.tail<1:
        p.error("prefix must be >=800 and divisible by 400; tail positive")
    a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    j.fused_cpu.install("fused")
    RefModel.formulation="latent"
    try:
        saved=stable_prefix_and_control(a.seed,a.prefix,a.tail,a.out)
        tr,va,_,hashes=data("SpiralHard",a.seed)
        warm,opt=saved[a.prefix]
        ctrl=saved["controller"]
        save_state(a.out/"warm_checkpoint.pt",warm,opt,ctrl,a.seed,a.prefix)
        begin=endpoint(warm,opt,tr,va,a.seed,a.prefix)
        stable=endpoint(*saved[a.prefix+a.tail],tr,va,a.seed,a.prefix+a.tail)
        results=dict(seed=a.seed,hashes=hashes,prefix_steps=a.prefix,tail_steps=a.tail,
                     stable_prefix=begin,stable_continuation=stable,
                     stable_split_multiplier=ctrl.multiplier,
                     split_proposal_applied=False,test_scored=False,
                     torch_version=str(torch.__version__))
        j.atomic_json(a.out/"summary.json",results)
        for name,controller in [("warm-elbo",None),("warm-matched-control",copy.deepcopy(ctrl))]:
            dest=a.out/name
            dest.mkdir()
            m,o=clone_state(warm,opt)
            results[name]=continue_plain(m,o,tr,va,a.seed,a.prefix,a.tail,controller,dest)
            assert results[name]["initial"]["common_objective"]==begin["common_objective"]
            j.atomic_json(a.out/"summary.json",results)
        if not a.skip_cold:
            dest=a.out/"cold-support-matched-elbo"
            dest.mkdir()
            m,o=fresh(a.seed,warm.widths)
            results[dest.name]=continue_plain(m,o,tr,va,a.seed,0,a.prefix+a.tail,None,dest)
            j.atomic_json(a.out/"summary.json",results)
    except Exception as exc:
        j.atomic_json(a.out/"failure.json",dict(error=repr(exc),seed=a.seed))
        raise

if __name__=="__main__":
    main()

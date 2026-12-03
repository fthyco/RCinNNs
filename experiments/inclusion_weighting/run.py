"""Prospective IW1: isolate inclusion-weighted KL, without changing stable."""
import argparse, copy, importlib.util, json, math, sys, time, traceback
from pathlib import Path
from unittest.mock import patch
from statistics import median, mean
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("iw_p1",ROOT/"experiments/contribution_isolation/run.py")
p1=importlib.util.module_from_spec(spec);sys.modules[spec.name]=p1;spec.loader.exec_module(p1)
import torch
from torch.nn import functional as F
from diva.model import normal_kl
from diva.multilayer import FLOOR,inclusion
ARMS=("full","unweighted","detached")
PIN="7b5e935293344544c45cb7da4ff1fb8499fbdab7"
TARGET=.15; TOL=.015
c=p1.p.stable; g=c.g
original_cost=c.RefModel.costs
def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
def costs(m,arm):
    if arm=="full": return original_cost(m,"inclusion")
    if arm=="unweighted": return original_cost(m,"unweighted")
    # Same scalar and same weight gradients; stop only the inclusion derivative.
    s=normal_kl(m.rate_mu,F.softplus(m.rate_rho)+FLOOR,-.7,1.).sum()
    p=[inclusion(v).detach() for v in m.laws()]
    k=[normal_kl(a,F.softplus(b)+FLOOR) for a,b in zip(m.mu,m.rho)]
    h=sum((k[2*i]*p[i]*(p[i-1][:,None] if i else 1)).sum()+
          (k[2*i+1]*p[i]).sum() for i in range(m.depth))+(k[-2]*p[-1]).sum()
    return s,k[-1],h
def preflight():
    c.o.install("fused");c.RefModel.formulation="latent"
    m=c.RefModel(42,4,96);m.mode="scheduled"
    # Ensure nonconstant inclusion probabilities and nonzero coordinate KL.
    f=sum(costs(m,"full"));d=sum(costs(m,"detached"));u=sum(costs(m,"unweighted"))
    torch.testing.assert_close(f,d,atol=1e-10,rtol=1e-10)
    assert float(u.detach())>=float(f.detach())
    params=list(m.mu)+list(m.rho)
    a=torch.autograd.grad(f,params,retain_graph=True)
    b=torch.autograd.grad(d,params,retain_graph=True)
    for x,y in zip(a,b):torch.testing.assert_close(x,y,atol=1e-10,rtol=1e-10)
    s=normal_kl(m.rate_mu,F.softplus(m.rate_rho)+FLOOR,-.7,1.).sum()
    a=torch.autograd.grad(d,(m.rate_mu,m.rate_rho))
    b=torch.autograd.grad(s,(m.rate_mu,m.rate_rho))
    for x,y in zip(a,b):torch.testing.assert_close(x,y,atol=1e-10,rtol=1e-10)
    return {"detached_value_parity":True,"detached_weight_gradient_parity":True,"detached_structure_is_latent_kl_only":True,"unweighted_cost_ge_common":True}
def run(a):
    smoke=a.phase=="smoke"
    assert (smoke and a.block==1) or (not smoke and 1<=a.block<=10)
    data_seed,seed,steps=(14006999,9499,800) if smoke else (14007000+a.block,9500+a.block,32000)
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(seed)
    meta=dict(protocol="IW1-v1",stable_pin=PIN,phase=a.phase,block=a.block,arm=a.arm,data_seed=data_seed,model_seed=seed,steps=steps,target=TARGET,test_scored=False)
    write(out/"protocol.json",meta)
    start=time.perf_counter()
    try:
        checks=preflight()
        splits=p1.p.spiral_block(data_seed)
        hashes={k:p1.p.dataset_fingerprint(*v) for k,v in zip(("train_sha256","validation_sha256","evaluation_sha256"),splits)}
        p1.TARGET=TARGET
        common=[]; original_snap=g.g3.snap
        def snap(m,opt,method):
            row=original_snap(m,opt,method)
            with torch.no_grad():
                ks=original_cost(m,"inclusion")
                common.append(dict(common_joint_kl=float(sum(ks)),common_structural_kl=float(ks[0]),common_parameter_kl=float(ks[1]+ks[2]),optimized_cost=float(sum(costs(m,a.arm)))))
            return row
        # Override at the class boundary used by BOTH ordinary updates and structural proposals.
        def arm_cost(m,weighting="inclusion"):
            return costs(m,a.arm)
        with patch.object(c.RefModel,"costs",arm_cost),patch.object(g.g3,"snap",snap):
            rows,models,details=p1.train_rcl(splits,hashes,seed,steps,out/"native",False,not smoke)
        assert len(rows)==len(common)==steps//400
        assert [r["step"] for r in rows]==list(range(400,steps+1,400))
        for r,k in zip(rows,common):r.update(k)
        choice=p1.selected(rows)
        record=dict(meta,status="completed",hashes=hashes,checks=checks,rows=rows,selected=choice,terminal=rows[-1],details=details,wall_seconds=time.perf_counter()-start)
        write(out/"selection.json",record)
        if not smoke:
            assert len(models)==len(rows)
            def score(row):
                return None if row is None else p1.tss.score("rcl",models[row["step"]//400-1],splits[2],seed)
            record.update(test_scored=True,selected_test=score(choice),terminal_test=score(rows[-1]))
        write(out/"record.json",record)
        print("IW1_RECORD",json.dumps({**meta,"status":"completed","terminal":rows[-1],"selected":choice,"train":details["train"]}),flush=True)
    except Exception as exc:
        write(out/"failure.json",dict(meta,status="failed",error=repr(exc),traceback=traceback.format_exc()))
        raise
def summarize(a):
    rec={}
    for f in sorted(a.records.rglob("record.json")):
        r=json.loads(f.read_text());assert r["protocol"]=="IW1-v1"
        if r["phase"]!="confirmation":continue
        key=(r["block"],r["arm"]);assert key not in rec and r["test_scored"];rec[key]=r
    failures=[json.loads(f.read_text()) for f in a.records.rglob("failure.json")]
    rows=[]
    for b in range(1,11):
        arms={k:rec.get((b,k)) for k in ARMS}
        available=[v for v in arms.values() if v]
        assert all(v["hashes"]==available[0]["hashes"] for v in available)
        row={"block":b,"arms":{},"contrasts":{}}
        for k,r in arms.items():
            row["arms"][k]=None if r is None else {x:r[x] for x in ("selected","selected_test","terminal","terminal_test","details","wall_seconds")}
        for k in ("unweighted","detached"):
            l,r=arms["full"],arms[k];v={"success":False,"jointly_eligible":False}
            if l and r and l["selected"] and r["selected"]:
                x,y=l["selected"],r["selected"];tx,ty=l["selected_test"],r["selected_test"]
                v.update(jointly_eligible=True,capacity_reduction=1-x["connections"]/y["connections"],nll_gap=tx["nll"]-ty["nll"],common_kl_gap=x["common_joint_kl"]-y["common_joint_kl"],success=bool(max(tx["nll"],ty["nll"])<=TARGET+TOL and tx["nll"]-ty["nll"]<=TOL and x["connections"]<y["connections"]))
            row["contrasts"][k]=v
        rows.append(row)
    summaries={}
    for k in ("unweighted","detached"):
        vals=[r["contrasts"][k] for r in rows];good=[v for v in vals if v["jointly_eligible"]];n=sum(v["success"] for v in vals)
        summaries[k]=dict(successes=n,denominator=10,jointly_eligible=len(good),median_reduction=median(v["capacity_reduction"] for v in good) if good else None,mean_nll_gap=mean(v["nll_gap"] for v in good) if good else None,mean_common_kl_gap=mean(v["common_kl_gap"] for v in good) if good else None)
        if k=="unweighted":summaries[k].update(exact_one_sided_binomial_p=sum(math.comb(10,j) for j in range(n,11))/2**10,primary_threshold_met=n>=9 and len(rec)==30)
    write(a.out,dict(protocol="IW1-v1",expected=30,completed=len(rec),failures=failures,summaries=summaries,blocks=rows))
    print(json.dumps(summaries),flush=True)
    if len(rec)!=30:raise SystemExit("Incomplete confirmation matrix; partial summary retained")
if __name__=="__main__":
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest="command",required=True)
    p=sub.add_parser("run");p.add_argument("--phase",choices=("smoke","confirmation"),required=True);p.add_argument("--block",type=int,default=1);p.add_argument("--arm",choices=ARMS,required=True);p.add_argument("--out",type=Path,required=True);p.set_defaults(fn=run)
    p=sub.add_parser("summarize");p.add_argument("--records",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.set_defaults(fn=summarize)
    a=ap.parse_args();a.fn(a)

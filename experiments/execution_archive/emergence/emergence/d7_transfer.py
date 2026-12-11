"""D7: two prospective within-family mechanism contrasts, shared D6 data.
Reuse audited packed adapters; generalized D1 joint schedule; no MLP work claims.
"""
import os,sys,io,zipfile,json,hashlib,subprocess,inspect,argparse,time
import concurrent.futures as cf,multiprocessing as mp
from pathlib import Path
os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
import numpy as np
from scipy.stats import binomtest
FAMILIES=("CNN","Attention")
ARMS=("full","uniform","shuffled")
BLOCKS=tuple(range(1,11))
TASK="Digits9Rare"
CACHE_ID=16077692026
CACHE_SHA="c71d561d8fe3be88cbbd4e9c14e0deb7c6cb3dfd8811d9f6237d8a0302535294"
ROOT=Path(__file__).resolve().parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n")
def meta(cache,b):
    r=json.loads((cache/f"{TASK}-{b}.json").read_text())
    assert (r["task"],r["block"],r["split"],r["seed"])==(TASK,b,20261700+b,61060000+b)
    assert r["raw_sha256"]=="f9d970c0003deaa968a4ff0faec84d5e7c258cdba5bbd7e10b4082f6467b452e"
    assert sha((cache/f"{TASK}-{b}.npz").read_bytes())==r["npz_sha256"]
    return r
def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    raw=subprocess.check_output(["gh","api",f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/artifacts/{CACHE_ID}/zip"])
    assert sha(raw)==CACHE_SHA
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for b in (0,*BLOCKS):
            for ext in ("json","npz"):
                name=f"{TASK}-{b}.{ext}"
                (out/name).write_bytes(z.read(name))
    for b in (0,*BLOCKS):
        r=meta(out,b)
        with np.load(out/f"{TASK}-{b}.npz",allow_pickle=False) as z:
            for key,h in (("train","train_sha256"),("validation","validation_sha256"),("test","evaluation_sha256")):
                x,y=z[key+"_x"],z[key+"_y"]
                assert x.shape==(len(y),64) and np.isfinite(x).all() and set(y)=={0.,1.}
                assert sha(x.tobytes()+y.tobytes())==r["hashes"][h]
        ids=np.concatenate([r["indices"][k] for k in ("train","validation","test")])
        assert np.array_equal(np.sort(ids),np.arange(1797))
    print("11 original D6 split caches verified",flush=True)
def get_data(cache,b):
    import torch
    r=meta(cache,b)
    with np.load(cache/f"{TASK}-{b}.npz",allow_pickle=False) as z:
        xy=[]
        for key,h in (("train","train_sha256"),("validation","validation_sha256"),("test","evaluation_sha256")):
            x,y=z[key+"_x"],z[key+"_y"]
            assert sha(x.tobytes()+y.tobytes())==r["hashes"][h]
            xy.append((torch.from_numpy(x.copy()),torch.from_numpy(y.copy())))
    return xy,r
def replace(s,old,new,n=1):
    assert s.count(old)==n,(old,s.count(old))
    return s.replace(old,new)
def train(job):
    family,b,arm,steps,cache,out=job
    import torch
    from torch.nn import functional as F
    from d7_development import Packed,check,evaluate
    from d7_attention_development import Attention
    from diva.model import log_width_mass
    from diva.multilayer import FLOOR
    from structural_reference import g,monte_carlo_gradients
    from risk_repair import RepresentationInfeasible
    import certified_screening as screening
    torch.set_num_threads(1)
    (tr,va,te),md=get_data(Path(cache),b);seed=md["seed"]
    base=Packed if family=="CNN" else Attention
    depth,cap=(2,32) if family=="CNN" else (1,16)
    # Avoid allocating the full S x B attention matrix in proposal/evaluation calls.
    # Same sampled coordinates and examples, deterministic concatenation of logits.
    class Chunked(base):
        def logits(self,x,ds,weights):
            if torch.is_grad_enabled():return super().logits(x,ds,weights)
            f=super().logits
            return torch.cat([torch.cat([f(x[j:j+64],ds[i:i+8],[v[i:i+8] for v in weights])
                   for j in range(0,len(x),64)],dim=1) for i in range(0,len(ds),8)],dim=0)
    if b==0:
        m=Chunked(seed,depth,2,cap)
        g.initialize(m,"scheduled");check(m,*tr)
        del m
    m=Chunked(seed,depth,2,cap);m.arm=arm
    assert m.depth==depth and m.budget==cap
    h=md["hashes"].copy()
    if not b:h["evaluation_sha256"]=h["validation_sha256"]
    g.g3.data=lambda t,s:(tr,va,va if b==0 else te,dict(h))
    g.g3.evaluate=lambda m,xy,seed,method,samples=128:evaluate(m,xy,seed,samples)
    def law(m,c=96):
        return torch.stack([log_width_mass(m.cuts(c),a,v).exp() for a,v in zip(m.rate_mu,F.softplus(m.rate_rho)+FLOOR)])
    def snap(m,opt,method):
        with torch.no_grad():
            return dict(widths=list(m.widths),**m.counts(),common_cap_law=law(m).tolist(),
               rate_mu=m.rate_mu.tolist(),rate_sigma=(F.softplus(m.rate_rho)+FLOOR).tolist(),
               native_kl=[float(v) for v in m.costs()],risk=m.risk())
    g.g3.snap=snap
    g.AblationModel=lambda *a,**k:m
    monte_carlo_gradients.install(g,8,8,True)
    screening.AUDIT=True
    def proposal(model,*args,**kwargs):
        model.proposal_context=True
        try:return screening.pairwise(model,*args,**kwargs)
        finally:model.proposal_context=False
    g.proposal=proposal
    # Source-pinned D1/D6 joint runner; only generalize depth/cap assumptions,
    # and remove the invalid hard-coded fallback MLP work expression.
    s=inspect.getsource(g.run)
    s=replace(s,"m.allocation_cap=96","m.allocation_cap=m.budget")
    s=replace(s,"front=[2]*3","front=[2]*m.depth")
    s=replace(s,"peak=6","peak=sum(m.widths)")
    s=replace(s,"range(3)","range(m.depth)",2)
    s=replace(s,"min(24,w+max(2,math.ceil(.25*w))) if w<24","min(24,m.budget,w+max(2,math.ceil(.25*w))) if w<min(24,m.budget)")
    s=replace(s,"min(96,m.required(i)","min(m.budget,m.required(i)")
    s=replace(s,'p.get("proposal_work",(p["screen_candidates"]*128*24+3*512*64)*(2*w[0]+w[0]*w[1]+w[1]*w[2]+w[2]))','p["proposal_work"]')
    exec(compile(s,"<D7 depth/cap adapter>","exec"),g.__dict__)
    folder=Path(out)/"raw"/arm;folder.mkdir(parents=True,exist_ok=False);g.ROOT=folder
    f=folder/f"{TASK}_{seed}_no_rb_{steps}.json"
    start=time.perf_counter()
    row=dict(protocol="D7-transfer-v1",family=family,arm=arm,block=b,seed=seed,split=md["split"],task=TASK,
        depth=depth,cap=cap,readout=2,steps=steps,epsilon=.15,hashes=md["hashes"],npz_sha256=md["npz_sha256"],
        run=os.environ.get("GITHUB_RUN_ID"),attempt=os.environ.get("GITHUB_RUN_ATTEMPT"),test_scored=False)
    try:
        g.run((TASK,seed,"400",steps,"after","no_rb",.15))
    except RepresentationInfeasible as e:
        row.update(status="representation_infeasible",error=str(e))
        write(Path(out)/"endpoints"/f"{family}-{b}-{arm}.json",row)
        return
    r=json.loads(f.read_text())
    assert r["hashes"]==h and r["steps"]==steps and r["step_violations"]==r["violations"]==0
    assert r["max_risk"]<=.01+1e-12
    assert [x["step"] for x in r["trace"]]==list(range(400,steps+1,400))
    assert [x["step"] for x in r["proposals"]]==list(range(800,steps+1,400))
    assert all(x["max_screen_risk"]<=.01+1e-12 for x in r["proposals"])
    q=np.array(r["trace"][-1]["common_cap_law"])
    assert q.shape==(depth,96) and (q>=0).all() and np.isfinite(q).all()
    np.testing.assert_allclose(q.sum(1),1,atol=1e-8,rtol=0)
    last=r["trace"][-1]
    with torch.no_grad():
        test=evaluate(m,te if b else va,901001+seed,512)
        if family=="Attention":
            m.bypass=True
            bypass=evaluate(m,te if b else va,901001+seed,512)
            m.bypass=False
        else:bypass=None
    r.update(status="complete",family=family,arm=arm,block=b,test_scored=b!=0,
        evaluation_partition="reserved_test" if b else "validation",
        evaluation=test,attention_bypass=bypass,
        work_warning="Inherited work/proposal_work counters are MLP proxies, invalid for CNN/attention comparisons; not scientific endpoints.")
    write(f,r)
    row.update(status="complete",test_scored=b!=0,train=r["train"],validation=last["validation"],
       test=test if b else None,smoke_validation=test if not b else None,attention_bypass=bypass,
       law=last["common_cap_law"],native_joint_kl=sum(last["native_kl"]),kl_parts=last["native_kl"],
       expected_active_parameters=last["expected_active_parameters"],allocated_parameters=last["allocated_parameters"],
       widths=last["widths"],step_checks=r["step_checks"],step_violations=r["step_violations"],max_risk=r["max_risk"],
       accepted_proposals=sum(p["accepted"] for p in r["proposals"]),raw_record_sha256=sha(f.read_bytes()),
       wall_seconds=time.perf_counter()-start)
    write(Path(out)/"endpoints"/f"{family}-{b}-{arm}.json",row)
    print("DONE",family,b,arm,row["status"],flush=True)
def batch(jobs):
    with cf.ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context("spawn"),max_tasks_per_child=1) as pool:
        for f in cf.as_completed([pool.submit(train,j) for j in jobs]):f.result()
def preflight(cache,out):
    out.mkdir(parents=True,exist_ok=False)
    for family in FAMILIES:
        batch([(family,0,a,1200,str(cache.resolve()),str(out/family)) for a in ARMS])
    r=[json.loads(f.read_text()) for f in out.rglob("endpoints/*.json")]
    assert len(r)==6 and all(x["status"]=="complete" and not x["test_scored"] for x in r)
    assert len({json.dumps(x["hashes"],sort_keys=True) for x in r})==1
    write(out/"preflight.json",dict(status="pass",trajectories=6,steps=1200,test_scored=False))
def run(family,b,cache,out):
    assert family in FAMILIES and b in BLOCKS
    out.mkdir(parents=True,exist_ok=False)
    batch([(family,b,a,8000,str(cache.resolve()),str(out.resolve())) for a in ARMS])
    assert len(list((out/"endpoints").glob("*.json")))==3
def summarize(cache,new,out):
    expected={(f,b,a) for f in FAMILIES for b in BLOCKS for a in ARMS};rows={}
    for p in new.rglob("endpoints/*.json"):
        r=json.loads(p.read_text());k=(r["family"],r["block"],r["arm"])
        assert k in expected and k not in rows and r["protocol"]=="D7-transfer-v1" and r["steps"]==8000
        f,b,a=k;m=meta(cache,b)
        assert (r["seed"],r["split"],r["hashes"],r["npz_sha256"])==(m["seed"],m["split"],m["hashes"],m["npz_sha256"])
        assert (r["depth"],r["cap"],r["readout"])==((2,32,2) if f=="CNN" else (1,16,2))
        if r["status"]=="complete":
            q=np.array(r["law"]);assert q.shape==(r["depth"],96) and np.isfinite(q).all() and (q>=0).all()
            np.testing.assert_allclose(q.sum(1),1,atol=1e-8,rtol=0)
            assert r["test_scored"] and r["step_violations"]==0 and r["max_risk"]<=.01+1e-12
        else:assert r["status"]=="representation_infeasible"
        rows[k]=r
    pairs=[];contrasts=[]
    for f in FAMILIES:
        for a in ARMS[1:]:
            group=[]
            for b in BLOCKS:
                x,z=rows.get((f,b,"full")),rows.get((f,b,a))
                p=dict(family=f,block=b,control=a,full_status=x["status"] if x else "missing",control_status=z["status"] if z else "missing")
                if x and z and x["status"]==z["status"]=="complete":
                    q,w=np.array(x["law"]),np.array(z["law"]);tv=float(np.abs(q-w).sum(1).mean()/2)
                    cap=x["cap"]
                    def clip(v):return np.c_[v[:,:cap-1],v[:,cap-1:].sum(1)]
                    tv_cap=float(np.abs(clip(q)-clip(w)).sum(1).mean()/2)
                    dkl=x["native_joint_kl"]-z["native_joint_kl"];dn=x["test"]["nll"]-z["test"]["nll"]
                    de=x["expected_active_parameters"]-z["expected_active_parameters"];dp=x["allocated_parameters"]-z["allocated_parameters"]
                    train=all(v["train"]["conditional_nll"]<=.15 for v in (x,z))
                    match=train and max(x["test"]["nll"],z["test"]["nll"])<=.165 and abs(dn)<=.015
                    p.update(tv=tv,tv_cap=tv_cap,delta_kl=dkl,delta_test_nll=dn,delta_expected=de,delta_allocated=dp,
                             both_train_feasible=train,matched_quality=match,useful_kl=match and dkl<0,
                             useful_parameters=match and de<0)
                group.append(p)
            pairs+=group;valid=[p for p in group if "tv" in p];matched=[p for p in valid if p["matched_quality"]]
            n=len(valid);k=sum(p["tv"]>.05 for p in valid)
            c=dict(family=f,control=a,registered=10,observed=n,tv_gt_005=k,
                   median_tv=float(np.median([p["tv"] for p in valid])) if n else None,
                   median_tv_cap=float(np.median([p["tv_cap"] for p in valid])) if n else None,
                   both_train_feasible=sum(p["both_train_feasible"] for p in valid),matched_quality=len(matched),
                   useful_kl=sum(p["useful_kl"] for p in valid),useful_parameters=sum(p["useful_parameters"] for p in valid),
                   paired_medians={k:float(np.median([p[k] for p in valid])) if n else None for k in ("delta_kl","delta_test_nll","delta_expected","delta_allocated")},
                   matched_medians={k:float(np.median([p[k] for p in matched])) if matched else None for k in ("delta_kl","delta_test_nll","delta_expected","delta_allocated")})
            c["p_nominal"]=float(binomtest(k,10,.5,alternative="greater").pvalue) if n==10 else None
            contrasts.append(c)
    prev=0.
    for i,c in enumerate(sorted(contrasts,key=lambda x:x["p_nominal"] if x["p_nominal"] is not None else 1.)):
        prev=max(prev,min(1.,(4-i)*(c["p_nominal"] if c["p_nominal"] is not None else 1.)))
        c["p_holm_nominal"]=prev if c["p_nominal"] is not None else None
    panels=[]
    for f in FAMILIES:
        for a in ARMS:
            r=[rows[f,b,a] for b in BLOCKS if (f,b,a) in rows and rows[f,b,a]["status"]=="complete"]
            v=dict(family=f,arm=a,registered=10,complete=len(r),train_feasible=sum(x["train"]["conditional_nll"]<=.15 for x in r),
                train_test_feasible=sum(x["train"]["conditional_nll"]<=.15 and x["test"]["nll"]<=.165 for x in r))
            for k in ("nll","balanced_accuracy","positive_recall","average_precision"):
                v["mean_test_"+k]=float(np.mean([x["test"][k] for x in r])) if r else None
            v["mean_native_joint_kl"]=float(np.mean([x["native_joint_kl"] for x in r])) if r else None
            if f=="Attention":v["median_bypass_nll_increase"]=float(np.median([x["attention_bypass"]["nll"]-x["test"]["nll"] for x in r])) if r else None
            panels.append(v)
    valid=[r for r in rows.values() if r["status"]=="complete"]
    report=dict(protocol="D7-transfer-v1",run=os.environ.get("GITHUB_RUN_ID"),registered=60,reused_training=0,recorded=len(rows),completed=len(valid),
         missing=[list(k) for k in sorted(expected-set(rows))],scientific_failures=[list(k) for k,r in rows.items() if r["status"]!="complete"],
         step_checks=sum(r["step_checks"] for r in valid),step_violations=sum(r["step_violations"] for r in valid),
         max_risk=max((r["max_risk"] for r in valid),default=None),panels=panels,contrasts=contrasts,pairs=pairs,
         notes="One finite reused binary image dataset, within-family paired effects; 4 nominal Holm diagnostics; no independent population inference, no equal-compute or cross-family KL superiority claim.")
    write(out/"summary.json",report);write(out/"endpoints.json",[rows[k] for k in sorted(rows)])
    print(json.dumps({k:v for k,v in report.items() if k!="pairs"},indent=2),flush=True)
    if expected-set(rows):raise RuntimeError("Incomplete grid; partial summary retained")
def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="cmd",required=True)
    a=s.add_parser("prepare");a.add_argument("--out",type=Path,required=True)
    a=s.add_parser("preflight");a.add_argument("--cache",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a=s.add_parser("run");a.add_argument("--family",choices=FAMILIES,required=True);a.add_argument("--block",type=int,required=True);a.add_argument("--cache",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a=s.add_parser("summarize");a.add_argument("--cache",type=Path,required=True);a.add_argument("--new",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.cmd=="prepare":prepare(a.out)
    elif a.cmd=="preflight":preflight(a.cache,a.out)
    elif a.cmd=="run":run(a.family,a.block,a.cache,a.out)
    else:summarize(a.cache,a.new,a.out)
if __name__=="__main__":main()

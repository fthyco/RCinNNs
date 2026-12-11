"""D6: D1 mechanism interventions on real binary vector tasks.
Pinned learner; independent paired split/model blocks; no historical controls reused.
"""
import argparse, concurrent.futures as cf, hashlib, io, json, multiprocessing as mp
import os, sys, time, zipfile, urllib.request
from pathlib import Path
os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
import numpy as np
from scipy.stats import binomtest
ROOT=Path(__file__).resolve().parents[1]
TASKS=("Spambase","BreastCancer","Digits9Rare")
ARMS=("full","uniform","shuffled")
BLOCKS=tuple(range(1,11))
EPS={"Spambase":.30,"BreastCancer":.15,"Digits9Rare":.15}
SHAPES={"Spambase":(4601,57),"BreastCancer":(569,30),"Digits9Rare":(1797,64)}
RAW={"Spambase":"ac5f1044ec0e8fcde656ad01b11dcb23b294c852a64c1a0ca68be767a5e1e790","BreastCancer":"3019c221882c9c756a9b1c76da7ad72cf606ffe8e51791044aeaadeb33efbd12","Digits9Rare":"f9d970c0003deaa968a4ff0faec84d5e7c258cdba5bbd7e10b4082f6467b452e"}
def split(b):return 20261700+b
def seed(b):return 61060000+b
def sha(b):return hashlib.sha256(b).hexdigest()
def fingerprint(x,y):return sha(x.tobytes()+y.tobytes())
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n")
def load_raw(t,out):
    from sklearn.datasets import load_breast_cancer,load_digits
    if t=="BreastCancer":
        a=load_breast_cancer();x,y=a.data,a.target==0
    elif t=="Digits9Rare":
        a=load_digits();x,y=a.data,a.target==9
    else:
        url="https://archive.ics.uci.edu/static/public/94/spambase.zip"
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url,timeout=60) as response:b=response.read()
                break
            except Exception:
                if attempt==2:raise
                time.sleep(3*(attempt+1))
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            members=[n for n in z.namelist() if n.split("/")[-1]=="spambase.data"]
            assert len(members)==1
            raw=np.loadtxt(io.BytesIO(z.read(members[0])),delimiter=",")
        assert raw.shape==(4601,58) and set(raw[:,-1])=={0.,1.} and int(raw[:,-1].sum())==1813
        x,y=raw[:,:57],raw[:,-1]
        (out/"spambase-source.zip").write_bytes(b)
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.int64)
    assert x.shape==SHAPES[t] and np.isfinite(x).all() and set(y)=={0,1}
    assert fingerprint(x,y)==RAW[t],(t,fingerprint(x,y))
    return x,y
def prepare(out):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    out.mkdir(parents=True,exist_ok=False)
    manifest=[]
    for t in TASKS:
        x,y=load_raw(t,out);ids=np.arange(len(y))
        for b in (0,*BLOCKS):
            s=split(b)
            dev,te=train_test_split(ids,test_size=.20,random_state=s,stratify=y)
            tr,va=train_test_split(dev,test_size=.20,random_state=s+1,stratify=y[dev])
            assert np.array_equal(np.sort(np.r_[tr,va,te]),ids)
            scaler=StandardScaler().fit(x[tr])
            arrays={}
            h={}
            for key,idx,fkey in (("train",tr,"train_sha256"),("validation",va,"validation_sha256"),("test",te,"evaluation_sha256")):
                xx=np.asarray(scaler.transform(x[idx]),dtype=np.float64);yy=y[idx].astype(np.float64)
                assert np.isfinite(xx).all() and set(yy)=={0.,1.}
                arrays[key+"_x"]=xx;arrays[key+"_y"]=yy
                h[fkey]=fingerprint(xx,yy)
            f=out/f"{t}-{b}.npz"
            np.savez_compressed(f,**arrays)
            row=dict(task=t,block=b,split=s,seed=seed(b),raw_sha256=RAW[t],hashes=h,npz_sha256=sha(f.read_bytes()),
                     indices=dict(train=tr.tolist(),validation=va.tolist(),test=te.tolist()),
                     counts=dict(train=len(tr),validation=len(va),test=len(te)))
            write(out/f"{t}-{b}.json",row);manifest.append(row)
    write(out/"manifest.json",manifest)
    assert len(manifest)==33
    print("Historical raw fingerprint parity, 33 stratified splits PASS",flush=True)
def get_data(cache,t,b):
    import torch
    f=cache/f"{t}-{b}.npz";meta=json.loads((cache/f"{t}-{b}.json").read_text())
    assert meta["task"]==t and meta["block"]==b and meta["split"]==split(b) and meta["seed"]==seed(b) and meta["raw_sha256"]==RAW[t]
    assert sha(f.read_bytes())==meta["npz_sha256"]
    with np.load(f,allow_pickle=False) as z:
        xy=[(torch.from_numpy(z[k+"_x"].copy()),torch.from_numpy(z[k+"_y"].copy())) for k in ("train","validation","test")]
    assert [fingerprint(x.numpy(),y.numpy()) for x,y in xy]==[meta["hashes"][k] for k in ("train_sha256","validation_sha256","evaluation_sha256")]
    return xy,meta
def validate(r,t,b,arm,steps):
    assert (r["task"],r["seed"],r["arm"],r["pathway"],r["steps"])==(t,seed(b),arm,"joint",steps)
    assert r["status"] in ("complete","representation_infeasible")
    if r["status"]=="complete":
        assert r["data_seed"]==split(b) and r["predictive_constraint"]==EPS[t]
        assert r["step_violations"]==r["violations"]==0 and r["max_risk"]<=.01+1e-12
        assert r["trace"][-1]["step"]==steps
        q=np.asarray(r["terminal_common_cap_law"],float)
        assert q.shape==(3,96) and np.isfinite(q).all() and (q>=0).all()
        np.testing.assert_allclose(q.sum(1),1,atol=1e-8,rtol=0)
        np.testing.assert_allclose(q,r["trace"][-1]["common_cap_law"],atol=1e-12,rtol=0)
        assert np.isfinite([*r["terminal_true_kl"],r["train"]["conditional_nll"],r["test"]["nll"]]).all()
def train_one(job):
    t,b,arm,steps,cache,out=job
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(ROOT/"title_defense"))
    import d1_intervention as d1
    (tr,va,te),meta=get_data(Path(cache),t,b)
    # Same immutable D1 runner, dataset adapter and input dimension only.
    # D1 scores its third partition after training: smoke substitutes validation,
    # never reserved test. The raw smoke result's test field is marked accordingly.
    h=meta["hashes"].copy()
    if b==0:h["evaluation_sha256"]=h["validation_sha256"]
    d1.DIM[t]=SHAPES[t][1]
    d1.data_seed=lambda task,s:split(b)
    d1.independent_data=lambda task,s:(tr,va,va if b==0 else te,dict(h))
    f=Path(d1.run((t,seed(b),arm,"joint",steps,EPS[t],str((Path(out)/"raw").resolve()),True)))
    raw=f.read_bytes();r=json.loads(raw);validate(r,t,b,arm,steps)
    v=dict(protocol="D6-real-v1",task=t,block=b,seed=seed(b),split=split(b),steps=steps,arm=arm,epsilon=EPS[t],
           status=r["status"],raw_sha256=RAW[t],hashes=meta["hashes"],npz_sha256=meta["npz_sha256"],
           raw_record_sha256=sha(raw),run=os.environ.get("GITHUB_RUN_ID"),attempt=os.environ.get("GITHUB_RUN_ATTEMPT"),
           test_scored=b!=0 and r["status"]=="complete",evaluation_partition="validation" if b==0 else "reserved_test")
    if r["status"]=="complete":
        assert r["hashes"]==h
        v.update(law=r["terminal_common_cap_law"],native_joint_kl=sum(r["terminal_true_kl"]),kl_parts=r["terminal_true_kl"],
                 train=r["train"],validation=r["trace"][-1]["validation"],test=r["test"] if b else None,
                 smoke_validation=r["test"] if not b else None,
                 expected_connections=r["trace"][-1]["expected_connections"],physical_connections=r["trace"][-1]["physical_connections"],
                 widths=r["trace"][-1]["widths"],step_checks=r["step_checks"],step_violations=r["step_violations"],max_risk=r["max_risk"])
    else:v["error"]=r["error"]
    write(Path(out)/"endpoints"/f"{t}-{b}-{arm}.json",v)
    print("DONE",t,b,arm,r["status"],flush=True)
def batch(jobs):
    with cf.ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context("spawn"),max_tasks_per_child=1) as pool:
        for f in cf.as_completed([pool.submit(train_one,j) for j in jobs]):f.result()
def preflight(cache,out):
    sys.path.insert(0,str(ROOT/"title_defense"))
    import d1_intervention as d1
    d1.check()
    out.mkdir(parents=True,exist_ok=False)
    for t in TASKS:
        batch([(t,0,a,800,str(cache.resolve()),str(out.resolve())) for a in ARMS])
    rows=[json.loads(p.read_text()) for p in (out/"endpoints").glob("*.json")]
    assert len(rows)==9 and all(r["status"]=="complete" and not r["test_scored"] for r in rows)
    for t in TASKS:
        rr=[r for r in rows if r["task"]==t]
        assert len(rr)==3 and all(r["hashes"]==rr[0]["hashes"] for r in rr)
    write(out/"preflight.json",dict(status="pass",smoke=9,test_scored=False))
def run(t,b,cache,out):
    assert t in TASKS and b in BLOCKS
    out.mkdir(parents=True,exist_ok=False)
    batch([(t,b,a,8000,str(cache.resolve()),str(out.resolve())) for a in ARMS])
    assert len(list((out/"endpoints").glob("*.json")))==3
def summarize(cache,new,out):
    expected={(t,b,a) for t in TASKS for b in BLOCKS for a in ARMS};rows={}
    for f in new.rglob("endpoints/*.json"):
        r=json.loads(f.read_text());k=(r["task"],r["block"],r["arm"])
        assert k in expected and k not in rows and r["protocol"]=="D6-real-v1" and r["steps"]==8000
        t,b,a=k
        m=json.loads((cache/f"{t}-{b}.json").read_text())
        assert (r["seed"],r["split"],r["epsilon"],r["raw_sha256"],r["hashes"],r["npz_sha256"])==(seed(b),split(b),EPS[t],RAW[t],m["hashes"],m["npz_sha256"])
        if r["status"]=="complete":
            q=np.array(r["law"]);assert q.shape==(3,96) and np.isfinite(q).all() and (q>=0).all()
            np.testing.assert_allclose(q.sum(1),1,atol=1e-8,rtol=0)
            assert r["test_scored"] and r["step_violations"]==0 and r["max_risk"]<=.01+1e-12
        else:assert r["status"]=="representation_infeasible"
        rows[k]=r
    pairs=[];contrasts=[]
    for t in TASKS:
        for a in ARMS[1:]:
            group=[]
            for b in BLOCKS:
                f,z=rows.get((t,b,"full")),rows.get((t,b,a))
                p=dict(task=t,block=b,control=a,full_status=f["status"] if f else "missing",control_status=z["status"] if z else "missing")
                if f and z and f["status"]==z["status"]=="complete":
                    tv=float(np.abs(np.array(f["law"])-np.array(z["law"])).sum(1).mean()/2)
                    dkl=f["native_joint_kl"]-z["native_joint_kl"];dn=f["test"]["nll"]-z["test"]["nll"]
                    de=f["expected_connections"]-z["expected_connections"];dp=f["physical_connections"]-z["physical_connections"]
                    both=all(r["train"]["conditional_nll"]<=EPS[t] for r in (f,z))
                    match=both and max(r["test"]["nll"] for r in (f,z))<=EPS[t]+.015 and abs(dn)<=.015
                    p.update(tv=tv,delta_kl=dkl,delta_test_nll=dn,delta_expected=de,delta_physical=dp,
                             both_train_feasible=both,matched_quality=match,useful_kl=match and dkl<0,useful_connections=match and de<0)
                group.append(p)
            pairs+=group;valid=[p for p in group if "tv" in p];matched=[p for p in valid if p["matched_quality"]]
            n=len(valid);k=sum(p["tv"]>.05 for p in valid)
            c=dict(task=t,control=a,registered=10,observed=n,tv_gt_005=k,median_tv=float(np.median([p["tv"] for p in valid])) if n else None,
                   both_train_feasible=sum(p["both_train_feasible"] for p in valid),matched_quality=len(matched),
                   useful_kl=sum(p["useful_kl"] for p in valid),useful_connections=sum(p["useful_connections"] for p in valid),
                   paired_medians={k:float(np.median([p[k] for p in valid])) if n else None for k in ("delta_kl","delta_test_nll","delta_expected","delta_physical")},
                   matched_medians={k:float(np.median([p[k] for p in matched])) if matched else None for k in ("delta_kl","delta_test_nll","delta_expected","delta_physical")})
            # Nominal diagnostics conditional on fixed finite datasets, not population inference.
            # Incomplete contrasts are assigned p=1 for multiplicity only; no inferential result.
            c["p_nominal"]=float(binomtest(k,10,.5,alternative="greater").pvalue) if n==10 else None
            contrasts.append(c)
    prev=0.
    for i,c in enumerate(sorted(contrasts,key=lambda x:x["p_nominal"] if x["p_nominal"] is not None else 1.)):
        prev=max(prev,min(1.,(6-i)*(c["p_nominal"] if c["p_nominal"] is not None else 1.)))
        c["p_holm_nominal"]=prev if c["p_nominal"] is not None else None
    panels=[]
    for t in TASKS:
        for a in ARMS:
            r=[rows[t,b,a] for b in BLOCKS if (t,b,a) in rows and rows[t,b,a]["status"]=="complete"]
            panels.append(dict(task=t,arm=a,registered=10,complete=len(r),train_feasible=sum(v["train"]["conditional_nll"]<=EPS[t] for v in r),
                train_test_feasible=sum(v["train"]["conditional_nll"]<=EPS[t] and v["test"]["nll"]<=EPS[t]+.015 for v in r),
                mean_test_nll=float(np.mean([v["test"]["nll"] for v in r])) if r else None,
                mean_native_joint_kl=float(np.mean([v["native_joint_kl"] for v in r])) if r else None))
    valid=[r for r in rows.values() if r["status"]=="complete"]
    report=dict(protocol="D6-real-v1",run=os.environ.get("GITHUB_RUN_ID"),registered=90,reused=0,recorded=len(rows),completed=len(valid),
                missing=[list(k) for k in sorted(expected-set(rows))],scientific_failures=[list(k) for k,r in rows.items() if r["status"]!="complete"],
                step_checks=sum(r["step_checks"] for r in valid),step_violations=sum(r["step_violations"] for r in valid),
                max_risk=max((r["max_risk"] for r in valid),default=None),panels=panels,contrasts=contrasts,pairs=pairs,
                notes="Repeated stratified splits of fixed empirical datasets; nominal binomial diagnostics only under independent seed-block model. Matched-quality conditional comparisons descriptive, no equivalence or population claim.")
    write(out/"summary.json",report);write(out/"endpoints.json",[rows[k] for k in sorted(rows)])
    print(json.dumps({k:v for k,v in report.items() if k!="pairs"},indent=2),flush=True)
    if expected-set(rows):raise RuntimeError("Incomplete grid; partial summary retained")
def main():
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest="cmd",required=True)
    a=sp.add_parser("prepare");a.add_argument("--out",type=Path,required=True)
    a=sp.add_parser("preflight");a.add_argument("--cache",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a=sp.add_parser("run");a.add_argument("--task",choices=TASKS,required=True);a.add_argument("--block",type=int,required=True);a.add_argument("--cache",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a=sp.add_parser("summarize");a.add_argument("--cache",type=Path,required=True);a.add_argument("--new",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.cmd=="prepare":prepare(a.out)
    elif a.cmd=="preflight":preflight(a.cache,a.out)
    elif a.cmd=="run":run(a.task,a.block,a.cache,a.out)
    else:summarize(a.cache,a.new,a.out)
if __name__=="__main__":main()

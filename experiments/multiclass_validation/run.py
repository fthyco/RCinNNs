"""MC1: categorical confirmation with locked fixed and logistic baselines."""
import argparse,importlib.util,sys,json,time,traceback,hashlib,math,gzip,struct
from pathlib import Path
from statistics import mean,median
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("mc_e073",ROOT/"experiments/generalization/development/categorical_diagnostic.py")
adapter=importlib.util.module_from_spec(spec);sys.modules[spec.name]=adapter;spec.loader.exec_module(adapter)
import torch,numpy as np
from torch.nn import functional as F
from sklearn.datasets import load_digits,load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from diva.model import normal_kl
from diva.multilayer import FLOOR,generator
from diva.optimization import DualConstraint
from diva.data import dataset_fingerprint
c=adapter.c;mc=adapter.mc
TASKS=("Digits10","Wine3","FashionMNIST")
TARGET=.15
CONFIGS=("rcl","bayes8","bayes16","bayes24","bayes48","logistic01","logistic1","logistic10")
FILES={"train-images-idx3-ubyte.gz":"8d4fb7e6c68d591d4c3dfef9ec88bf0d","train-labels-idx1-ubyte.gz":"25c81989df183df01b3e8a0aad5dffbe","t10k-images-idx3-ubyte.gz":"bef4ecab320f06d8554ea6380940ec79","t10k-labels-idx1-ubyte.gz":"bb300cfdad3c16e7a12a480ee83cd310"}
def write(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
def read_idx(path):
    payload=path.read_bytes();assert hashlib.md5(payload).hexdigest()==FILES[path.name]
    b=gzip.decompress(payload);magic,n=struct.unpack(">II",b[:8])
    if magic==2051:
        h,w=struct.unpack(">II",b[8:16]);assert h==w==28
        return np.frombuffer(b[16:],dtype=np.uint8).reshape(n,784)
    assert magic==2049
    return np.frombuffer(b[8:],dtype=np.uint8).reshape(n)
def data(task,seed,folder):
    if task=="FashionMNIST":
        x=read_idx(folder/"train-images-idx3-ubyte.gz");y=read_idx(folder/"train-labels-idx1-ubyte.gz")
        xt=read_idx(folder/"t10k-images-idx3-ubyte.gz");yt=read_idx(folder/"t10k-labels-idx1-ubyte.gz")
        assert x.shape==(60000,784) and xt.shape==(10000,784)
        pool,_=train_test_split(np.arange(len(y)),train_size=8000,stratify=y,random_state=seed)
        tr,va=train_test_split(pool,test_size=2000,stratify=y[pool],random_state=seed+1)
        te,_=train_test_split(np.arange(len(yt)),train_size=2000,stratify=yt,random_state=seed+2)
        # Fixed, explicit 2x2 average pooling to 196 features; not full-resolution vision.
        x=x.reshape(-1,14,2,14,2).mean((2,4)).reshape(-1,196)
        xt=xt.reshape(-1,14,2,14,2).mean((2,4)).reshape(-1,196)
    else:
        d=load_digits() if task=="Digits10" else load_wine();x=d.data;y=d.target
        dev,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=seed)
        tr,va=train_test_split(dev,test_size=.2,stratify=y[dev],random_state=seed+1)
        xt,yt=x,y
    scaler=StandardScaler().fit(x[tr])
    def xy(x,y,i):return torch.tensor(scaler.transform(x[i]),dtype=torch.float64),torch.tensor(y[i].astype(np.int64),dtype=torch.long)
    sets=(xy(x,y,tr),xy(x,y,va),xy(xt,yt,te))
    h={k:dataset_fingerprint(*v) for k,v in zip(("train_sha256","validation_sha256","evaluation_sha256"),sets)}
    return sets,h,dict(train=tr.tolist(),validation=va.tolist(),test=te.tolist(),input_dim=sets[0][0].shape[1],classes=len(np.unique(y)))
def nconn(d,k,w):return d*w[0]+sum(a*b for a,b in zip(w,w[1:]))+k*w[-1]
def train_rcl(a,sets,h,d,k):
    counters=adapter.install();g=c.g;g.classes=lambda task:k
    # Use train/validation only during fitting; held-out data stays outside engine.
    g.g3.data=lambda task,seed:(sets[0],sets[1],None,h)
    holder={};orig=g.g3.snap
    def snap(m,opt,method):
        v=orig(m,opt,method);holder["model"]=m;return v
    native=a.out/"native";native.mkdir();g.ROOT=native
    with patch.object(g.g3,"snap",snap):
        g.run((a.task,a.seed,"400",a.steps,"after","no_rb",TARGET))
    raw=json.loads(next(native.glob(f"{a.task}_{a.seed}_no_rb_{a.steps}.json")).read_text())
    assert raw["hashes"]==h and raw["step_violations"]==0
    m=holder["model"];last=raw["trace"][-1];w=list(m.widths)
    assert last["physical_connections"]==nconn(d,k,w)
    return dict(train=raw["train"],validation=last["validation"],connections=last["physical_connections"],widths=w,joint_kl=sum(last["kl"]),expected_connections=last["expected_connections"],risk_checks=raw["step_checks"],risk_violations=raw["step_violations"],forward_proxy=raw["work"],proposal_work=raw["proposal_work"],mc_counters=counters),m
def train_fixed(a,sets,d,k):
    w=int(a.config[5:]);m=mc.Model(a.seed,w,96,input_dim=d,output_dim=k);m.mode="scheduled"
    opt=torch.optim.Adam([dict(params=m.mu,lr=.005),dict(params=m.rho,lr=.003)])
    dual=DualConstraint(target=TARGET);x,y=sets[0];S=8;ds=torch.tensor(m.widths).expand(S,-1);work=0;trace=[]
    def kl():return sum(normal_kl(p,F.softplus(r)+FLOOR).sum() for p,r in zip(m.mu,m.rho))
    for t in range(1,a.steps+1):
        ids=torch.randperm(len(y),generator=generator(a.seed+300000+t))[:32]
        opt.zero_grad(set_to_none=True)
        fit=mc.losses(m.logits(x[ids],ds,m.draws(8000000+a.seed+t,S)),y[ids]).mean()
        obj=dual.multiplier*len(y)*fit+kl();obj.backward()
        if not torch.isfinite(obj) or any(v.grad is None or not torch.isfinite(v.grad).all() for v in list(m.mu)+list(m.rho)):raise FloatingPointError("nonfinite fixed baseline")
        opt.step();dual.observe_train_nll(float(fit.detach()));work+=len(ids)*S*nconn(d,k,[w]*3)
        if t%400==0:trace.append(dict(step=t,validation=mc.evaluate(m,sets[1],919191+a.seed,"fixed"),joint_kl=float(kl().detach()),work=work,multiplier=dual.multiplier))
    write(a.out/"fixed_trace.json",trace)
    return dict(train=mc.evaluate(m,sets[0],555+a.seed,"fixed"),validation=trace[-1]["validation"],connections=nconn(d,k,[w]*3),widths=[w]*3,joint_kl=float(kl().detach()),forward_proxy=work),m
def logistic_eval(m,xy):
    x,y=xy;p=torch.from_numpy(m.predict_proba(x.numpy())).double()
    return mc.metrics(p,y,float(-p.gather(1,y[:,None]).clamp_min(1e-300).log().mean()))
def train_logistic(a,sets,d,k):
    C={"logistic01":.1,"logistic1":1.,"logistic10":10.}[a.config]
    x,y=sets[0];m=LogisticRegression(C=C,max_iter=1000,random_state=a.seed).fit(x.numpy(),y.numpy())
    return dict(train=logistic_eval(m,sets[0]),validation=logistic_eval(m,sets[1]),connections=d*k,widths=[],joint_kl=None,iterations=m.n_iter_.tolist()),m
def run(a):
    if a.phase=="smoke":assert a.block==1 and a.config in ("rcl","bayes8","logistic1");split,seed,steps=20261600,10199,800
    elif a.phase=="development":assert a.block in (1,2);split,seed,steps=20261600+a.block,10200+a.block,8000
    else:
        assert 1<=a.block<=5 and a.lock and a.config in ("rcl","bayes","logistic")
        lock=json.loads(a.lock.read_text());assert lock["protocol"]=="MC1-v1" and not lock["test_scored"]
        if a.config!="rcl":a.config=lock["selected"][a.task][a.config]["config"]
        split,seed,steps=20261700+a.block,10300+a.block,8000
    a.seed=seed;a.steps=steps;a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(seed)
    meta=dict(protocol="MC1-v1",phase=a.phase,task=a.task,config=a.config,block=a.block,split=split,seed=seed,steps=steps,epsilon=TARGET,stable_pin="7b5e935293344544c45cb7da4ff1fb8499fbdab7",test_scored=False,lock_sha256=hashlib.sha256(a.lock.read_bytes()).hexdigest() if a.lock else None)
    started=time.perf_counter()
    try:
        sets,h,dm=data(a.task,split,a.data_dir);meta.update(hashes=h,input_dim=dm["input_dim"],classes=dm["classes"]);write(a.out/"data_manifest.json",dict(hashes=h,**dm))
        d,k=dm["input_dim"],dm["classes"]
        if a.config=="rcl":r,m=train_rcl(a,sets,h,d,k)
        elif a.config.startswith("bayes"):r,m=train_fixed(a,sets,d,k)
        else:r,m=train_logistic(a,sets,d,k)
        record=dict(meta,**r,status="completed",train_feasible=r["train"]["conditional_nll"]<=TARGET,wall_seconds=time.perf_counter()-started)
        write(a.out/"selection.json",record)
        if a.phase=="confirmation":
            t=logistic_eval(m,sets[2]) if a.config.startswith("logistic") else mc.evaluate(m,sets[2],970000+seed,"DIVA-current" if a.config=="rcl" else "fixed",256)
            record.update(test=t,test_scored=True)
        write(a.out/"record.json",record)
        print("MC1_RECORD",json.dumps(record,allow_nan=False),flush=True)
    except Exception as e:
        write(a.out/"failure.json",dict(meta,status="failed",error=repr(e),traceback=traceback.format_exc()));raise
def load(root,phase):
    rec={}
    for p in root.rglob("record.json"):
        r=json.loads(p.read_text());assert r["protocol"]=="MC1-v1"
        if r["phase"]!=phase:continue
        k=(r["task"],r["block"],r["config"]);assert k not in rec;rec[k]=r
    return rec
def failures(root,phase):
    fail={}
    for p in root.rglob("failure.json"):
        r=json.loads(p.read_text());assert r["protocol"]=="MC1-v1" and r["phase"]==phase
        k=(r["task"],r["block"],r["config"]);assert k not in fail;fail[k]=r
    return fail
def lock(a):
    rec=load(a.records,"development");fail=failures(a.records,"development")
    expected={(t,b,c) for t in TASKS for b in (1,2) for c in CONFIGS}
    assert not set(rec)&set(fail) and set(rec)|set(fail)==expected
    assert all(not v["test_scored"] for v in rec.values())
    assert all("RepresentationInfeasible" in v["error"] and v["config"]=="rcl" for v in fail.values())
    selected={}
    for t in TASKS:
        selected[t]={}
        for b in (1,2):
            rs=[v for k,v in rec.items() if k[:2]==(t,b)]
            assert rs and all(v["hashes"]==rs[0]["hashes"] for v in rs)
        for family in ("bayes","logistic"):
            pool=[x for x in CONFIGS if x.startswith(family)]
            def rank(config):
                rs=[rec[t,b,config] for b in (1,2)];good=[v for v in rs if v["validation"]["nll"]<=TARGET]
                return (-len(good),median(v["connections"] for v in good) if good else float("inf"),mean(v["validation"]["nll"] for v in rs),config)
            best=min(pool,key=rank);selected[t][family]=dict(config=best,eligible_blocks=-rank(best)[0],ranking=[dict(config=x,eligible_blocks=-rank(x)[0],mean_validation_nll=rank(x)[2]) for x in sorted(pool,key=rank)])
    write(a.out,dict(protocol="MC1-v1",test_scored=False,selected=selected,development_completed=len(rec),development_failures=list(fail.values())))
    print("MC1_LOCK",json.dumps(selected),flush=True)
def summary(a):
    rec=load(a.records,"confirmation");fail=failures(a.records,"confirmation");lock=json.loads(a.lock.read_text())
    expected={(t,b,config) for t in TASKS for b in range(1,6) for config in ("rcl",lock["selected"][t]["bayes"]["config"],lock["selected"][t]["logistic"]["config"])}
    assert not set(rec)&set(fail) and set(rec)|set(fail)==expected
    assert all(v["test_scored"] and v["lock_sha256"]==hashlib.sha256(a.lock.read_bytes()).hexdigest() for v in rec.values())
    rows=[]
    for t in TASKS:
        for b in range(1,6):
            arms={f:rec.get((t,b,"rcl" if f=="rcl" else lock["selected"][t][f]["config"])) for f in ("rcl","bayes","logistic")}
            rs=[v for v in arms.values() if v];assert rs and all(v["hashes"]==rs[0]["hashes"] for v in rs)
            row=dict(task=t,block=b,arms=arms,comparisons={})
            for f in ("bayes","logistic"):
                x,y=arms["rcl"],arms[f];v=dict(success=False)
                if x and y:
                    gap=x["test"]["nll"]-y["test"]["nll"]
                    v.update(nll_gap=gap,capacity_reduction=1-x["connections"]/y["connections"],success=bool(max(x["test"]["nll"],y["test"]["nll"])<=TARGET+.015 and gap<=.015 and x["connections"]<y["connections"]))
                row["comparisons"][f]=v
            rows.append(row)
    by={}
    for t in TASKS:
        rr=[v for v in rows if v["task"]==t];by[t]={"rcl_completed":sum(v["arms"]["rcl"] is not None for v in rr),"rcl_train_feasible":sum(bool(v["arms"]["rcl"] and v["arms"]["rcl"]["train_feasible"]) for v in rr)}
        for f in ("bayes","logistic"):
            vv=[v["comparisons"][f] for v in rr];pairs=[v for v in vv if "nll_gap" in v]
            by[t][f]=dict(successes=sum(v["success"] for v in vv),denominator=5,paired=len(pairs),mean_test_nll_gap=mean(v["nll_gap"] for v in pairs) if pairs else None,median_capacity_reduction=median(v["capacity_reduction"] for v in pairs) if pairs else None)
    out=dict(protocol="MC1-v1",expected=45,completed=len(rec),failed=len(fail),by_dataset=by,blocks=rows,failures=list(fail.values()))
    write(a.out,out);print("MC1_SUMMARY",json.dumps({k:v for k,v in out.items() if k not in ("blocks","failures")}),flush=True)
    if any("RepresentationInfeasible" not in r["error"] for r in fail.values()):raise SystemExit("Non-scientific failure retained")
if __name__=="__main__":
    p=argparse.ArgumentParser();s=p.add_subparsers(dest="cmd",required=True)
    a=s.add_parser("run");a.add_argument("--phase",choices=("smoke","development","confirmation"),required=True);a.add_argument("--task",choices=TASKS,required=True);a.add_argument("--config",choices=(*CONFIGS,"bayes","logistic"),required=True);a.add_argument("--block",type=int,default=1);a.add_argument("--lock",type=Path);a.add_argument("--data-dir",type=Path,default=Path("fashion"));a.add_argument("--out",type=Path,required=True);a.set_defaults(fn=run)
    a=s.add_parser("check");a.add_argument("--out",type=Path,required=True);a.set_defaults(fn=lambda a:adapter.check(a.out))
    a=s.add_parser("lock");a.add_argument("--records",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a.set_defaults(fn=lock)
    a=s.add_parser("summarize");a.add_argument("--records",type=Path,required=True);a.add_argument("--lock",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a.set_defaults(fn=summary)
    a=p.parse_args();a.fn(a)

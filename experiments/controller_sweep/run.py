"""CS1: tuned fixed multiplier vs adaptive controller; same epsilon gates."""
import argparse,importlib.util,sys,json,math,time,traceback,hashlib
from pathlib import Path
from statistics import median,mean
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("cs_p1",ROOT/"experiments/contribution_isolation/run.py")
p1=importlib.util.module_from_spec(spec);sys.modules[spec.name]=p1;spec.loader.exec_module(p1)
import torch
c=p1.p.stable;g=c.g
Original=g.DualConstraint
TARGET=.15;TOL=.015
FIXED=("1","2","3","5","10","20","30","50","75","100")
CONFIGS=("adaptive",*FIXED)
def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
def controller(config):
    if config=="adaptive":return Original
    value=float(config)
    class Fixed(Original):
        @property
        def multiplier(self):return value
    return Fixed
def preflight():
    original=Original(target=TARGET)
    for config in FIXED:
        fixed=controller(config)(target=TARGET)
        reference=Original(target=TARGET)
        for nll in (.69,.2,.1,.15,.04,.33):
            fixed.observe_train_nll(nll);reference.observe_train_nll(nll)
            assert fixed.ema==reference.ema and fixed.log_lambda==reference.log_lambda
            assert fixed.multiplier==float(config)
    assert original.multiplier==1.
def run(a):
    smoke=a.phase=="smoke"
    if smoke:
        assert a.block==1 and a.config in ("adaptive","1","100")
        data_seed,seed,steps=14009999,9799,800
    elif a.phase=="development":
        assert a.block in (1,2) and a.config in CONFIGS
        data_seed,seed,steps=14010000+a.block,10000+a.block,32000
    else:
        assert 1<=a.block<=10 and a.lock and a.config in ("adaptive","fixed")
        lock=json.loads(a.lock.read_text());assert lock["protocol"]=="CS1-v1" and not lock["test_scored"]
        if a.config=="fixed":a.config=lock["selected_fixed"]
        data_seed,seed,steps=14011000+a.block,10100+a.block,32000
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(seed)
    meta=dict(protocol="CS1-v1",stable_pin="7b5e935293344544c45cb7da4ff1fb8499fbdab7",phase=a.phase,block=a.block,config=a.config,data_seed=data_seed,model_seed=seed,steps=steps,target=TARGET,test_scored=False,lock_sha256=hashlib.sha256(a.lock.read_bytes()).hexdigest() if a.lock else None)
    start=time.perf_counter()
    try:
        preflight()
        splits=p1.p.spiral_block(data_seed)
        hashes={k:p1.p.dataset_fingerprint(*v) for k,v in zip(("train_sha256","validation_sha256","evaluation_sha256"),splits)}
        keep=a.phase=="confirmation";p1.TARGET=TARGET
        with patch.object(g,"DualConstraint",controller(a.config)):
            rows,models,details=p1.train_rcl(splits,hashes,seed,steps,out/"native",False,keep)
        raw=json.loads(next((out/"native").glob("SpiralHard_*.json")).read_text())
        assert len(rows)==len(raw["trace"])==steps//400
        if a.config!="adaptive":
            assert all(r["multiplier"]==float(a.config) for r in raw["constraint_trace"])
        for row,r in zip(rows,raw["trace"]):
            row.update(joint_kl=sum(r["kl"]),expected_connections=r["expected_connections"],work=r["work"],proposal_work=r["proposal_work"])
        terminal=rows[-1]
        feasible=details["train"]["conditional_nll"]<=TARGET
        record=dict(meta,status="completed",hashes=hashes,rows=rows,terminal=terminal,details=details,train_feasible=feasible,wall_seconds=time.perf_counter()-start,constraint_trace=raw["constraint_trace"])
        write(out/"selection.json",record)
        if keep:
            assert len(models)==len(rows)
            record.update(test_scored=True,test=p1.tss.score("rcl",models[-1],splits[2],seed))
        write(out/"record.json",record)
        print("CS1_RECORD",json.dumps({**meta,"status":"completed","terminal":terminal,"train_feasible":feasible,"train":details["train"],"test":record.get("test")}),flush=True)
    except Exception as exc:
        write(out/"failure.json",dict(meta,status="failed",error=repr(exc),traceback=traceback.format_exc()));raise
def load(root,phase):
    records={}
    for f in root.rglob("record.json"):
        r=json.loads(f.read_text());assert r["protocol"]=="CS1-v1"
        if r["phase"]!=phase:continue
        k=(r["block"],r["config"]);assert k not in records;records[k]=r
    return records
def lock(a):
    rec=load(a.records,"development")
    expected={(b,c) for b in (1,2) for c in CONFIGS}
    assert set(rec)<=expected and all(not r["test_scored"] for r in rec.values())
    fail={}
    for f in a.records.rglob("failure.json"):
        r=json.loads(f.read_text());assert r["protocol"]=="CS1-v1" and r["phase"]=="development"
        k=(r["block"],r["config"]);assert k not in fail and k not in rec;fail[k]=r
        assert "RepresentationInfeasible" in r["error"],"non-scientific failure must be investigated before lock"
    assert set(rec)|set(fail)==expected
    for b in (1,2):
        avail=[r for k,r in rec.items() if k[0]==b]
        assert avail and all(r["hashes"]==avail[0]["hashes"] for r in avail)
    def rank(config):
        rs=[rec[b,config] for b in (1,2) if (b,config) in rec]
        good=[r for r in rs if r["train_feasible"] and r["terminal"]["nll"]<=TARGET]
        return (-len(good),median(r["terminal"]["joint_kl"] for r in good) if good else float("inf"),-len(rs),mean(r["terminal"]["nll"] for r in rs) if rs else float("inf"),float(config))
    best=min(FIXED,key=rank)
    write(a.out,dict(protocol="CS1-v1",test_scored=False,selected_fixed=best,development_completed=len(rec),development_failures=list(fail.values()),ranking=[dict(config=x,jointly_eligible=-rank(x)[0],completed=-rank(x)[2]) for x in sorted(FIXED,key=rank)]))
    print("CS1_LOCK",best,flush=True)
def summarize(a):
    rec=load(a.records,"confirmation");lock=json.loads(a.lock.read_text());cfg=lock["selected_fixed"]
    expected={(b,c) for b in range(1,11) for c in ("adaptive",cfg)}
    assert set(rec)<=expected
    fail={}
    for f in a.records.rglob("failure.json"):
        r=json.loads(f.read_text());k=(r["block"],r["config"]);assert k not in fail and k not in rec;fail[k]=r
    assert set(rec)|set(fail)==expected
    lock_sha=hashlib.sha256(a.lock.read_bytes()).hexdigest()
    assert all(r["lock_sha256"]==lock_sha and r["test_scored"] for r in rec.values())
    rows=[]
    for b in range(1,11):
        l,r=rec.get((b,"adaptive")),rec.get((b,cfg));row=dict(block=b,success=False,arms={k:None if z is None else {i:z[i] for i in ("terminal","train_feasible","details","test","wall_seconds")} for k,z in (("adaptive",l),("fixed",r))})
        if l and r:
            assert l["hashes"]==r["hashes"]
            x,y=l["terminal"],r["terminal"];tx,ty=l["test"],r["test"]
            row.update(jointly_feasible=l["train_feasible"] and r["train_feasible"],kl_gap=x["joint_kl"]-y["joint_kl"],capacity_reduction=1-x["connections"]/y["connections"],test_nll_gap=tx["nll"]-ty["nll"],success=bool(l["train_feasible"] and r["train_feasible"] and max(tx["nll"],ty["nll"])<=TARGET+TOL and tx["nll"]-ty["nll"]<=TOL and x["joint_kl"]<y["joint_kl"]))
        rows.append(row)
    paired=[r for r in rows if "kl_gap" in r]
    summary=dict(protocol="CS1-v1",fixed_config=cfg,expected=20,completed=len(rec),failed=len(fail),train_feasible={c:sum(r["train_feasible"] for k,r in rec.items() if k[1]==c) for c in ("adaptive",cfg)},successes=sum(r["success"] for r in rows),denominator=10,median_capacity_reduction=median(r["capacity_reduction"] for r in paired) if paired else None,mean_test_nll_gap=mean(r["test_nll_gap"] for r in paired) if paired else None,mean_joint_kl_gap=mean(r["kl_gap"] for r in paired) if paired else None,blocks=rows,failures=list(fail.values()))
    write(a.out,summary);print("CS1_SUMMARY",json.dumps({k:v for k,v in summary.items() if k not in ("blocks","failures")}),flush=True)
    if any("RepresentationInfeasible" not in r["error"] for r in fail.values()):raise SystemExit("Non-scientific failure retained; investigate")
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="cmd",required=True)
    a=sub.add_parser("run");a.add_argument("--phase",choices=("smoke","development","confirmation"),required=True);a.add_argument("--config",choices=(*CONFIGS,"fixed"),required=True);a.add_argument("--block",type=int,default=1);a.add_argument("--lock",type=Path);a.add_argument("--out",type=Path,required=True);a.set_defaults(fn=run)
    a=sub.add_parser("lock");a.add_argument("--records",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a.set_defaults(fn=lock)
    a=sub.add_parser("summarize");a.add_argument("--records",type=Path,required=True);a.add_argument("--lock",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a.set_defaults(fn=summarize)
    a=p.parse_args();a.fn(a)

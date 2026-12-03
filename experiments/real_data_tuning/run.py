"""RT1: dataset-specific AWN-C tuning with validation-only locks."""
import argparse,importlib.util,sys,json,math,time,traceback,hashlib
from pathlib import Path
from types import SimpleNamespace
from statistics import median,mean
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("rt_p2",ROOT/"experiments/real_data_validation/run.py")
p2=importlib.util.module_from_spec(spec);sys.modules[spec.name]=p2;spec.loader.exec_module(p2)
import torch
TASKS=("BreastCancer","WineCultivarBinary","Digits9Rare","Spambase")
TARGETS=(.15,.30,.50)
CONFIGS={"s1_r6_lr01":(1.,"relu6",.01),"s1_r_lr01":(1.,"relu",.01),"s100_r6_lr01":(100.,"relu6",.01),"s100_r_lr01":(100.,"relu",.01),"s1_r6_lr003":(1.,"relu6",.003),"s100_r_lr003":(100.,"relu",.003)}
PIN="7b5e935293344544c45cb7da4ff1fb8499fbdab7"
def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
def train_awn(a,tr,va,h):
    p1=p2.p1;scale,activation,lr=CONFIGS[a.config];d,n=tr[0].shape[1],len(tr[1])
    def init(campaign,act):
        fn=p2.awn_initializer(campaign,act,d,n)
        def configured(seed):
            m,opt,loss,cfg=fn(seed)
            for group in opt.param_groups:group["lr"]=lr
            return m,opt,loss,cfg
        return configured
    def counts(w,method):
        hidden=d*w[0]+w[0]*w[1]+w[1]*w[2]
        return hidden+2*w[2],hidden
    p1.TARGET=a.epsilon
    with patch.dict(p1.AWN_CONFIGS,{a.config:("awn",scale,activation)}),patch.object(p1.tss,"initialize_from",init),patch.object(p1,"counts",counts):
        rows,models,details=p1.train_awn((tr,va,None),a.seed,a.steps,a.config,a.campaign.resolve(),True,True)
    assert len(rows)==len(models) and rows[-1]["step"]==a.steps
    m=models[-1];train=p2.eval_awn(m,tr);val=p2.eval_awn(m,va)
    w=[len(q) for q in m.qW_probs];physical,hidden=counts(w,"awn")
    assert physical==rows[-1]["connections"]
    write(a.out/"awn_trace.json",dict(trace=rows,hashes=h,details=details))
    return dict(train=train,validation=val,physical_connections=physical,hidden_connections=hidden,widths=w,native_ce_target_met=train["native_ce"]<=a.epsilon,lambda_final=rows[-1]["lambda_next"]),m
def run(a):
    if a.phase=="smoke":
        assert a.block==1 and a.epsilon==.15;a.split,a.seed,a.steps=20261400,9799,800
    elif a.phase=="development":
        assert 1<=a.block<=2 and a.method=="awn_c";a.split,a.seed,a.steps=20261400+a.block,9800+a.block,8000
    else:
        assert 1<=a.block<=5 and a.lock;a.split,a.seed,a.steps=20261500+a.block,9900+a.block,8000
        lock=json.loads(a.lock.read_text());assert lock["protocol"]=="RT1-v1" and lock["test_scored"] is False and a.config is None
        if a.method=="awn_c":a.config=lock["selected"][a.task][str(a.epsilon)]["config"]
    assert (a.config in CONFIGS) if a.method=="awn_c" else (a.config is None)
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);a.out=out
    torch.set_num_threads(1);torch.manual_seed(a.seed)
    meta=dict(protocol="RT1-v1",stable_pin=PIN,phase=a.phase,task=a.task,block=a.block,method=a.method,config=a.config,epsilon=a.epsilon,split=a.split,seed=a.seed,steps=a.steps,test_scored=False,lock_sha256=hashlib.sha256(a.lock.read_bytes()).hexdigest() if a.lock else None)
    start=time.perf_counter()
    try:
        tr,va,te,h,dm=p2.data(a.task,a.split);meta.update(hashes=h,raw_sha256=dm["raw_sha256"])
        write(out/"data_manifest.json",dict(hashes=h,**dm))
        if a.method=="awn_c":r,m=train_awn(a,tr,va,h);kind="awn"
        else:r,m,kind=p2.train_rcl(a,tr,va,h)
        row=dict(meta,**r,status="completed",wall_seconds=time.perf_counter()-start)
        write(out/"selection.json",row)
        if a.phase=="confirmation":
            test=p2.eval_awn(m,te) if kind=="awn" else p2.g1.evaluate(m,te,970000+a.seed,kind,256)
            row.update(test=test,test_scored=True)
        write(out/"record.json",row)
        print("RT1_RECORD",json.dumps(row,allow_nan=False),flush=True)
    except Exception as e:
        write(out/"failure.json",dict(meta,status="failed",error=repr(e),traceback=traceback.format_exc()));raise
def load(root,phase):
    rows={}
    for f in root.rglob("record.json"):
        r=json.loads(f.read_text());assert r["protocol"]=="RT1-v1"
        if r["phase"]!=phase:continue
        k=(r["task"],r["epsilon"],r["block"],r["method"],r["config"]);assert k not in rows;rows[k]=r
    return rows
def lock(a):
    rec=load(a.records,"development")
    expected={(t,e,b,"awn_c",c) for t in TASKS for e in TARGETS for b in (1,2) for c in CONFIGS}
    assert set(rec)==expected and all(not v["test_scored"] for v in rec.values())
    selected={}
    for t in TASKS:
        selected[t]={}
        for e in TARGETS:
            for b in (1,2):
                assert all(rec[t,e,b,"awn_c",c]["hashes"]==rec[t,e,b,"awn_c",next(iter(CONFIGS))]["hashes"] for c in CONFIGS)
            def rank(c):
                rs=[rec[t,e,b,"awn_c",c] for b in (1,2)]
                good=[r for r in rs if r["validation"]["nll"]<=e]
                return (-len(good),median(r["physical_connections"] for r in good) if good else float("inf"),mean(r["validation"]["nll"] for r in rs),c)
            best=min(CONFIGS,key=rank)
            selected[t][str(e)]=dict(config=best,eligible_blocks=-rank(best)[0],all_configs=[dict(config=c,eligible_blocks=-rank(c)[0],mean_validation_nll=rank(c)[2]) for c in sorted(CONFIGS,key=rank)])
    write(a.out,dict(protocol="RT1-v1",test_scored=False,development_records=len(rec),selected=selected))
    print("RT1_LOCK",json.dumps(selected),flush=True)
def summarize(a):
    rec=load(a.records,"confirmation");lock=json.loads(a.lock.read_text());rows=[]
    expected_lock=hashlib.sha256(a.lock.read_bytes()).hexdigest()
    assert all(r["lock_sha256"]==expected_lock and r["test_scored"] for r in rec.values())
    for t in TASKS:
        for e in TARGETS:
            cfg=lock["selected"][t][str(e)]["config"]
            for b in range(1,6):
                l=rec.get((t,e,b,"rcl",None));r=rec.get((t,e,b,"awn_c",cfg))
                row=dict(task=t,epsilon=e,block=b,config=cfg,success=False,arms={k:None if v is None else {i:v[i] for i in ("train","validation","test","physical_connections","widths","wall_seconds")} for k,v in (("rcl",l),("awn_c",r))})
                if l and r:
                    assert l["hashes"]==r["hashes"]
                    gap=l["test"]["nll"]-r["test"]["nll"]
                    # P2-like directional economy (not equivalence); report absolute ceiling view separately.
                    row.update(nll_gap=gap,reduction=1-l["physical_connections"]/r["physical_connections"],rcl_train_feasible=l["train"]["conditional_nll"]<=e,awn_native_ce_feasible=r["train"]["native_ce"]<=e,success=gap<=.015 and l["physical_connections"]<r["physical_connections"],quality_ceiling_success=max(l["test"]["nll"],r["test"]["nll"])<=e+.015 and gap<=.015 and l["physical_connections"]<r["physical_connections"])
                rows.append(row)
    pairs=[r for r in rows if "reduction" in r]
    summary=dict(protocol="RT1-v1",expected=120,completed=len(rec),paired_completed=len(pairs),denominator=60,successes=sum(r["success"] for r in rows),absolute_ceiling_successes=sum(r.get("quality_ceiling_success",False) for r in rows),median_reduction=median(r["reduction"] for r in pairs) if pairs else None,mean_test_nll_gap=mean(r["nll_gap"] for r in pairs) if pairs else None,by_dataset={t:dict(successes=sum(r["success"] for r in rows if r["task"]==t),denominator=15) for t in TASKS},blocks=rows,failures=[json.loads(f.read_text()) for f in a.records.rglob("failure.json")])
    write(a.out,summary);print("RT1_SUMMARY",json.dumps({k:v for k,v in summary.items() if k not in ("blocks","failures")}),flush=True)
    if len(rec)!=120:raise SystemExit("Incomplete matrix; partial evidence retained")
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="cmd",required=True)
    a=sub.add_parser("run");a.add_argument("--phase",choices=("smoke","development","confirmation"),required=True);a.add_argument("--task",choices=TASKS,required=True);a.add_argument("--epsilon",choices=TARGETS,type=float,required=True);a.add_argument("--method",choices=("rcl","awn_c"),required=True);a.add_argument("--config",choices=CONFIGS);a.add_argument("--block",type=int,default=1);a.add_argument("--campaign",type=Path,default=Path("campaign"));a.add_argument("--lock",type=Path);a.add_argument("--out",type=Path,required=True);a.set_defaults(fn=run)
    a=sub.add_parser("lock");a.add_argument("--records",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a.set_defaults(fn=lock)
    a=sub.add_parser("summarize");a.add_argument("--records",type=Path,required=True);a.add_argument("--lock",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a.set_defaults(fn=summarize)
    a=p.parse_args();a.fn(a)

"""P3-v1: validation-selected finite-budget frontier with timed checkpoints."""
import argparse, importlib.util, inspect, json, math, os, platform, sys, time, traceback
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("p3_p1",ROOT/"experiments/contribution_isolation/run.py")
p1=importlib.util.module_from_spec(spec);sys.modules[spec.name]=p1;spec.loader.exec_module(p1)
import torch,numpy as np
TARGETS=(.15,.30,.50)
ARMS=("rcl","awn_c1","awn_c100","awn_best")
BUDGETS={**{f"updates_{v}":("step",v) for v in (8000,16000,32000)},
         **{f"cpu_{v}":("cpu_seconds",v) for v in (60,120,240)}}
QUALITY=(.05,.10,.15,.20,.30,.50)
CAPACITY=(128,512,2048,8192,32768)
def write(p,o):p.write_text(json.dumps(o,indent=2,allow_nan=False)+"\n")
def choose(rows,budget,kind,limit):
    field,cap=BUDGETS[budget]
    pool=[r for r in rows if r[field]<=cap and (r["nll"]<=limit if kind=="quality" else r["connections"]<=limit)]
    if not pool:return None
    return min(pool,key=(lambda r:(r["connections"],r["nll"],r["step"])) if kind=="quality" else (lambda r:(r["nll"],r["connections"],r["step"])))
def timed_function(fn,needle,replacement,marks):
    src=inspect.getsource(fn)
    assert src.count(needle)==1,(fn.__name__,needle)
    env=dict(p1.__dict__)
    c0,w0=time.process_time(),time.perf_counter()
    env["p3_mark"]=lambda:marks.append((time.process_time()-c0,time.perf_counter()-w0))
    exec(compile(src.replace(needle,replacement),"<P3 timing instrumentation>","exec"),env)
    return env[fn.__name__]
def hardware():
    p=Path("/proc/cpuinfo")
    return next((s.split(":",1)[1].strip() for s in p.read_text().splitlines() if s.startswith("model name")),platform.processor()) if p.exists() else platform.processor()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase",choices=("smoke","confirmation"),required=True)
    ap.add_argument("--block",type=int,default=1)
    ap.add_argument("--arm",choices=ARMS,required=True)
    ap.add_argument("--epsilon",type=float,choices=TARGETS)
    ap.add_argument("--campaign",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    assert (a.epsilon is None)==(a.arm=="awn_best")
    smoke=a.phase=="smoke"
    if smoke:assert a.block==1 and (a.epsilon is None or a.epsilon==.15)
    else:assert 1<=a.block<=5
    data_seed,seed,steps=(14005999,9399,800) if smoke else (14006000+a.block,9400+a.block,32000)
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(seed)
    splits=p1.p.spiral_block(data_seed)
    hashes={k:p1.p.dataset_fingerprint(*v) for k,v in zip(("train_sha256","validation_sha256","evaluation_sha256"),splits)}
    meta=dict(protocol="P3-v1",phase=a.phase,block=a.block,arm=a.arm,epsilon=a.epsilon,data_seed=data_seed,model_seed=seed,
        steps=steps,hashes=hashes,stable_pin=p1.p.STABLE_PIN,awn_pin=p1.p.AWN_PIN,
        cpu_model=hardware(),torch=str(torch.__version__),numpy=np.__version__,threads=torch.get_num_threads(),test_scored=False)
    marks=[];p1.TARGET=a.epsilon if a.epsilon is not None else .15
    try:
        if a.arm=="rcl":
            fn=timed_function(p1.train_rcl,"if keep: models.append(copy.deepcopy(model))","if keep: models.append(copy.deepcopy(model))\n        p3_mark()",marks)
            rows,models,details=fn(splits,hashes,seed,steps,out/"native",False,True)
            method="rcl"
        else:
            cfg="a1_relu6" if a.arm=="awn_c1" else "a100_relu"
            fn=timed_function(p1.train_awn,"models.append(frozen)","models.append(frozen)\n            p3_mark()",marks)
            rows,models,details=fn(splits,seed,steps,cfg,a.campaign.resolve(),a.arm!="awn_best",True)
            method="awn"
        assert len(rows)==len(models)==len(marks)==steps//400
        assert [r["step"] for r in rows]==list(range(400,steps+1,400))
        for r,(cpu,wall) in zip(rows,marks):
            r.update(cpu_seconds=cpu,wall_seconds=wall)
        assert all(math.isfinite(r["nll"]) for r in rows)
        assert all(0<r["cpu_seconds"] and 0<r["wall_seconds"] for r in rows)
        assert all(x["cpu_seconds"]<=y["cpu_seconds"] and x["wall_seconds"]<=y["wall_seconds"] for x,y in zip(rows,rows[1:]))
        selections={}
        if not smoke:
            for b in BUDGETS:
                for kind,limits in (("quality",QUALITY),("capacity",CAPACITY)):
                    for lim in limits:
                        selections[f"{b}/{kind}/{lim}"]=choose(rows,b,kind,lim)
        record=dict(meta,status="completed",rows=rows,details=details,selections=selections,terminal=rows[-1])
        write(out/"selection.json",record)
        if not smoke:
            chosen={r["step"] for r in selections.values() if r is not None}|{steps}
            scores={str(s):p1.tss.score(method,models[s//400-1],splits[2],seed) for s in sorted(chosen)}
            record.update(test_scored=True,test_scores=scores)
        write(out/"record.json",record)
        print("P3_RECORD",json.dumps(dict(meta,status="completed",test_scored=not smoke,terminal=rows[-1],checkpoints=len(rows),details=details),allow_nan=False),flush=True)
    except Exception as exc:
        write(out/"failure.json",dict(meta,status="failed",error=repr(exc),traceback=traceback.format_exc()))
        raise
if __name__=="__main__":main()

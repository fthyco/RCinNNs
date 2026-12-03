"""P2 real-data confirmation. Reuse frozen G1 and P1 adapters; one process per cell."""
import argparse, copy, hashlib, importlib.util, inspect, json, math, sys, time, traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod

g1=load("p2_g1",ROOT/"experiments/generalization/pilot.py")
p1=load("p2_p1",ROOT/"experiments/contribution_isolation/run.py")
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

TARGETS=(.15,.30,.50)
WIDTHS=(2,4,8,24)
METHODS=("rcl","bayes","mlp","awn_c","awn_best")
PIN="7b5e935293344544c45cb7da4ff1fb8499fbdab7"

def replace(src,old,new):
    assert src.count(old)==1,(old,src.count(old))
    return src.replace(old,new)

def data(task,split):
    # Expose exactly the already reserved test split from G1; no data/schema changes.
    src=replace(inspect.getsource(g1.data),"return train,val,hashes,meta","return train,val,xy(te),hashes,meta")
    ns=dict(g1.__dict__)
    exec(compile(src,"<P2 test adapter>","exec"),ns)
    tr,va,te,h,meta=ns["data"](task,split)
    h["evaluation_sha256"]=g1.dataset_fingerprint(*te)
    meta["positive_counts"]["test"]=int(te[1].sum())
    return tr,va,te,h,meta

def train_rcl(a,tr,va,h):
    engine=g1.c.g.g3
    orig=engine.snap
    holder={}
    def snap(model,opt,method,*args,**kwargs):
        state=orig(model,opt,method,*args,**kwargs)
        holder["model"]=model
        return state
    with patch.object(engine,"snap",snap):
        result=g1.run_adaptive(a,tr,va,h)
    assert result["boundary_violations"]==0
    assert result["max_risk"]<=.01+1e-12
    return result,holder["model"],"diva"

def train_fixed(a,tr,va,h):
    # Capture the final model without changing the original fixed training loop.
    holder={}
    src=replace(inspect.getsource(g1.run_fixed),
        "    return dict(train=train,validation=trace[-1]['validation']",
        "    p2_capture(m)\n    return dict(train=train,validation=trace[-1]['validation']")
    ns=dict(g1.__dict__)
    ns["p2_capture"]=lambda m: holder.update(model=m)
    exec(compile(src,"<P2 fixed endpoint capture>","exec"),ns)
    result=ns["run_fixed"](a,tr,va,h)
    return result,holder["model"],a.method

def awn_initializer(campaign,activation,d,n):
    for name,digest in p1.p.SOURCES.items():
        assert hashlib.sha256((campaign/name).read_bytes()).hexdigest()==digest,name
    sys.path.insert(0,str(campaign/"source"))
    path=campaign/"source/upstream_awn.py"
    src=path.read_text()
    assert activation in ("relu6","relu")
    src=replace(src,'activation="torch.nn.functional.relu6"',f'activation="torch.nn.functional.{activation}"')
    src=replace(src,"n_observations=2048",f"n_observations={n}")
    src=replace(src,'model=space["AWN"](2,2,config)',f'model=space["AWN"]({d},2,config)')
    env={"__name__":"p2_configured_awn","__file__":str(path)}
    exec(compile(src,str(path),"exec"),env)
    return env["initialize"]

@torch.no_grad()
def eval_awn(m,xy):
    x,y=xy
    logits=torch.cat([m(batch.float())[0].double() for batch in x.split(128)])
    p=logits.softmax(1)[:,1]
    nll=float(F.cross_entropy(logits,y.long()))
    r=g1.metrics(p,y,nll)
    r["native_ce"]=nll
    r["conditional_nll"]=None
    r.update(auroc=float(roc_auc_score(y.numpy(),p.numpy())),average_precision=float(average_precision_score(y.numpy(),p.numpy())))
    return r

def train_awn(a,tr,va,h):
    d,n=tr[0].shape[1],len(tr[1])
    config="a1_relu6" if a.method=="awn_c" else "a100_relu"
    def init(campaign,act):
        return awn_initializer(campaign,act,d,n)
    def counts(w,method):
        hidden=d*w[0]+w[0]*w[1]+w[1]*w[2]
        return hidden+2*w[2],hidden
    p1.TARGET=a.epsilon if a.method=="awn_c" else .15
    with patch.object(p1.tss,"initialize_from",init),patch.object(p1,"counts",counts):
        rows,models,details=p1.train_awn((tr,va,None),a.seed,a.steps,config,a.campaign.resolve(),a.method=="awn_c",True)
    assert len(rows)==len(models) and rows[-1]["step"]==a.steps
    m=models[-1]
    train=eval_awn(m,tr);val=eval_awn(m,va)
    w=[len(q) for q in m.qW_probs]
    physical,hidden=counts(w,"awn")
    assert physical==rows[-1]["connections"]
    g1.write(a.out/"awn_trace.json",dict(trace=rows,hashes=h,details=details))
    return dict(train=train,validation=val,joint_kl=None,structural_kl=None,parameter_kl=None,
        expected_connections=None,physical_connections=physical,hidden_connections=hidden,widths=w,
        work_proxy=None,proposal_work=None,lambda_one_loss_gradient_parity=True,
        native_penalty=rows[-1]["native_penalty"],lambda_final=rows[-1]["lambda_next"],
        native_ce_target_met=(train["native_ce"]<=a.epsilon) if a.method=="awn_c" else None,raw="awn_trace.json"),m,"awn"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("smoke","confirmation"),required=True)
    p.add_argument("--task",choices=g1.TASKS,required=True)
    p.add_argument("--method",choices=METHODS,required=True)
    p.add_argument("--block",type=int,default=1)
    p.add_argument("--epsilon",type=float,choices=TARGETS)
    p.add_argument("--width",type=int,choices=WIDTHS)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--campaign",type=Path,required=True)
    a=p.parse_args()
    public_method=a.method
    constrained=a.method in ("rcl","bayes","awn_c")
    assert (a.epsilon is not None)==constrained
    assert (a.width is not None)==(a.method in ("bayes","mlp"))
    target=a.epsilon
    if a.phase=="smoke":
        assert a.block==1 and (not constrained or target==.15) and (a.width is None or a.width==2)
        a.split,a.seed,a.steps=20261202,123,800
    else:
        assert 1<=a.block<=5
        a.split,a.seed,a.steps=20261300+a.block,9300+a.block,8000
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(a.seed)
    t=time.perf_counter()
    meta=dict(protocol="P2-v1",phase=a.phase,task=a.task,method=public_method,block=a.block,
        split=a.split,seed=a.seed,steps=a.steps,epsilon=target,width=a.width,
        stable_pin=PIN,historical_g1_pin=g1.PIN,awn_pin=p1.p.AWN_PIN,
        torch_version=str(torch.__version__),numpy_version=np.__version__,test_scored=False)
    try:
        tr,va,te,h,dm=data(a.task,a.split)
        meta.update(hashes=h,raw_sha256=dm["raw_sha256"],counts=dm["counts"],positive_counts=dm["positive_counts"])
        g1.write(a.out/"data_manifest.json",dict(hashes=h,**dm))
        if public_method=="rcl":
            result,m,eval_method=train_rcl(a,tr,va,h)
        elif public_method in ("bayes","mlp"):
            if public_method=="mlp":a.epsilon=.30
            result,m,eval_method=train_fixed(a,tr,va,h)
        else:
            result,m,eval_method=train_awn(a,tr,va,h)
        train_met=(result["train"]["conditional_nll"]<=target) if public_method in ("rcl","bayes") else None
        row=dict(meta,**result,train_target_met=train_met,wall_seconds=time.perf_counter()-t,status="completed")
        g1.write(a.out/"selection.json",row)
        if a.phase=="confirmation":
            test=eval_awn(m,te) if eval_method=="awn" else g1.evaluate(m,te,970000+a.seed,eval_method,256)
            row.update(test=test,test_scored=True)
        else:
            # Check endpoint evaluation plumbing without touching reserved test.
            smoke_score=eval_awn(m,va) if eval_method=="awn" else g1.evaluate(m,va,970000+a.seed,eval_method,256)
            assert math.isfinite(smoke_score["nll"])
        g1.write(a.out/"result.json",row)
        print("P2_RECORD "+json.dumps(row,allow_nan=False),flush=True)
    except Exception as e:
        g1.write(a.out/"failure.json",dict(meta,status="failed",error=repr(e),traceback=traceback.format_exc()))
        raise

if __name__=="__main__":main()

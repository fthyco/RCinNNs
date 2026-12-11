"""Development-only fixed-width frontier for richer predictive requirements."""
import argparse,json,time,hashlib
from pathlib import Path
from d7_birth_probe import make,step,score,write
from d7_development import data,torch,D,DualConstraint
import numpy as np
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
TASKS={"Digits9Strict":.05,"DigitsParity":.15}
WIDTHS=(1,2,4,8)
STEPS=8000
def fingerprint(x,y):
    return hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()
def development(task):
    (tr,va),meta=data()
    assert meta["block"]==0 and meta["seed"]==61060000
    # Check the exact historic raw feature/label identity and preserve held-out indices.
    a=load_digits()
    x=np.asarray(a.data,dtype=np.float64)
    digits=np.asarray(a.target,dtype=np.int64)
    assert fingerprint(x,(digits==9).astype(np.int64))=="f9d970c0003deaa968a4ff0faec84d5e7c258cdba5bbd7e10b4082f6467b452e"
    ids={k:np.asarray(meta["indices"][k],dtype=np.int64) for k in ("train","validation","test")}
    assert np.array_equal(np.sort(np.concatenate(list(ids.values()))),np.arange(len(digits)))
    scaler=StandardScaler().fit(x[ids["train"]])
    pairs=[]; hashes={}
    for key,xy in (("train",tr),("validation",va)):
        xx,yy=xy
        np.testing.assert_array_equal(scaler.transform(x[ids[key]]),xx.numpy())
        np.testing.assert_array_equal((digits[ids[key]]==9).astype(np.float64),yy.numpy())
        label=yy if task=="Digits9Strict" else torch.from_numpy((digits[ids[key]]%2).astype(np.float64))
        assert set(label.tolist())=={0.,1.}
        pairs.append((xx,label))
        hashes[key+"_sha256"]=fingerprint(xx.numpy(),label.numpy())
    # No test labels or predictions used in evaluation. All feature arrays are unchanged.
    return pairs,meta,hashes
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--family",choices=("CNN","Attention"),required=True)
    p.add_argument("--width",type=int,choices=WIDTHS,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    (tr,va),meta,hashes=development(a.task)
    eps=TASKS[a.task];seed=meta["seed"]
    m,opt,_=make(a.family,a.width,seed)
    dual=DualConstraint(target=eps)
    result=dict(protocol="D7-demand-frontier-v1",task=a.task,family=a.family,width=a.width,
        widths=list(m.widths),block=0,seed=seed,split=meta["split"],hashes=hashes,
        original_feature_label_hashes={k:meta["hashes"][k] for k in ("train_sha256","validation_sha256")},
        train_n=len(tr[1]),validation_n=len(va[1]),train_positive=int(tr[1].sum()),
        validation_positive=int(va[1].sum()),epsilon=eps,steps=STEPS,test_scored=False,
        notes="Fixed architecture, native weight KL, latent KL excluded. No structural adaptation or risk claim. One development split.",trace=[])
    start=time.perf_counter()
    for t in range(1,STEPS+1):
        step(m,opt,dual,tr,seed,t)
        if t in (400,1200,2000,4000,6000,8000):
            row=score(m,opt,dual,tr,va,seed,t,"fixed")
            # The reused score helper uses .15 flags; overwrite for this task.
            row.update(train_feasible=row["train"]["conditional_nll"]<=eps,
                       val_ceiling=row["validation"]["nll"]<=eps+.015)
            result["trace"].append(row)
            print(a.task,a.family,a.width,json.dumps(row,allow_nan=False),flush=True)
            write(a.out/"partial.json",result)
    result.update(status="complete",wall_seconds=time.perf_counter()-start)
    write(a.out/"result.json",result);(a.out/"partial.json").unlink()
if __name__=="__main__":main()

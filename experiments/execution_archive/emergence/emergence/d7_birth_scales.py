"""Intermediate birth scales, development only; reuse original fixed-width probe."""
import argparse, copy, hashlib, io, json, math, subprocess, time, zipfile
from pathlib import Path
from d7_birth_probe import (FAMILIES, ANCHOR_STEPS, WINDOW, TARGET, make, step,
                            score, grow, write, cost)
from d7_development import data, D, torch, F
from diva.model import normal_kl, _inv_softplus
from diva.multilayer import FLOOR
from coordinate_identity import keys

SCALES=(.3,.5)
ORIGINAL={
    "CNN": (16083925402,"14079b866136c30618642b5d3ca420a68008902ac113ffc97c43f3cb130e68d7",2),
    "Attention": (16083541037,"eaf70d290020c69560c62190e12f2a9697373e7ec01779db737f1fdb206ba283",1),
}
def original(family):
    aid,digest,w=ORIGINAL[family]
    b=subprocess.check_output(["gh","api",f"repos/fthyco/RCinNNs/actions/artifacts/{aid}/zip"])
    assert hashlib.sha256(b).hexdigest()==digest
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        r=json.loads(z.read("result.json"))
    assert r["protocol"]=="D7-birth-probe-v1" and r["status"]=="complete"
    assert r["family"]==family and r["block"]==0 and r["seed"]==61060000
    assert not r["test_scored"] and r["anchor_steps"]==ANCHOR_STEPS and r["window"]==WINDOW
    return r,aid,digest,w

def parity(a,b):
    # Original probe did not save posterior tensors: endpoint metric parity,
    # plus source-pinned deterministic replay, rather than a state-hash claim.
    assert a["widths"]==b["widths"] and a["step"]==b["step"]
    assert a["allocated_parameters"]==b["allocated_parameters"]
    diffs={}
    for k in ("parameter_kl","multiplier","ema"):
        diffs[k]=abs(a[k]-b[k])
        assert math.isclose(a[k],b[k],rel_tol=1e-8,abs_tol=1e-8),(k,a[k],b[k])
    for part in ("train","validation"):
        for k in ("nll","conditional_nll","accuracy","balanced_accuracy","positive_recall","average_precision"):
            diffs[part+"."+k]=abs(a[part][k]-b[part][k])
            assert math.isclose(a[part][k],b[part][k],rel_tol=1e-8,abs_tol=1e-8),(part,k,a[part][k],b[part][k])
    return max(diffs.values())

def intermediate(anchor,sigma,seed,tr):
    old=anchor[0].widths
    (m,opt,dual),birth=grow(anchor,False,seed,tr)
    ds=torch.tensor(old).expand(8,-1)
    with torch.no_grad():
        z0=m.logits(tr[0][:8],ds,m.draws(seed+99,8))
        total=0.
        for j,(a,b,s) in enumerate(zip(m.mu,m.rho,m.shapes(m.widths))):
            mask=(~torch.isin(keys(s),keys(m.shapes(old)[j]))).reshape(s)
            assert torch.all(a[mask]==0)
            b[mask]=_inv_softplus(sigma-FLOOR)
            torch.testing.assert_close((F.softplus(b)+FLOOR)[mask],torch.full_like(a[mask],sigma))
            total+=float(normal_kl(a,F.softplus(b)+FLOOR)[mask].sum())
        expected=birth["new_coordinates"]*.5*(sigma*sigma-1-2*math.log(sigma))
        assert abs(total-expected)<1e-9
        z=m.logits(tr[0][:8],ds,m.draws(seed+99,8))
        torch.testing.assert_close(z,z0,rtol=0,atol=1e-11)
    birth.update(initial_new_kl=total,sigma=sigma,expected_new_kl=expected,
                 sigma_prefix_error=float((z-z0).abs().max()))
    return (m,opt,dual),birth

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family",choices=FAMILIES,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    old,aid,digest,w=original(a.family)
    (tr,va),meta=data();seed=meta["seed"]
    assert seed==old["seed"] and meta["split"]==old["split"]
    hashes={k:meta["hashes"][k] for k in ("train_sha256","validation_sha256")}
    assert hashes==old["hashes"]
    state=make(a.family,w,seed);m,opt,dual=state
    reference=old["fixed"][str(w)]
    start=time.perf_counter();replay=[]
    for t in range(1,ANCHOR_STEPS+1):
        step(m,opt,dual,tr,seed,t)
        if t in (400,800):
            r=score(m,opt,dual,tr,va,seed,t,"fixed")
            diff=parity(r,next(v for v in reference if v["step"]==t))
            replay.append(dict(step=t,max_metric_error=diff))
    anchor=copy.deepcopy(state)
    result=dict(protocol="D7-birth-scales-v1",family=a.family,block=0,seed=seed,split=meta["split"],
                hashes=hashes,test_scored=False,original_artifact=aid,original_zip_sha256=digest,
                anchor_replay=replay,anchor_width=w,anchor_steps=ANCHOR_STEPS,window=WINDOW,
                candidates={},reused={"keep":reference,"birth01":old["candidates"]["birth01"],
                "birth_prior":old["candidates"]["birth_prior"]},
                notes="Development only. Original .1/1/keep not rerun except shared anchor replay. Native prior and objective unchanged; multiplier endogenous. Metric parity is not posterior tensor identity verification.")
    write(a.out/"partial.json",result)
    for sigma in SCALES:
        label=f"birth{int(sigma*10):02d}"
        (m,opt,dual),birth=intermediate(anchor,sigma,seed,tr)
        trace=[score(m,opt,dual,tr,va,seed,ANCHOR_STEPS,label)]
        # Ensure cloned old weights/optimizer and all other birth mechanics are shared.
        for t in range(ANCHOR_STEPS+1,ANCHOR_STEPS+WINDOW+1):
            step(m,opt,dual,tr,seed,t)
            if t in (900,1000,1200):
                trace.append(score(m,opt,dual,tr,va,seed,t,label))
        result["candidates"][label]=dict(birth=birth,trace=trace)
        print(a.family,label,json.dumps(result["candidates"][label],allow_nan=False),flush=True)
        write(a.out/"partial.json",result)
    result.update(status="complete",wall_seconds=time.perf_counter()-start)
    write(a.out/"result.json",result);(a.out/"partial.json").unlink()
if __name__=="__main__":main()

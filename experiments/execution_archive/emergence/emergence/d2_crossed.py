"""D2 crossed dataset x optimization seed study, reusing D1 joint diagonal.
Run only off-diagonal cells. All training is the immutable D1 implementation.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import zipfile

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
import numpy as np
from scipy.special import xlogy

TASKS=("Sparse2","Sparse8")
LABELS=tuple(range(12001,12006))
ARMS=("full","uniform","shuffled")
PIN="d85b7893048c262dc4c8cc762520ad800f35b35a"
D1_RUN=47808024288
DIAGONAL=json.loads("[{\"id\":16059754422,\"name\":\"d1-v2-records-Sparse2-12001-joint\",\"digest\":\"sha256:6b7928b89de0a0d40b5c531389afe1ea60f1ae742e2c6a3c1bf63e6bd5bcfcd5\"},{\"id\":16060208527,\"name\":\"d1-v2-records-Sparse2-12003-joint\",\"digest\":\"sha256:fe48eeb2e3dd6a659ec7342b9d46fe1353bf8d77ce9c0456a4f7e85d2f221ee7\"},{\"id\":16060699179,\"name\":\"d1-v2-records-Sparse8-12003-joint\",\"digest\":\"sha256:d96982aad28372068157931173cf815d0d62b11fd611ed9bbfdd8352049a755d\"},{\"id\":16061002493,\"name\":\"d1-v2-records-Sparse2-12004-joint\",\"digest\":\"sha256:954975418ee720439279476066bb5fcdec43383f640f8c0a420c8c54b2d91b7e\"},{\"id\":16061886666,\"name\":\"d1-v2-records-Sparse2-12002-joint\",\"digest\":\"sha256:4655894def80afdf4f3209996c9f78d57cddcb91f54d53ac8f201f61ecceb469\"},{\"id\":16062150251,\"name\":\"d1-v2-records-Sparse2-12005-joint\",\"digest\":\"sha256:5d369d73b260cfc25d4dbb67e79d1ef4aa30bc36f4c231b0088d30d882b352bf\"},{\"id\":16062243511,\"name\":\"d1-v2-records-Sparse8-12004-joint\",\"digest\":\"sha256:1205b89d96955b3f49d1966a75258e599052adc1edd1d9ccf71f6818714c8cdf\"},{\"id\":16062552619,\"name\":\"d1-v2-records-Sparse8-12001-joint\",\"digest\":\"sha256:fbc0a8eb142a5b3c902702a0057d297e4f295f534826b1a197a762855a357133\"},{\"id\":16062607456,\"name\":\"d1-v2-records-Sparse8-12005-joint\",\"digest\":\"sha256:3e7efc5f82cef2d28e25a6363f05407acae7ea5e029b4404803e8e1c0f4a13e4\"},{\"id\":16062990054,\"name\":\"d1-v2-records-Sparse8-12002-joint\",\"digest\":\"sha256:af73d23d02d39e97b9564d4d2f42242440d72040e16d04a4099b57c7880ab0e4\"}]")
ROOT=Path(__file__).resolve().parents[1]

def original_data_seed(task,label):
    return 15000000+1000*("Linear","Parity4","Teacher","Sparse2","Sparse8","Redundant").index(task)+label-12000

def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")

def digest(b):
    return hashlib.sha256(b).hexdigest()

def validate(r,task,d,s,arm,steps):
    assert (r["task"],r["seed"],r["arm"],r["pathway"],r["steps"])==(task,s,arm,"joint",steps)
    assert r["status"] in ("complete","representation_infeasible")
    if r["status"]=="complete":
        assert r["data_seed"]==original_data_seed(task,d)
        assert r["step_violations"]==0 and r["violations"]==0
        q=np.asarray(r["terminal_common_cap_law"],float)
        assert q.shape==(3,96) and np.isfinite(q).all() and (q>=0).all()
        np.testing.assert_allclose(q.sum(1),1,rtol=0,atol=1e-8)
        assert len(r["hashes"])==3
        assert np.isfinite([r["train"]["conditional_nll"],r["test"]["nll"],*r["terminal_true_kl"]]).all()
    return r

def compact(r,d,s,origin,source):
    result=dict(task=r["task"],data_label=d,model_seed=s,arm=r["arm"],
                data_seed=original_data_seed(r["task"],d),status=r["status"],
                steps=r["steps"],origin=origin,source=source)
    if r["status"]=="complete":
        result.update(hashes=r["hashes"],law=r["terminal_common_cap_law"],
            train_conditional_nll=r["train"]["conditional_nll"],test_nll=r["test"]["nll"],
            native_joint_kl=sum(r["terminal_true_kl"]),
            expected_connections=r["trace"][-1]["expected_connections"],
            physical_connections=r["trace"][-1]["physical_connections"],
            step_checks=r["step_checks"],step_violations=r["step_violations"],max_risk=r["max_risk"])
    else:
        result["error"]=r["error"]
    return result

def prepare(out):
    # Download by immutable registered artifact ID; verify ZIP SHA before use.
    out.mkdir(parents=True,exist_ok=False)
    for a in DIAGONAL:
        task,s,_=a["name"].removeprefix("d1-v2-records-").split("-")
        s=int(s); expected=set(ARMS); seen=set()
        raw=subprocess.check_output(["gh","api",f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/artifacts/{a['id']}/zip"])
        assert digest(raw)==a["digest"].removeprefix("sha256:"),a["id"]
        from io import BytesIO
        with zipfile.ZipFile(BytesIO(raw)) as z:
            for name in z.namelist():
                if not name.endswith(".json") or name.endswith("manifest.json") or name.endswith("_partial.json"): continue
                b=z.read(name);r=json.loads(b)
                if r.get("arm") not in expected: continue
                arm=r["arm"];assert arm not in seen;seen.add(arm)
                validate(r,task,s,s,arm,32000)
                assert r["status"]=="complete",("D1 diagonal failure",task,s,arm)
                write(out/f"{task}-{s}-{s}-{arm}.json",compact(r,s,s,"D1-diagonal",
                    dict(run=D1_RUN,artifact=a["id"],zip_sha256=digest(raw),record_sha256=digest(b),path=name,pin=PIN)))
        assert seen==expected,(a["id"],seen)
    assert len(list(out.glob("*.json")))==30
    print("Verified 30 historical diagonal records in 10 original ZIPs",flush=True)

def train_one(job):
    task,d,s,arm,steps,out=job
    # D1's generator calls its module-global data_seed. Only its data seed
    # changes; all initialization, minibatch, MC, proposal, evaluation and
    # shuffle randomness continue using s exactly as in D1.
    sys.path.insert(0,str(ROOT/"title_defense"))
    import d1_intervention as d1
    assert d1.data_seed(task,d)==original_data_seed(task,d)
    d1.data_seed=lambda t,seed: original_data_seed(t,d)
    raw=Path(out)/"raw"/arm
    f=Path(d1.run((task,s,arm,"joint",steps,.15,str(raw.resolve()),True)))
    b=f.read_bytes();r=json.loads(b);validate(r,task,d,s,arm,steps)
    source=dict(run=os.environ.get("GITHUB_RUN_ID"),attempt=os.environ.get("GITHUB_RUN_ATTEMPT"),pin=PIN,record_sha256=digest(b))
    write(Path(out)/"endpoints"/f"{task}-{d}-{s}-{arm}.json",compact(r,d,s,"D2-off-diagonal",source))
    print("DONE",task,d,s,arm,r["status"],flush=True)

def run(task,d,s,steps,out,smoke=False):
    assert task in TASKS and d in LABELS and s in LABELS and d!=s
    assert steps==(800 if smoke else 32000)
    out.mkdir(parents=True,exist_ok=False)
    jobs=[(task,d,s,a,steps,str(out.resolve())) for a in ARMS]
    with cf.ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context("spawn"),max_tasks_per_child=1) as pool:
        for f in cf.as_completed([pool.submit(train_one,j) for j in jobs]):f.result()
    files=list((out/"endpoints").glob("*.json"));assert len(files)==3
    if smoke:assert all(json.loads(p.read_text())["status"]=="complete" for p in files)

def preflight(diagonal,out):
    sys.path.insert(0,str(ROOT/"title_defense"))
    import d1_intervention as d1
    d1.check()
    for task in TASKS:
        for d in LABELS:
            old=json.loads((diagonal/f"{task}-{d}-{d}-full.json").read_text())
            _,_,_,h=d1.independent_data(task,d);assert h==old["hashes"]
    print("D1 gradient parity and all 10 reconstructed dataset fingerprints PASS",flush=True)
    for task in TASKS:
        run(task,LABELS[0],LABELS[1],800,out/task,smoke=True)
        old=json.loads((diagonal/f"{task}-{LABELS[0]}-{LABELS[0]}-full.json").read_text())
        assert all(json.loads(p.read_text())["hashes"]==old["hashes"] for p in (out/task/"endpoints").glob("*.json"))

def H(q):
    return float(-np.sum(xlogy(q,q)))

def joint(law):
    law=np.asarray(law,float);law=law/law.sum(1,keepdims=True)
    return np.einsum("i,j,k->ijk",*law,optimize=True).reshape(-1)

def decode(held,fit):
    # Each label equally likely, fixed 1% uniform label smoothing; exact
    # expectation over held-out architecture samples, no Monte Carlo noise.
    k=held.shape[0];den=fit.sum(0)
    post=np.divide(fit,den,out=np.full_like(fit,1/k),where=den>0)
    post=.99*post+.01/k
    ties=np.isclose(post,post.max(0),atol=1e-14,rtol=0)
    return float(np.sum(held*np.log(k*post))/k),float(np.sum(held*ties/ties.sum(0))/k)

def metrics(rows):
    n=len(LABELS)
    q=np.asarray([joint(r["law"]) for r in rows]).reshape(n,n,-1)
    a=q.mean((0,1));by_data=q.mean(1);by_opt=q.mean(0)
    h=H(a);hd=np.mean([H(v) for v in by_data]);hr=np.mean([H(v) for v in by_opt]);hcell=np.mean([H(v) for v in q.reshape(n*n,-1)])
    ds=float(h-hd);op=float(h-hr);both=float(h-hcell)
    interaction=float(hd+hr-h-hcell)
    assert min(ds,op,both,interaction)>=-1e-9
    data_cv=[];opt_cv=[]
    for i in range(n):
        data_cv.append(decode(q[:,i],np.maximum((n*by_data-q[:,i])/(n-1),0)))
        opt_cv.append(decode(q[i],np.maximum((n*by_opt-q[i])/(n-1),0)))
    return dict(I_data_nats=ds,I_optimizer_nats=op,I_joint_identity_nats=both,
                I_data_given_optimizer_nats=float(hr-hcell),I_optimizer_given_data_nats=float(hd-hcell),
                conditional_dependence_nats=interaction,
                data_holdout_optimizer_log_gain=float(np.mean([v[0] for v in data_cv])),
                data_holdout_optimizer_accuracy=float(np.mean([v[1] for v in data_cv])),
                optimizer_holdout_data_log_gain=float(np.mean([v[0] for v in opt_cv])),
                optimizer_holdout_data_accuracy=float(np.mean([v[1] for v in opt_cv])),
                data_cv_by_optimizer=data_cv,optimizer_cv_by_data=opt_cv,
                chance_accuracy=1/n,identity_entropy_nats=float(np.log(n)))

def summarize(diagonal,new,out):
    expected={(t,d,s,a) for t in TASKS for d in LABELS for s in LABELS for a in ARMS};rows={}
    paths=list(diagonal.glob("*.json"))+list(new.rglob("endpoints/*.json"))
    for p in paths:
        r=json.loads(p.read_text());key=(r["task"],r["data_label"],r["model_seed"],r["arm"]);assert key in expected and key not in rows
        assert r["steps"]==32000 and r["data_seed"]==original_data_seed(key[0],key[1])
        assert (r["origin"]=="D1-diagonal")==(key[1]==key[2])
        if r["status"]=="complete":
            q=np.asarray(r["law"],float);assert q.shape==(3,96) and (q>=0).all() and np.isfinite(q).all()
            np.testing.assert_allclose(q.sum(1),1,rtol=0,atol=1e-8)
            assert r["step_violations"]==0
        rows[key]=r
    for t in TASKS:
        for d in LABELS:
            anchor=rows[t,d,d,"full"]["hashes"]
            for k,r in rows.items():
                if k[:2]==(t,d) and r["status"]=="complete":assert r["hashes"]==anchor
    assert sum(r["origin"]=="D1-diagonal" for r in rows.values())==30
    results=[]
    for t in TASKS:
        for arm in ARMS:
            cells=[rows.get((t,d,s,arm)) for d in LABELS for s in LABELS]
            valid=[r for r in cells if r and r["status"]=="complete"]
            r=dict(task=t,arm=arm,registered=25,recorded=sum(x is not None for x in cells),complete=len(valid),
                train_feasible=sum(x["train_conditional_nll"]<=.15 for x in valid),
                train_test_feasible=sum(x["train_conditional_nll"]<=.15 and x["test_nll"]<=.165 for x in valid))
            if len(valid)==25:r.update(metrics(valid))
            else:r["MI_status"]="not estimable on complete registered rectangle; no successful-only substitution"
            results.append(r)
    report=dict(protocol="D2-cross-v1",d1_pin=PIN,d1_run=D1_RUN,new_run=os.environ.get("GITHUB_RUN_ID"),
        registered=150,reused=30,new_registered=120,new_recorded=sum(r["origin"]=="D2-off-diagonal" for r in rows.values()),
        complete=sum(r["status"]=="complete" for r in rows.values()),
        missing=[list(k) for k in sorted(expected-set(rows))],
        scientific_failures=[list(k) for k,r in rows.items() if r["status"]!="complete"],panels=results,
        notes="Finite uniform crossed seed ensemble; optimizer factor includes initialization, training/evaluation RNG and shuffled control permutation. Data factor includes data generation and split. No population MI or new independent diagonal replication. All predictive failures retained; only full rectangles yield primary MI. No significance threshold; descriptive extension selected after D1/D2.")
    write(out/"summary.json",report)
    write(out/"endpoints.json",[rows[k] for k in sorted(rows)])
    print(json.dumps(report,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest="cmd",required=True)
    x=sp.add_parser("prepare");x.add_argument("--out",type=Path,required=True)
    x=sp.add_parser("preflight");x.add_argument("--diagonal",type=Path,required=True);x.add_argument("--out",type=Path,required=True)
    x=sp.add_parser("run");x.add_argument("--task",choices=TASKS,required=True);x.add_argument("--data",type=int,required=True);x.add_argument("--model",type=int,required=True);x.add_argument("--out",type=Path,required=True)
    x=sp.add_parser("summarize");x.add_argument("--diagonal",type=Path,required=True);x.add_argument("--new",type=Path,required=True);x.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.cmd=="prepare":prepare(a.out)
    elif a.cmd=="preflight":preflight(a.diagonal,a.out)
    elif a.cmd=="run":run(a.task,a.data,a.model,32000,a.out)
    else:summarize(a.diagonal,a.new,a.out)

if __name__=="__main__":main()

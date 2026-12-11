"""D4: isolate initial weight means from subsequent training RNG.
Reuse verified fixed-data D2 Full diagonal; train only missing crossings.
"""
import argparse, concurrent.futures as cf, hashlib, io, json, multiprocessing as mp
import os, subprocess, sys, zipfile
from pathlib import Path
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
import numpy as np
import d2_crossed as d2
TASKS=d2.TASKS
SEEDS=d2.LABELS
DATA=12001
ANCHORS=json.loads("[{\"id\":16059754422,\"name\":\"d1-v2-records-Sparse2-12001-joint\",\"digest\":\"sha256:6b7928b89de0a0d40b5c531389afe1ea60f1ae742e2c6a3c1bf63e6bd5bcfcd5\"},{\"id\":16062552619,\"name\":\"d1-v2-records-Sparse8-12001-joint\",\"digest\":\"sha256:fbc0a8eb142a5b3c902702a0057d297e4f295f534826b1a197a762855a357133\"},{\"id\":16071136444,\"name\":\"d2-crossed-Sparse8-12001-12002\",\"digest\":\"sha256:6b78a7c3063108f7c4ed134c9bdbefe407b9d359e2759c4c6cfacd44603261a5\"},{\"id\":16070698592,\"name\":\"d2-crossed-Sparse8-12001-12004\",\"digest\":\"sha256:24d277f6efb6c56e755747d7f7a83fd1a1347f6b88c6fd95ada9fc967cb5df68\"},{\"id\":16070471205,\"name\":\"d2-crossed-Sparse8-12001-12003\",\"digest\":\"sha256:f0e0dd2f92a31f7f7c429f1f35a5e984a437d845d6f253643454a48d13e53ee1\"},{\"id\":16069932134,\"name\":\"d2-crossed-Sparse8-12001-12005\",\"digest\":\"sha256:eecce49360899f4af5bba9c6bbf12285ff0d4449d502105d0307c2a98bb6889d\"},{\"id\":16069126567,\"name\":\"d2-crossed-Sparse2-12001-12005\",\"digest\":\"sha256:924f3d96d40fd0786c9581dccd551fa742a06eac18018f30717dca86d00ab21d\"},{\"id\":16069024431,\"name\":\"d2-crossed-Sparse2-12001-12002\",\"digest\":\"sha256:0d0f4004caf5835e9988533db9cfaf14c6bbdb066b8a19892382d70c3886f466\"},{\"id\":16067674127,\"name\":\"d2-crossed-Sparse2-12001-12003\",\"digest\":\"sha256:94435e652a35a179091d7524bd8b1a4bbe77a7b966391ca0f5a0502ad518a268\"},{\"id\":16067319517,\"name\":\"d2-crossed-Sparse2-12001-12004\",\"digest\":\"sha256:ccfcc139fc9b73baec67361ac425649a6b02059dba041978d6d07744c7e4e0b1\"}]")
D1=47808024288
D2=47839670365
ROOT=Path(__file__).resolve().parents[1]
STEPS=tuple(range(400,32001,400))

def validate(r,t,i,s,steps):
    d2.validate(r,t,DATA,s,"full",steps)
    if r["status"]=="complete":
        assert r["predictive_constraint"]==.15
        assert [v["step"] for v in r["trace"]]==list(range(400,steps+1,400))
        q=np.array([v["common_cap_law"] for v in r["trace"]],float)
        assert q.shape==(steps//400,3,96) and np.isfinite(q).all() and (q>=0).all()
        np.testing.assert_allclose(q.sum(-1),1,atol=1e-8,rtol=0)
        np.testing.assert_allclose(q[-1],r["terminal_common_cap_law"],atol=1e-12,rtol=0)
    return r

def compact(r,i,s,origin,source,initial=None):
    v=d2.compact(r,DATA,s,origin,source)
    v["init_seed"]=i;v["training_seed"]=s
    if initial is not None:v["initial"]=initial
    if r["status"]=="complete":
        v["trajectory"]=[dict(step=x["step"],law=x["common_cap_law"],rate_mu=x["rate_mu"],rate_sigma=x["rate_sigma"],
                              validation_nll=x["validation"]["nll"],expected_connections=x["expected_connections"],physical_connections=x["physical_connections"]) for x in r["trace"]]
        v["proposal_accepted"]=[dict(step=x["step"],accepted=bool(x["accepted"])) for x in r["proposals"]]
    return v

def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    for a in ANCHORS:
        bits=a["name"].split("-")
        old=a["name"].startswith("d1-")
        if old:t=bits[3];s=int(bits[4])
        else:t=bits[2];assert int(bits[3])==DATA;s=int(bits[4])
        assert t in TASKS and s in SEEDS
        raw=subprocess.check_output(["gh","api",f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/artifacts/{a['id']}/zip"])
        assert d2.digest(raw)==a["digest"].removeprefix("sha256:")
        found=[]; compact_old=[]
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            for n in z.namelist():
                if not n.endswith(".json") or n.endswith("_partial.json"):continue
                b=z.read(n);r=json.loads(b)
                if not isinstance(r,dict) or r.get("arm")!="full":continue
                if "trace" in r and "terminal_common_cap_law" in r:found.append((n,b,r))
                elif r.get("origin")=="D2-off-diagonal":compact_old.append(r)
        assert len(found)==1,(a["id"],len(found))
        n,b,r=found[0];validate(r,t,s,s,32000);assert r["status"]=="complete"
        if not old:
            assert len(compact_old)==1
            assert compact_old[0]["source"]["record_sha256"]==d2.digest(b)
            assert compact_old[0]["hashes"]==r["hashes"]
        v=compact(r,s,s,"historical-diagonal",dict(run=D1 if old else D2,artifact=a["id"],zip_sha256=d2.digest(raw),record_sha256=d2.digest(b),path=n))
        f=out/f"{t}-{s}-{s}.json";assert not f.exists();d2.write(f,v)
    assert len(list(out.glob("*.json")))==10
    for t in TASKS:
        assert len({json.dumps(json.loads((out/f"{t}-{s}-{s}.json").read_text())["hashes"],sort_keys=True) for s in SEEDS})==1
    print("Verified ten fixed-dataset diagonal endpoints and raw trajectories",flush=True)

def tensor_hash(items):
    h=hashlib.sha256()
    for v in items:
        h.update(str(tuple(v.shape)).encode());h.update(str(v.dtype).encode());h.update(v.detach().contiguous().numpy().tobytes())
    return h.hexdigest()

def train_one(job):
    t,i,s,steps,out=job
    sys.path.insert(0,str(ROOT/"title_defense"))
    import d1_intervention as d1
    import torch
    from coordinate_identity import noise
    d1.data_seed=lambda task,seed:d2.original_data_seed(task,DATA)
    original=d1.InterventionModel.__init__
    initial={}
    def init(self,*args,**kwargs):
        original(self,*args,**kwargs)
        assert args[0]==s
        with torch.no_grad():
            initial["unmodified_weight_hash"]=tensor_hash(self.mu)
            for j,p in enumerate(self.mu[:-1]):
                new=.25*noise(i+910000,j,tuple(p.shape),1)[0]
                if i==s:assert torch.equal(p,new)
                p.copy_(new)
            initial["weight_hash"]=tensor_hash(self.mu)
            initial["weight_scale_hash"]=tensor_hash(self.rho)
            initial["widths"]=list(self.widths)
    d1.InterventionModel.__init__=init
    original_initialize=d1.g.initialize
    def initialize(m,mode):
        v=original_initialize(m,mode)
        initial["structural_hash"]=tensor_hash([m.rate_mu,m.rate_rho])
        initial["law"]=d1.law(m).detach().tolist()
        return v
    d1.g.initialize=initialize
    raw=Path(out)/"raw"/f"init-{i}"
    f=Path(d1.run((t,s,"full","joint",steps,.15,str(raw.resolve()),True)))
    b=f.read_bytes();r=json.loads(b);validate(r,t,i,s,steps)
    v=compact(r,i,s,"D4-off-diagonal" if steps==32000 else "D4-smoke",
              dict(run=os.environ.get("GITHUB_RUN_ID"),attempt=os.environ.get("GITHUB_RUN_ATTEMPT"),record_sha256=d2.digest(b)),initial)
    d2.write(Path(out)/"endpoints"/f"{t}-{i}-{s}.json",v)
    print("DONE",t,i,s,r["status"],flush=True)

def batch(jobs,workers=4):
    with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn"),max_tasks_per_child=1) as p:
        for f in cf.as_completed([p.submit(train_one,j) for j in jobs]):f.result()

def preflight(diagonal,out):
    out.mkdir(parents=True,exist_ok=False)
    # Replay first checkpoint of all ten historical diagonal trajectories.
    jobs=[(t,s,s,400,str(out.resolve())) for t in TASKS for s in SEEDS]
    jobs += [(t,SEEDS[0],SEEDS[1],400,str(out.resolve())) for t in TASKS]
    batch(jobs)
    audits=[]
    for t in TASKS:
        initials=[]
        for s in SEEDS:
            a=json.loads((diagonal/f"{t}-{s}-{s}.json").read_text())
            b=json.loads((out/"endpoints"/f"{t}-{s}-{s}.json").read_text())
            assert b["status"]=="complete" and a["hashes"]==b["hashes"]
            x,y=a["trajectory"][0],b["trajectory"][0]
            for k in ("law","rate_mu","rate_sigma","validation_nll","expected_connections"):
                np.testing.assert_allclose(x[k],y[k],atol=1e-8,rtol=1e-8,err_msg=f"{t} {s} {k}")
            assert x["physical_connections"]==y["physical_connections"]
            assert b["initial"]["weight_hash"]==b["initial"]["unmodified_weight_hash"]
            initials.append(b["initial"])
            audits.append(dict(task=t,seed=s,first_checkpoint_max_law_error=float(np.max(np.abs(np.array(x["law"])-np.array(y["law"]))))))
        assert len({v["structural_hash"] for v in initials})==1
        assert len({v["weight_hash"] for v in initials})==5
        assert len({v["weight_scale_hash"] for v in initials})==1
        b=json.loads((out/"endpoints"/f"{t}-{SEEDS[0]}-{SEEDS[1]}.json").read_text())
        assert b["status"]=="complete"
        assert b["initial"]["weight_hash"]==initials[0]["weight_hash"]
        assert b["initial"]["unmodified_weight_hash"]==initials[1]["weight_hash"]
        assert b["initial"]["structural_hash"]==initials[0]["structural_hash"]
        assert b["initial"]["weight_scale_hash"]==initials[0]["weight_scale_hash"]
        assert b["hashes"]==a["hashes"]
        # Save reconstructed initial-state fingerprints as separate provenance,
        # not as historical recorded hashes.
        d2.write(out/f"{t}-initial-anchors.json",{str(s):v for s,v in zip(SEEDS,initials)})
    d2.write(out/"parity.json",dict(status="pass",diagonal_replays=10,off_diagonal_smoke=2,checks=audits))
    print("D4 preflight PASS: 10 historical first checkpoints and two crossed interventions",flush=True)

def run(t,s,out):
    assert t in TASKS and s in SEEDS
    out.mkdir(parents=True,exist_ok=False)
    batch([(t,i,s,32000,str(out.resolve())) for i in SEEDS if i!=s])
    assert len(list((out/"endpoints").glob("*.json")))==4

def tv(x,y):return np.abs(x-y).sum(-1).mean(-1)/2

def panel(cells):
    n=len(SEEDS)
    laws=np.asarray([[v["law"] for v in r["trajectory"]] for r in cells],float).reshape(n,n,len(STEPS),3,96)
    init=[];train=[]
    for k in range(n):
        for i in range(n):
            for j in range(i+1,n):
                init.append(tv(laws[i,k],laws[j,k]));train.append(tv(laws[k,i],laws[k,j]))
    init=np.array(init);train=np.array(train)
    # d2.metrics assumes rows are ordered [factor1,factor2]; reuse exact joint-law computation.
    m=d2.metrics(cells)
    keys={"I_data_nats":"I_init_nats","I_optimizer_nats":"I_training_nats","I_data_given_optimizer_nats":"I_init_given_training_nats","I_optimizer_given_data_nats":"I_training_given_init_nats"}
    out={keys.get(k,k.replace("data_holdout_optimizer","init_holdout_training").replace("optimizer_holdout_data","training_holdout_init").replace("data_cv_by_optimizer","init_cv_by_training").replace("optimizer_cv_by_data","training_cv_by_init")):v for k,v in m.items()}
    out["trajectory"]=[dict(step=s,init_tv=float(x),training_tv=float(y)) for s,x,y in zip(STEPS,init.mean(0),train.mean(0))]
    out["init_dominant_checkpoints"]=int(np.sum(init.mean(0)>train.mean(0)))
    out["training_dominant_checkpoints"]=int(np.sum(train.mean(0)>init.mean(0)))
    out["pair_count_per_factor"]=len(init)
    return out

def summarize(diagonal,smoke,new,out):
    assert json.loads((smoke/"parity.json").read_text())["status"]=="pass"
    expected={(t,i,s) for t in TASKS for i in SEEDS for s in SEEDS};rows={}
    for f in list(diagonal.glob("*.json"))+list(new.rglob("endpoints/*.json")):
        r=json.loads(f.read_text());key=(r["task"],r["init_seed"],r["training_seed"])
        assert key in expected and key not in rows and r["steps"]==32000 and r["arm"]=="full"
        assert (r["origin"]=="historical-diagonal")== (key[1]==key[2])
        assert r["data_seed"]==d2.original_data_seed(key[0],DATA)
        if r["status"]=="complete":
            assert r["step_violations"]==0
            q=np.asarray([v["law"] for v in r["trajectory"]],float)
            assert q.shape==(80,3,96) and (q>=0).all() and np.isfinite(q).all()
            np.testing.assert_allclose(q.sum(-1),1,atol=1e-8,rtol=0)
            np.testing.assert_allclose(q[-1],r["law"],atol=1e-12,rtol=0)
        rows[key]=r
    for t in TASKS:
        init=json.loads((smoke/f"{t}-initial-anchors.json").read_text())
        h=rows[t,SEEDS[0],SEEDS[0]]["hashes"]
        for (task,i,s),r in rows.items():
            if t!=task:continue
            if r["status"]=="complete":assert r["hashes"]==h
            if i!=s:
                for k in ("weight_hash","weight_scale_hash","structural_hash","widths"):assert r["initial"][k]==init[str(i)][k]
                assert r["initial"]["unmodified_weight_hash"]==init[str(s)]["weight_hash"]
    report=dict(protocol="D4-init-training-cross-v1",registered=50,reused=10,new_registered=40,
        new_recorded=sum(r["origin"]=="D4-off-diagonal" for r in rows.values()),
        completed=sum(r["status"]=="complete" for r in rows.values()),
        missing=[list(k) for k in sorted(expected-set(rows))],
        scientific_failures=[list(k) for k,r in rows.items() if r["status"]!="complete"],
        run=os.environ.get("GITHUB_RUN_ID"),panels=[])
    for t in TASKS:
        cells=[rows.get((t,i,s)) for i in SEEDS for s in SEEDS]
        valid=[r for r in cells if r and r["status"]=="complete"]
        v=dict(task=t,registered=25,recorded=sum(r is not None for r in cells),complete=len(valid),
            train_feasible=sum(r["train_conditional_nll"]<=.15 for r in valid),
            train_test_feasible=sum(r["train_conditional_nll"]<=.15 and r["test_nll"]<=.165 for r in valid))
        if len(valid)==25:v.update(panel(valid))
        else:v["MI_status"]="not estimable on registered rectangle"
        report["panels"].append(v)
    d2.write(out/"summary.json",report);d2.write(out/"endpoints.json",[rows[k] for k in sorted(rows)])
    print(json.dumps(report,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest="cmd",required=True)
    x=sp.add_parser("prepare");x.add_argument("--out",required=True,type=Path)
    x=sp.add_parser("preflight");x.add_argument("--diagonal",required=True,type=Path);x.add_argument("--out",required=True,type=Path)
    x=sp.add_parser("run");x.add_argument("--task",required=True,choices=TASKS);x.add_argument("--training",required=True,type=int);x.add_argument("--out",required=True,type=Path)
    x=sp.add_parser("summarize");x.add_argument("--diagonal",required=True,type=Path);x.add_argument("--smoke",required=True,type=Path);x.add_argument("--new",required=True,type=Path);x.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    if a.cmd=="prepare":prepare(a.out)
    elif a.cmd=="preflight":preflight(a.diagonal,a.out)
    elif a.cmd=="run":run(a.task,a.training,a.out)
    else:summarize(a.diagonal,a.smoke,a.new,a.out)
if __name__=="__main__":main()

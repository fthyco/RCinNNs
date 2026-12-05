"""Audit canonical confirmation identities; no training, no resampling."""
import json, hashlib, os
from pathlib import Path
from itertools import product
E=Path(__file__).resolve().parent
M=json.loads((E/"followup_manifest.json").read_text())
ROOT=E.parent
integrity=json.loads((E/"evidence_integrity.json").read_text())
def blob(path):
    data=os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes()
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
for path,sha in integrity["protected_blobs"].items():
    f=ROOT/path
    assert f.exists() or f.is_symlink(), f"missing protected file: {path}"
    assert blob(f)==sha, f"protected blob changed: {path}"
for name,sha in json.loads((ROOT/"source_manifest.json").read_text()).items():
    assert blob(ROOT/"code"/name)==sha, f"source blob changed: {name}"
# The first three counts are from their canonical summaries/protocols.
ranges={"P1":(14005001,10,9201),"P2":(20261301,5,9301),"P3":(14006001,5,9401),"IW1":(14007001,10,9501),"BP1":(14009001,5,9701),"RT1":(20261501,5,9901),"CS1":(14011001,10,10101),"MC1":(20261701,5,10301)}
pairsets={k:{(d+i,s+i) for i in range(n)} for k,(d,n,s) in ranges.items()}
assert len(set.union(*pairsets.values()))==sum(map(len,pairsets.values()))
assert len({s for ps in pairsets.values() for d,s in ps})==sum(map(len,pairsets.values()))
p1=json.loads((E/"contribution_isolation/evidence/confirmation_summary.json").read_text())
p2=json.loads((E/"real_data_validation/evidence/dataset_summary.json").read_text())
p3=json.loads((E/"complexity_frontier/evidence/frontier_summary.json").read_text())
counts={"P1":(p1["expected_records"],p1["completed_records"]),
        "P2":(p2["expected"],p2["completed"]),
        "P3":(p3["expected"],p3["completed"])}
assert counts=={"P1":(50,50),"P2":(460,460),"P3":(50,50)}
for folder,filename,code,expected,complete in [
("inclusion_weighting","iw1-summary.json","IW1",30,27),("bayesian_pruning","bp1-summary.json","BP1",10,10),("real_data_tuning","rt1-final-summary.json","RT1",120,120),("controller_sweep","cs1-summary.json","CS1",20,20),("multiclass_validation","mc1-final-summary.json","MC1",45,45)]:
    v=json.loads((E/folder/"evidence"/filename).read_text())
    assert v["expected"]==expected and v["completed"]==complete
    counts[code]=(expected,complete)
    # Preserve registered block keys and method/target views; don't count projections twice.
    blocks=v["blocks"]
    keys=[(r.get("task"),r.get("epsilon"),r["block"]) for r in blocks]
    assert len(keys)==len(set(keys)),code
    if code=="MC1":
        lockfile=E/folder/"evidence"/"mc1-lock.json"
        lock=json.loads(lockfile.read_text()); lh=hashlib.sha256(lockfile.read_bytes()).hexdigest()
        ids=set()
        for row in blocks:
            t,b=row["task"],row["block"]
            rs=list(row["arms"].values())
            assert len(rs)==3 and all(x["test_scored"] and x["lock_sha256"]==lh for x in rs)
            assert all(x["hashes"]==rs[0]["hashes"] for x in rs)
            assert all(x["task"]==t and x["block"]==b for x in rs)
            assert {x["config"] for x in rs}=={"rcl",lock["selected"][t]["bayes"]["config"],lock["selected"][t]["logistic"]["config"]}
            for x in rs:
                key=(t,b,x["config"]);assert key not in ids;ids.add(key)
        assert len(ids)==45
        assert len(blocks)==15
assert sum(v[0] for v in counts.values())==785 and sum(v[1] for v in counts.values())==782
for study in M["studies"]:
    for a in study["artifacts"]:
        assert hashlib.sha256((E/study["folder"]/"evidence"/a["file"]).read_bytes()).hexdigest()==a["sha256"]
mc=E/"multiclass_validation"/"evidence"
for a in M["mc1"]["artifacts"]:
    assert hashlib.sha256((mc/a["file"]).read_bytes()).hexdigest()==a["sha256"],a["file"]
print("EVIDENCE PASS", len(integrity["protected_blobs"]), "protected blobs; 785 registered / 782 completed; 3 scientific failures")
print("Scope: committed evidence and registered identities; not replay of raw trajectories.")

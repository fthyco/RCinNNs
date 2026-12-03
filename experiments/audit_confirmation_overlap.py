"""Audit canonical confirmation identities; no training, no resampling."""
import json, hashlib, subprocess
from pathlib import Path
from itertools import product
E=Path("experiments")
M=json.loads((E/"followup_manifest.json").read_text())
BASE=M["experiment_base"]
STABLE=M["stable_pin"]
def blobs(ref):
    return {s.split("\t",1)[1]:s.split("\t",1)[0].split()[2] for s in subprocess.check_output(["git","ls-tree","-r",ref],text=True).splitlines() if s.split()[1]=="blob"}
base,cur,stable=map(blobs,(BASE,"HEAD",STABLE))
assert all(cur.get(p)==h for p,h in base.items()),"pre-existing tracked blob changed"
assert all(cur.get(p)==h for p,h in stable.items() if p.startswith("code/")),"stable code mismatch"
# The first three counts are from their canonical summaries/protocols.
ranges={"P1":(14005001,10,9201),"P2":(20261301,5,9301),"P3":(14006001,5,9401),"IW1":(14007001,10,9501),"BP1":(14009001,5,9701),"RT1":(20261501,5,9901),"CS1":(14011001,10,10101),"MC1":(20261701,5,10301)}
pairsets={k:{(d+i,s+i) for i in range(n)} for k,(d,n,s) in ranges.items()}
assert len(set.union(*pairsets.values()))==sum(map(len,pairsets.values()))
assert len({s for ps in pairsets.values() for d,s in ps})==sum(map(len,pairsets.values()))
counts={"P1":(50,50),"P2":(460,460),"P3":(50,50)}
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
M["mc1"]={"status":"complete","original_run":47141178676,"recovery_run":47150142238,"completed":45,"original":33,"recovered":12,"excluded_cancelled_attempt":47149359393,"artifacts":[{"file":f,"sha256":hashlib.sha256((mc/f).read_bytes()).hexdigest()} for f in ("mc1-final-summary.json","mc1-lock.json","environment.json")]}
(E/"followup_manifest.json").write_text(json.dumps(M,indent=2)+"\n")
audit={"campaign_counts":counts,"registered":785,"completed":782,"scientific_failures":3,"distinct_registered_seed_pairs_across_eight_campaigns":True,"old_tracked_blobs_preserved_at_integration":True,"all_stable_code_blobs_identical":True,"mc1_unique_confirmation_records":45,"scope":"Protocol seed ranges and canonical summary block keys; finite-data samples may overlap, and historical diagnostics are not exhaustively deduplicated here."}
(E/"confirmation_overlap_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
print("INTEGRATION_AUDIT",json.dumps(audit))

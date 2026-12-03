import json,hashlib,subprocess
from pathlib import Path
root=Path("experiments")
manifest=json.loads((root/"followup_manifest.json").read_text())
def read(folder,name):return json.loads((root/folder/"evidence"/name).read_text())
iw=read("inclusion_weighting","iw1-summary.json")
bp=read("bayesian_pruning","bp1-summary.json")
rt=read("real_data_tuning","rt1-final-summary.json")
cs=read("controller_sweep","cs1-summary.json")
assert iw["protocol"]=="IW1-v1" and iw["expected"]==30 and iw["completed"]==27
assert len(iw["failures"])==3 and all("RepresentationInfeasible" in v["error"] for v in iw["failures"])
assert iw["summaries"]["unweighted"]["successes"]==4 and iw["summaries"]["detached"]["successes"]==4
assert bp["protocol"]=="BP1-v1" and bp["expected"]==bp["completed"]==10 and bp["successes"]==0
assert rt["protocol"]=="RT1-v1" and rt["expected"]==rt["completed"]==120 and rt["successes"]==47
assert cs["protocol"]=="CS1-v1" and cs["expected"]==cs["completed"]==20 and cs["fixed_config"]=="20"
assert cs["successes"]==2
for study in manifest["studies"]:
    for a in study["artifacts"]:
        f=root/study["folder"]/"evidence"/a["file"]
        assert f.is_file(),f
        a["sha256"]=hashlib.sha256(f.read_bytes()).hexdigest()
# Verify all code blobs against stable reference fetched separately by workflow.
def code_blobs(ref):
    entries=subprocess.check_output(["git","ls-tree","-r",ref,"--","code/"],text=True).splitlines()
    return {line.split("\t",1)[1]:line.split("\t",1)[0].split()[2] for line in entries if line.split()[1]=="blob"}
stable=code_blobs(manifest["stable_pin"])
current=code_blobs("HEAD")
assert stable and all(current.get(p)==sha for p,sha in stable.items()),"stable code mismatch"
extras={p:sha for p,sha in current.items() if p not in stable}
assert extras=={"code/fixed_bayesian.py":"d22bc219fc09dc45dedfbdb012caddafadf313e6","code/fixed_mlp.py":"62dc6f2bcfee383ed3c7fed37673270ec999f863","code/tabular_data.py":"1d0515913c37fb2152ce22c92e8298c8602fd204"},extras
manifest["code_verification"]={"stable_blobs":len(stable),"all_stable_blobs_identical":True,"extra_comparator_blobs":extras}
(root/"followup_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print("FOLLOWUP_VERIFIED",json.dumps({"iw_completed":iw["completed"],"iw_scientific_failures":len(iw["failures"]),"bp_successes":bp["successes"],"rt_successes":rt["successes"],"cs_successes":cs["successes"]}))

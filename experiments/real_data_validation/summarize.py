"""P2-v1 endpoint analysis; retain missing and failed cells; never select on test."""
import argparse, json, statistics as st
from pathlib import Path
from collections import Counter
TASKS=("BreastCancer","WineCultivarBinary","Digits9Rare","Spambase")
TARGETS=(.15,.30,.50)
WIDTHS=(2,4,8,24)
RAW={
 "BreastCancer":"3019c221882c9c756a9b1c76da7ad72cf606ffe8e51791044aeaadeb33efbd12",
 "WineCultivarBinary":"0a32a4ceabde1e86a3682858bedd542b488f02d79d4622d23ea89e8a6d409bb4",
 "Digits9Rare":"f9d970c0003deaa968a4ff0faec84d5e7c258cdba5bbd7e10b4082f6467b452e",
 "Spambase":"ac5f1044ec0e8fcde656ad01b11dcb23b294c852a64c1a0ca68be767a5e1e790"}
def key(r):return (r["task"],r["block"],r["method"],r["epsilon"],r["width"])
def mean(v):return st.mean(v) if v else None
def median(v):return st.median(v) if v else None
def compare(r,b):
 if r is None or b is None:return None
 n=r["test"]["nll"]-b["test"]["nll"]
 return dict(nll_difference=n,accuracy_difference=r["test"]["accuracy"]-b["test"]["accuracy"],
  capacity_ratio=r["physical_connections"]/b["physical_connections"],
  kl_ratio=r["joint_kl"]/b["joint_kl"] if r["joint_kl"] is not None and b["joint_kl"] else None,
  smaller=r["physical_connections"]<b["physical_connections"],nll_within=n<=.015,
  reference_width=b["width"],rcl_connections=r["physical_connections"],reference_connections=b["physical_connections"])
def summarize_pair(rows):
 v=[x for x in rows if x is not None]
 return dict(pairs=len(v),median_capacity_reduction=median([1-x["capacity_ratio"] for x in v]),
  mean_nll_difference=mean([x["nll_difference"] for x in v]),
  mean_accuracy_difference=mean([x["accuracy_difference"] for x in v]),
  median_kl_ratio=median([x["kl_ratio"] for x in v if x["kl_ratio"] is not None]),
  successes=sum(x["smaller"] and x["nll_within"] for x in v))
def endpoint(rows):
 v=[x for x in rows if x is not None]
 return dict(completed=len(v),train_feasible=sum(x["train_target_met"] is True for x in v),
  native_ce_feasible=sum(x.get("native_ce_target_met") is True for x in v),
  mean_test_nll=mean([x["test"]["nll"] for x in v]),
  mean_test_accuracy=mean([x["test"]["accuracy"] for x in v]),
  mean_test_balanced_accuracy=mean([x["test"]["balanced_accuracy"] for x in v]),
  mean_test_auroc=mean([x["test"]["auroc"] for x in v]),
  mean_test_ap=mean([x["test"]["average_precision"] for x in v]),
  mean_joint_kl=mean([x["joint_kl"] for x in v if x["joint_kl"] is not None]),
  median_physical_connections=median([x["physical_connections"] for x in v]),
  median_expected_connections=median([x["expected_connections"] for x in v if x["expected_connections"] is not None]),
  mean_wall_seconds=mean([x["wall_seconds"] for x in v]))
def main():
 p=argparse.ArgumentParser();p.add_argument("--records",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 expected=set()
 for t in TASKS:
  for b in range(1,6):
   expected|={(t,b,m,e,w) for m in ("rcl","awn_c") for e in TARGETS for w in (None,)}
   expected|={(t,b,"bayes",e,w) for e in TARGETS for w in WIDTHS}
   expected|={(t,b,"mlp",None,w) for w in WIDTHS}
   expected.add((t,b,"awn_best",None,None))
 assert len(expected)==460
 records={};failures={};hashes={}
 for path in a.records.rglob("result.json"):
  r=json.loads(path.read_text());k=key(r);assert k in expected and k not in records
  assert r["protocol"]=="P2-v1" and r["phase"]=="confirmation" and r["test_scored"] is True
  assert r["steps"]==8000 and r["split"]==20261300+r["block"] and r["seed"]==9300+r["block"]
  assert r["raw_sha256"]==RAW[r["task"]],k
  b=k[:2];assert hashes.setdefault(b,r["hashes"])==r["hashes"],k
  records[k]=r
 for path in a.records.rglob("failure.json"):
  r=json.loads(path.read_text());k=key(r);assert k in expected and k not in failures
  failures[k]=r
 assert not (records.keys()&failures.keys())
 def get(t,b,m,e=None,w=None):return records.get((t,b,m,e,w))
 results=[]
 for t in TASKS:
  response=[]
  for b in range(1,6):
   x=get(t,b,"rcl",.15);y=get(t,b,"rcl",.50)
   both=bool(x and y and x["train_target_met"] and y["train_target_met"])
   response.append(dict(block=b,both_feasible=both,
     kl_difference=x["joint_kl"]-y["joint_kl"] if x and y else None,
     expected_connection_difference=x["expected_connections"]-y["expected_connections"] if x and y else None,
     physical_connection_difference=x["physical_connections"]-y["physical_connections"] if x and y else None,
     success=bool(both and x["joint_kl"]>y["joint_kl"])))
  by_target=[]
  for e in TARGETS:
   pairs={k:[] for k in ("bayes8","selected_bayes","selected_mlp","awn_c","awn_best")}
   details=[]
   for b in range(1,6):
    r=get(t,b,"rcl",e);f=get(t,b,"bayes",e,8)
    both=bool(r and f and r["train_target_met"] and f["train_target_met"])
    def choose(method):
     if not r:return None
     pool=[get(t,b,method,e if method=="bayes" else None,w) for w in WIDTHS]
     pool=[z for z in pool if z and (method!="bayes" or z["train_target_met"]) and z["validation"]["nll"]<=r["validation"]["nll"]+.015]
     return min(pool,key=lambda z:(z["physical_connections"],z["validation"]["nll"],z["width"])) if pool else None
    sb=choose("bayes");sm=choose("mlp")
    comparisons=dict(bayes8=compare(r,f) if both else None,
      selected_bayes=compare(r,sb) if r and r["train_target_met"] else None,
      selected_mlp=compare(r,sm),awn_c=compare(r,get(t,b,"awn_c",e)),awn_best=compare(r,get(t,b,"awn_best")))
    for k,v in comparisons.items():pairs[k].append(v)
    details.append(dict(block=b,shared_train_feasible_bayes8=both,**comparisons))
   by_target.append(dict(epsilon=e,arms={
      "rcl":endpoint([get(t,b,"rcl",e) for b in range(1,6)]),
      "bayes8":endpoint([get(t,b,"bayes",e,8) for b in range(1,6)]),
      "awn_c":endpoint([get(t,b,"awn_c",e) for b in range(1,6)]),
      "awn_best":endpoint([get(t,b,"awn_best") for b in range(1,6)]),
      **{"bayes"+str(w):endpoint([get(t,b,"bayes",e,w) for b in range(1,6)]) for w in (2,4,24)},
      **{"mlp"+str(w):endpoint([get(t,b,"mlp",None,w) for b in range(1,6)]) for w in WIDTHS}},
      comparisons={k:summarize_pair(v) for k,v in pairs.items()},blocks=details))
  results.append(dict(task=t,target_response_successes=sum(r["success"] for r in response),
    target_response_consistent=sum(r["success"] for r in response)>=4,target_response=response,targets=by_target))
 out=dict(protocol="P2-v1",expected=460,completed=len(records),failed=len(failures),missing=len(expected-records.keys()-failures.keys()),
  counts_by_method=dict(Counter(r["method"] for r in records.values())),
  risk_checks=sum(r.get("boundary_checks",0) for r in records.values()),
  risk_violations=sum(r.get("boundary_violations",0) for r in records.values()),
  results=results,records=list(records.values()),failures=list(failures.values()),missing_keys=sorted(expected-records.keys()-failures.keys(),key=str))
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
 print("P2_COUNTS",json.dumps({k:out[k] for k in ("expected","completed","failed","missing","counts_by_method","risk_checks","risk_violations")}))
 print("P2_DATASET_RESULTS",json.dumps(results,allow_nan=False))
if __name__=="__main__":main()

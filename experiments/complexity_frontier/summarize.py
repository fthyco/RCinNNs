"""P3-v1 validation-only envelope selection across predeclared configurations."""
import argparse,json,statistics as st
from pathlib import Path
from collections import Counter
TARGETS=(.15,.30,.50)
ARMS=("rcl","awn_c1","awn_c100","awn_best")
FAMILIES={"rcl":("rcl",),"awn_c1":("awn_c1",),"awn_c100":("awn_c100",),"awn_best":("awn_best",),"awn_c_union":("awn_c1","awn_c100")}
BUDGETS={**{f"updates_{v}":("step",v) for v in (8000,16000,32000)},**{f"cpu_{v}":("cpu_seconds",v) for v in (60,120,240)}}
QUALITY=(.05,.10,.15,.20,.30,.50)
CAPACITY=(128,512,2048,8192,32768)
def mean(v):return st.mean(v) if v else None
def median(v):return st.median(v) if v else None
def key(r):return (r["block"],r["arm"],r["epsilon"])
def main():
 p=argparse.ArgumentParser();p.add_argument("--records",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 expected={(b,m,e) for b in range(1,6) for m in ARMS for e in ((None,) if m=="awn_best" else TARGETS)}
 records={};failures={};hashes={}
 for path in a.records.rglob("record.json"):
  r=json.loads(path.read_text());k=key(r)
  assert k in expected and k not in records
  assert r["protocol"]=="P3-v1" and r["phase"]=="confirmation" and r["test_scored"] and r["steps"]==32000
  assert r["data_seed"]==14006000+k[0] and r["model_seed"]==9400+k[0]
  assert hashes.setdefault(k[0],r["hashes"])==r["hashes"]
  records[k]=r
 for path in a.records.rglob("failure.json"):
  r=json.loads(path.read_text());k=key(r);assert k in expected and k not in failures;failures[k]=r
 assert not records.keys()&failures.keys()
 cases=[]
 for budget in BUDGETS:
  for kind,limits in (("quality",QUALITY),("capacity",CAPACITY)):
   for lim in limits:
    rows=[]
    for b in range(1,6):
     selected={}
     for family,arms in FAMILIES.items():
      candidates=[]
      for k,r in records.items():
       if k[0]!=b or k[1] not in arms:continue
       z=r["selections"][f"{budget}/{kind}/{lim}"]
       if z is not None:candidates.append((r,z))
      if not candidates:selected[family]=None;continue
      def rank(pair):
       r,z=pair
       base=(z["connections"],z["nll"],z["step"]) if kind=="quality" else (z["nll"],z["connections"],z["step"])
       return (*base,r["arm"],r["epsilon"] or 0.)
      r,z=min(candidates,key=rank)
      selected[family]=dict(arm=r["arm"],epsilon=r["epsilon"],validation=z,test=r["test_scores"][str(z["step"])])
     rows.append(dict(block=b,selected=selected))
    contrasts={}
    for family in FAMILIES:
     if family=="rcl":continue
     pairs=[(r["selected"]["rcl"],r["selected"][family]) for r in rows if r["selected"]["rcl"] and r["selected"][family]]
     eligible=[(x,y) for x,y in pairs if kind=="capacity" or max(x["test"]["nll"],y["test"]["nll"])<=lim+.015]
     success=sum((x["validation"]["connections"]<y["validation"]["connections"] and x["test"]["nll"]<=y["test"]["nll"]+.015) if kind=="quality" else x["test"]["nll"]<y["test"]["nll"] for x,y in eligible)
     contrasts[family]=dict(validation_pairs=len(pairs),test_eligible=len(eligible),successes=success,
      median_capacity_reduction=median([1-x["validation"]["connections"]/y["validation"]["connections"] for x,y in eligible]),
      mean_nll_difference=mean([x["test"]["nll"]-y["test"]["nll"] for x,y in eligible]),
      mean_accuracy_difference=mean([x["test"]["accuracy"]-y["test"]["accuracy"] for x,y in eligible]))
    cases.append(dict(budget=budget,kind=kind,limit=lim,contrasts=contrasts,blocks=rows))
 out=dict(protocol="P3-v1",expected=len(expected),completed=len(records),failed=len(failures),missing=len(expected-records.keys()-failures.keys()),
   hardware=dict(Counter(r["cpu_model"] for r in records.values())),risk_checks=sum(r["details"].get("step_checks",0) for r in records.values()),
   risk_violations=sum(r["details"].get("step_violations",0) for r in records.values()),cases=cases,
   failures=list(failures.values()),missing_keys=sorted(expected-records.keys()-failures.keys(),key=str))
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
 print("P3_COUNTS",json.dumps({k:out[k] for k in ("expected","completed","failed","missing","hardware","risk_checks","risk_violations")}))
 print("P3_CASES",json.dumps([{k:v for k,v in c.items() if k!="blocks"} for c in cases]))
if __name__=="__main__":main()

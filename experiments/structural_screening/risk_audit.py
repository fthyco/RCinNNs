"""Compare risk allocations, without changing the trained model."""
import json,math,sys,random,time
from pathlib import Path
from statistics import NormalDist
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'code').exists():ROOT=ROOT.parent
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'code'/'src')]
from risk_repair import joint_risk,repair

def alloc(mu,sigma,cuts,d):
    z=NormalDist().inv_cdf(d)
    return tuple(next((i+1 for i,c in enumerate(cuts) if c<=a+b*z),len(cuts)) for a,b in zip(mu,sigma))
def conn(w):return 2*w[0]+sum(a*b for a,b in zip(w,w[1:]))+w[-1]
def audit(case):
    mu,sigma,cuts=[case[k] for k in ('mu','sigma','cuts')];cap=(len(cuts),)*len(mu);d=.01;l=len(mu)
    equal=alloc(mu,sigma,cuts,-math.expm1(math.log1p(-d)/l));union=alloc(mu,sigma,cuts,d/l)
    st=time.perf_counter();r=repair(mu,sigma,cuts,equal);elapsed=time.perf_counter()-st
    rc=joint_risk(mu,sigma,cuts,cap);assert (r.status=='infeasible')==(rc>d+1e-12)
    if r.status!='infeasible':assert r.risk<=d+1e-12
    result=dict(case=case,cap_risk=rc,equal=dict(widths=equal,risk=joint_risk(mu,sigma,cuts,equal),connections=conn(equal)),union=dict(widths=union,risk=joint_risk(mu,sigma,cuts,union),connections=conn(union)),repair=dict(widths=r.widths,risk=r.risk,connections=conn(r.widths),status=r.status,increments=r.increments,seconds=elapsed))
    return result
if __name__=='__main__':
    inp=Path(sys.argv[1]);out=Path(sys.argv[2]);states=json.loads(inp.read_text())['states'];cuts=states[0]['cuts'];rng=random.Random(42)
    # synthetic cap-focused stress: choose median width from 8 to 110 and sigma .05-.6
    cases=[dict(id=i,mu=[math.log(math.expm1(-math.log(.1)/rng.uniform(8,110))) for _ in range(3)],sigma=[rng.uniform(.05,.6) for _ in range(3)],cuts=cuts) for i in range(256)]
    cases.append(dict(id='known_feasible_cap_saturation',mu=[-3.0086137070510097,-.5268808284755515,-.5268808284755515],sigma=[.3]*3,cuts=cuts))
    rows={k:[audit(v) for v in vs] for k,vs in [('training',states),('stress',cases)]}
    summary={}
    for k,rs in rows.items():
        valid=[r for r in rs if r['cap_risk']<=.01+1e-12]
        summary[k]=dict(n=len(rs),cap_feasible=len(valid),cap_infeasible=len(rs)-len(valid),equal_false_infeasible=sum(r['equal']['risk']>.01+1e-12 for r in valid),union_false_infeasible=sum(r['union']['risk']>.01+1e-12 for r in valid),repaired=sum(r['repair']['status']=='repaired' for r in rs),repair_failures=sum(r['repair']['status']=='infeasible' for r in valid),repair_seconds=sum(r['repair']['seconds'] for r in rs),equal_connections_mean=sum(r['equal']['connections'] for r in valid)/max(1,len(valid)),union_connections_mean=sum(r['union']['connections'] for r in valid)/max(1,len(valid)),repair_connections_mean=sum(r['repair']['connections'] for r in valid)/max(1,len(valid)))
    out.write_text(json.dumps(dict(summary=summary,rows=rows),indent=2));print(json.dumps(summary,indent=2))

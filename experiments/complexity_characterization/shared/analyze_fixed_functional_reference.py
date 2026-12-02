import csv,json, numpy as np
from scipy.stats import binomtest
from collections import defaultdict
from pathlib import Path
R=Path(__file__).resolve().parent
rows=list(csv.DictReader(open(R/'t1c_audit.csv')));result={'completed_runs':len(rows),'planned_runs':60,'families':{}}
for fam in ('oscillatory','teacher'):
 a=[r for r in rows if r['family']==fam];by=defaultdict(dict)
 for r in a:by[int(r['block'])][int(r['m'])]=r
 blocks=[d for d in by.values() if len(d)==3];complete=[r for d in blocks for r in d.values()];avg=lambda z,k:float(np.mean([float(r[k]) for r in z])) if z else None
 levels=[]
 for m in (1,2,4):
  q=[r for r in complete if int(r['m'])==m];p=[r for r in q if r['fixed_feasible']=='True' and r['diva_feasible']=='True'];levels.append(dict(m=m,n=len(q),fixed_feasible=sum(r['fixed_feasible']=='True' for r in q),diva_feasible=sum(r['diva_feasible']=='True' for r in q),fixed_parameter_kl=avg(q,'fixed_parameter_kl'),diva_joint_kl=avg(q,'diva_joint_kl'),fixed_nll=avg(q,'fixed_nll'),diva_nll=avg(q,'diva_nll'),fixed_work=avg(q,'fixed_work'),diva_work=avg(q,'diva_work'),fixed_connections=avg(q,'fixed_connections'),diva_connections=avg(q,'diva_connections'),both_feasible=len(p),matched_feasible_fixed_nll=avg(p,'fixed_nll'),matched_feasible_diva_nll=avg(p,'diva_nll'),matched_feasible_fixed_work=avg(p,'fixed_work'),matched_feasible_diva_work=avg(p,'diva_work')))
 s=dict(completed_runs=len(a),complete_blocks=len(blocks),levels=levels,strict_fixed_parameter_kl_increase=sum(float(d[1]['fixed_parameter_kl'])<float(d[2]['fixed_parameter_kl'])<float(d[4]['fixed_parameter_kl']) for d in blocks),fixed_composite_success=sum(all(d[m]['fixed_feasible']=='True' for m in (1,2,4)) and float(d[1]['fixed_parameter_kl'])<float(d[2]['fixed_parameter_kl'])<float(d[4]['fixed_parameter_kl']) for d in blocks))
 for tag,subset in [('all_complete_blocks',complete),('both_feasible',[r for r in complete if r['fixed_feasible']=='True' and r['diva_feasible']=='True'])]:
  if not subset:continue
  s[tag]=dict(n=len(subset),fixed_feasible=sum(r['fixed_feasible']=='True' for r in subset),diva_feasible=sum(r['diva_feasible']=='True' for r in subset),diva_lower_nll=sum(float(r['diva_nll'])<float(r['fixed_nll']) for r in subset),diva_lower_work=sum(float(r['diva_work'])<float(r['fixed_work']) for r in subset),diva_fewer_connections=sum(float(r['diva_connections'])<float(r['fixed_connections']) for r in subset),diva_lower_nll_and_work=sum(float(r['diva_nll'])<float(r['fixed_nll']) and float(r['diva_work'])<float(r['fixed_work']) for r in subset),mean_nll_delta=avg(subset,'diva_nll')-avg(subset,'fixed_nll'),mean_work_ratio=avg(subset,'diva_work')/avg(subset,'fixed_work'),mean_connection_ratio=avg(subset,'diva_connections')/avg(subset,'fixed_connections'))
 if len(blocks)==10:
  rng=np.random.default_rng(20261201);contrasts=[]
  for lo,hi in ((1,2),(2,4)):
   x=np.array([float(d[hi]['fixed_parameter_kl'])-float(d[lo]['fixed_parameter_kl']) for d in blocks]);nz=x[x!=0];p=binomtest(int((nz>0).sum()),len(nz),.5,alternative='greater').pvalue if len(nz) else 1.;ci=np.quantile(rng.choice(x,(10000,len(x)),replace=True).mean(1),[.025,.975]);contrasts.append(dict(lo=lo,hi=hi,mean=float(x.mean()),median=float(np.median(x)),ci95=ci.tolist(),p=p))
  mx=0
  for j,c in enumerate(sorted(contrasts,key=lambda x:x['p'])):mx=max(mx,min(1,c['p']*(2-j)));c['holm_p']=mx
  s['contrasts']=contrasts
 result['families'][fam]=s
(R/'t1c_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

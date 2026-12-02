import csv,json,math
from pathlib import Path
import numpy as np
from scipy.stats import friedmanchisquare
R=Path(__file__).resolve().parent
arms=['representative','redundant','undercovered','informative']
rows=[r for r in csv.DictReader((R/'t23_audit.csv').open()) if r['group']=='T3A']
valid=[r for r in rows if r['audit']=='pass']; rng=np.random.default_rng(43831)
metrics=['joint_kl','structural_kl','weight_kl','nll','marginal_nll','train_nll','validation_nll','clean_accuracy','physical_connections','expected_connections','work','unique','multiplicity_ess','occupied_bins_64','mean_boundary_distance','effective_scale','mean_logged_effective_scale']
def f(r,k):return float(r[k])
def avg(rr,k):return float(np.mean([f(r,k) for r in rr]))
def feasible(r):return r['status']=='completed_feasible'
def write(name,rr):
 if not rr:return
 with (R/name).open('w',newline='') as h:
  w=csv.DictWriter(h,list(dict.fromkeys(k for r in rr for k in r)));w.writeheader();w.writerows(rr)
by={(int(r['block']),int(r['m']),r['arm']):r for r in valid}
profiles=[]; effects=[]; statistics=[]; complete={}
for m in (1,2):
 blocks=[b for b in range(1,11) if all((b,m,a) in by for a in arms)]; complete[str(m)]=blocks
 for a in arms:
  rr=[r for r in valid if int(r['m'])==m and r['arm']==a]
  if not rr:continue
  p=dict(m=m,arm=a,n=len(rr),feasible=sum(map(feasible,rr)),risk_checks=sum(int(r['risk_checks']) for r in rr),risk_violations=sum(int(r['risk_violations']) for r in rr));p.update({k:avg(rr,k) for k in metrics});p['duplicate_fraction']=1-p['unique']/2048
  uninterrupted=[]
  for r in rr:
   log=R/'t23_logs'/(r['id']+'.json')
   if log.exists():
    lm=json.loads(log.read_text())
    if lm.get('status')=='completed' and not lm.get('resumed_from_step') and 'wall_seconds' in lm:uninterrupted.append(f(r,'wall_seconds'))
  p['wall_n_uninterrupted']=len(uninterrupted);p['mean_wall_seconds_uninterrupted']=float(np.mean(uninterrupted)) if uninterrupted else None
  profiles.append(p)
  if a=='representative' or not blocks:continue
  for k in ['joint_kl','nll','marginal_nll','physical_connections','work','effective_scale']:
   diff=np.array([f(by[b,m,a],k)-f(by[b,m,'representative'],k) for b in blocks]);boot=diff[rng.integers(0,len(diff),size=(10000,len(diff)))].mean(axis=1);effects.append(dict(m=m,arm=a,metric=k,n=len(diff),mean=float(diff.mean()),median=float(np.median(diff)),ci95_low=float(np.quantile(boot,.025)),ci95_high=float(np.quantile(boot,.975)),positive=int((diff>0).sum()),negative=int((diff<0).sum())))
 if len(blocks)==10:
  t,p=friedmanchisquare(*[[f(by[b,m,a],'joint_kl') for b in blocks] for a in arms]);statistics.append(dict(m=m,statistic=float(t),p=float(p),kendall_w=float(t/(len(blocks)*(len(arms)-1)))))
if len(statistics)==2:
 prev=0
 for j,r in enumerate(sorted(statistics,key=lambda r:r['p'])):prev=max(prev,min(1.,(len(statistics)-j)*r['p']));r['holm_p']=prev
info=dict(n_audited=len(valid),n_audit_failed=len(rows)-len(valid),complete=len(valid)==80,complete_blocks=complete,profiles=profiles,statistics=statistics,effects=effects,feasible=sum(map(feasible,valid)),risk_checks=sum(int(r['risk_checks']) for r in valid),risk_violations=sum(int(r['risk_violations']) for r in valid),sampling_weight_control='not executed; hard support changes violate positivity; coverage not causally isolated from empirical weighting')
write('t3a_runs.csv',rows);write('t3a_profile_summary.csv',profiles);write('t3a_paired_effects.csv',effects);write('t3a_friedman.csv',statistics)
(R/'t3a_summary.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps({k:v for k,v in info.items() if k!='effects'},indent=2))

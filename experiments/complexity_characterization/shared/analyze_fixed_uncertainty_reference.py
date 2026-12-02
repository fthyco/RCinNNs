"""Exploratory analysis frozen before remaining reference runs. No cross-KL comparison."""
import csv,json,statistics,itertools,math
from pathlib import Path
import numpy as np
from scipy.stats import friedmanchisquare,binomtest
R=Path(__file__).resolve().parent
arms=['homogeneous','heterogeneous','localized','boundary','away']
def read(p):return list(csv.DictReader(p.open()))
def write(p,rows):
 if not rows:return
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
manifest=json.loads((R/'t2_fixed_manifest.json').read_text());a=read(R/'t2_fixed_audit.csv');d={r['id']:r for r in read(R/'t23_audit.csv') if r['group']=='T2A' and r['audit']=='pass'};assert len(d)==100
pairs=[]
for x in a:
 if x['audit']!='pass':continue
 y=d[x['id'][2:]];assert all(x[k]==y[k] for k in ('block','m','arm'));assert math.isclose(float(x['epsilon']),float(y['epsilon']),abs_tol=1e-10);assert math.isclose(float(x['entropy']),float(y['entropy']),abs_tol=1e-10)
 row=dict(id=x['id'],paired_id=y['id'],block=int(x['block']),m=int(x['m']),arm=x['arm'],fixed_feasible=x['status']=='completed_feasible',diva_feasible=y['status']=='completed_feasible',fixed_parameter_kl=float(x['parameter_kl']),diva_joint_kl=float(y['joint_kl']),diva_weight_kl=float(y['weight_kl']),diva_structural_kl=float(y['structural_kl']),fixed_validation_excess=float(x['validation_nll'])-float(y['validation_entropy']),diva_validation_excess=float(y['validation_excess']),entropy=float(x['entropy']),theoretical_entropy=float(y['theoretical_entropy']),fixed_wall_seconds=float(x['wall_seconds']))
 for k in ('nll','marginal_nll','excess','physical_connections','work','clean_accuracy','train_nll','validation_nll'):
  row['fixed_'+k]=float(x[k]);row['diva_'+k]=float(y[k]);row['delta_'+k]=float(y[k])-float(x[k])
 row['both_feasible']=row['fixed_feasible'] and row['diva_feasible'];row['validation_matched']=abs(row['fixed_validation_excess']-row['diva_validation_excess'])<=.01
 pairs.append(row)
write(R/'t2d_pairs.csv',pairs)
complete={m:[b for b in range(1,11) if {r['arm'] for r in pairs if r['m']==m and r['block']==b}==set(arms)] for m in (1,2)}
stats=[]; profiles=[]; effects=[]; subset=[]
def mean(rs,k):return statistics.mean(r[k] for r in rs)
def summary(rs):
 n=len(rs)
 return dict(n=n,diva_feasible=sum(r['diva_feasible'] for r in rs),fixed_feasible=sum(r['fixed_feasible'] for r in rs),both_feasible=sum(r['both_feasible'] for r in rs),quality_matched=sum(r['validation_matched'] for r in rs),quality_matched_both_feasible=sum(r['validation_matched'] and r['both_feasible'] for r in rs),**{k:mean(rs,k) for k in ('fixed_parameter_kl','diva_joint_kl','fixed_nll','diva_nll','fixed_marginal_nll','diva_marginal_nll','fixed_excess','diva_excess','fixed_physical_connections','diva_physical_connections','fixed_work','diva_work','fixed_clean_accuracy','diva_clean_accuracy')},connection_reduction=1-mean(rs,'diva_physical_connections')/mean(rs,'fixed_physical_connections'),work_reduction=1-mean(rs,'diva_work')/mean(rs,'fixed_work')) if n else dict(n=0)
for m in (1,2):
 rs=[r for r in pairs if r['m']==m and r['block'] in complete[m]]
 for arm in arms:
  sub=[r for r in rs if r['arm']==arm]
  if sub:profiles.append(dict(m=m,arm=arm,**summary(sub)))
 if rs:
  subset.append(dict(m=m,subset='all complete blocks',**summary(rs)))
  subset.append(dict(m=m,subset='both feasible',**summary([r for r in rs if r['both_feasible']])))
  subset.append(dict(m=m,subset='both feasible and validation matched',**summary([r for r in rs if r['both_feasible'] and r['validation_matched']])))
 if len(complete[m])==10:
  idx={(r['block'],r['arm']):r for r in rs};arr=np.array([[idx[b,arm]['fixed_parameter_kl'] for arm in arms] for b in complete[m]])
  q,p=friedmanchisquare(*arr.T);stats.append(dict(m=m,n_blocks=10,statistic=float(q),p=float(p),kendall_w=float(q/40)))
  rng=np.random.default_rng(20261201+m); ix=rng.integers(0,10,(20000,10))
  for k in ('nll','excess','marginal_nll','physical_connections','work','clean_accuracy'):
   arr=np.array([mean([r for r in rs if r['block']==b],'delta_'+k) for b in complete[m]]);lo,hi=np.quantile(arr[ix].mean(1),[.025,.975]);effects.append(dict(m=m,metric=k,mean_diva_minus_fixed=float(arr.mean()),ci_low=float(lo),ci_high=float(hi)))
  # Within-block dependence across profiles: inference on feasibility uses block bootstrap, not pooled McNemar.
  arr=np.array([statistics.mean(int(r['diva_feasible'])-int(r['fixed_feasible']) for r in rs if r['block']==b) for b in complete[m]]);lo,hi=np.quantile(arr[ix].mean(1),[.025,.975]);effects.append(dict(m=m,metric='feasibility_rate',mean_diva_minus_fixed=float(arr.mean()),ci_low=float(lo),ci_high=float(hi)))
  for arm in arms:
   sub=[r for r in rs if r['arm']==arm];b=sum(r['diva_feasible'] and not r['fixed_feasible'] for r in sub);c=sum(r['fixed_feasible'] and not r['diva_feasible'] for r in sub);effects.append(dict(m=m,metric='feasibility_exact_mcnemar_'+arm,diva_only=b,fixed_only=c,p=float(binomtest(b,b+c,.5).pvalue) if b+c else 1.))
if len(stats)==2:
 adj=0
 for i,r in enumerate(sorted(stats,key=lambda x:x['p'])):adj=max(adj,min(1,(2-i)*r['p']));r['holm_p']=adj
else:stats=[]
write(R/'t2d_profile_summary.csv',profiles);write(R/'t2d_subset_summary.csv',subset);write(R/'t2d_friedman.csv',stats);write(R/'t2d_paired_effects.csv',effects)
info=dict(n_audited=len(pairs),complete_blocks=complete,failed_audits=[r['id'] for r in a if r['audit']!='pass'],complete=len(pairs)==100,statistics=stats,profiles=profiles,subsets=subset,effects=effects,all_pairs=summary(pairs),analysis='exploratory; DIVA and first five fixed results known before plan; block bootstrap (descriptive, non-simultaneous), single fixed width; no direct KL comparison')
(R/'t2d_summary.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps({k:v for k,v in info.items() if k not in ('profiles','effects')},indent=2))

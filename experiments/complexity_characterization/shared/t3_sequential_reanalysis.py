import csv,json,sys,math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
R=Path(__file__).resolve().parent; P=R.parent/'DIVA_T123_Targeted_T1C'/'statistical_results'
sys.path[:0]=[str(R/'experiments/representational_complexity'),str(R/'experiments/priority_investigations')]
import corrective as c
from reference_solver import load_model
import torch
torch.set_num_threads(1);c.c.o.install('fused');c.c.RefModel.formulation='latent'
final=list(csv.DictReader(open(P/'new_and_matched_final.csv'))); stages=list(csv.DictReader(open(P/'new_and_matched_stages.csv')));groups={int(r['block']):{} for r in final}
for r in final:groups[int(r['block'])][r['arm']]=r
arms=('retain','restart','frozen','fixed_warm','fixed_restart','optimizer_reset')
assert all(set(arms)<=set(g) for g in groups.values())
rows=[]
for b,g in sorted(groups.items()):
 f=lambda arm,metric:float(g[arm][metric]);d=f('restart','conditional_nll')-f('retain','conditional_nll');fw=f('fixed_restart','conditional_nll')-f('fixed_warm','conditional_nll');rows.append(dict(block=b,m=int(g['retain']['m']),diva_nll_gain=d,fixed_nll_gain=fw,incremental_nll_gain=d-fw,diva_log_work_gain=math.log(f('restart','total_work')/f('retain','total_work')),fixed_log_work_gain=math.log(f('fixed_restart','total_work')/f('fixed_warm','total_work')),frozen_minus_retain_nll=f('frozen','conditional_nll')-f('retain','conditional_nll'),frozen_work_ratio=f('frozen','total_work')/f('retain','total_work'),frozen_within_margin=f('frozen','conditional_nll')-f('retain','conditional_nll')<=.01,optimizer_reset_minus_retain_nll=f('optimizer_reset','conditional_nll')-f('retain','conditional_nll')))
rng=np.random.default_rng(615221);idx=rng.integers(0,len(rows),(10000,len(rows)));results={}
for k in ('diva_nll_gain','fixed_nll_gain','incremental_nll_gain','diva_log_work_gain','fixed_log_work_gain','frozen_minus_retain_nll','frozen_work_ratio','optimizer_reset_minus_retain_nll'):
 x=np.array([r[k] for r in rows]);results[k]=dict(mean=float(x.mean()),bootstrap_ci95=np.quantile(x[idx].mean(1),[.025,.975]).tolist(),positive=int((x>0).sum()),n=len(x))
results['frozen_within_margin']=sum(r['frozen_within_margin'] for r in rows);results['interpretation']='Exploratory paired reanalysis; not preregistered before historical outcomes. No unique structural effect inferred from retention or interaction alone. Work is proxy. Fixed warm/restart are same width.'
for r in stages:
 if r['arm'] in ('fixed_warm','fixed_restart'):continue
 d=R/('new_runs' if r['id'].startswith('N3') else 'runs')/r['id'];p=d/f'stage_{r["step"]}_checkpoint.pt';ck=torch.load(p,weights_only=False);a=SimpleNamespace(**ck['config']);m=load_model(ck,a);k=[float(x.detach()) for x in m.costs()];assert math.isclose(sum(k),float(r['joint_kl']),rel_tol=1e-7,abs_tol=1e-7),(r['id'],r['step']);r['structural_kl']=k[0];r['weight_kl']=sum(k[1:]);r['kl_reaudit']='pass'
results['stage_KL_audits']=sum(r.get('kl_reaudit')=='pass' for r in stages)
# Stage checkpoints provide an upper bound on time-to-sufficiency in steps/work, not exact first crossing.
for arm in arms:
 ar=[]
 for b in sorted(groups):
  seq=sorted([r for r in stages if int(r['block'])==b and r['arm']==arm],key=lambda r:int(r['step']));first=next((r for r in seq if r['status']=='completed_feasible'),None)
  if first:ar.append((int(first['step']),float(first['total_work'])))
 results.setdefault('first_observed_sufficient_stage',{})[arm]={'n':len(ar),'mean_step':float(np.mean([x[0] for x in ar])) if ar else None,'mean_work':float(np.mean([x[1] for x in ar])) if ar else None}
for name,rs in [('t3_sequential_interaction.csv',rows),('t3_sequential_stage_kl.csv',stages)]:
 with (R/name).open('w',newline='') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
(R/'t3_sequential_reanalysis.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))

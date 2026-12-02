from pathlib import Path
import csv,json,math,hashlib,shutil,sys
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest,spearmanr
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent; O=Path(sys.argv[1]).resolve()
O.mkdir(parents=True,exist_ok=False)
(O/'tests').mkdir();(O/'statistical_results').mkdir();(O/'figures').mkdir()

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tab(cols,rows):return '| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows)
def out_csv(path,rows):
 if not rows:return
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
manifest=json.loads((R/'t1_independent_manifest.json').read_text());assert sha(R/'t1_independent_manifest.json')==(R/'t1_independent_freeze.sha256').read_text().split()[0];assert sha(R/'t1_followup_analysis_plan.md')==(R/'t1_followup_analysis_plan.sha256').read_text().split()[0]
source_manifest=json.loads((R/'source_manifest.json').read_text());bad=[]
for path,h in source_manifest.items():
 b=(R/'code'/path).read_bytes();actual=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
 if actual!=h:bad.append(path)
assert not bad,bad
# Audit common x samples across levels, regenerated with original deterministic generator.
sys.path[:0]=[str(R/'experiments/representational_complexity')];import preflight
from generators.controlled import make
from types import SimpleNamespace
import torch
torch.set_num_threads(1)
pair_rows=[];sets=[]
for b in range(1,11):
 rr=[r for r in manifest if r['block']==b];data=[make(SimpleNamespace(**r['config']))[0] for r in rr]
 common=all(torch.equal(data[0][s][0],d[s][0]) for d in data[1:] for s in range(3));assert common
 # Exact equality across levels is intended; within each split, no duplicated x between train/validation/eval.
 splits=[set(x[0][:,0].tolist()) for x in data[0][:3]];disjoint=all(not splits[i]&splits[j] for i,j in [(0,1),(0,2),(1,2)]);assert disjoint
 assert all(not (p & q) for old in sets for p in old for q in splits);sets.append(splits)
 pair_rows.append(dict(block=b,paired_inputs=common,train_validation_evaluation_disjoint=disjoint,data_seed=rr[0]['config']['data_seed'],eval_seed=rr[0]['config']['eval_seed'],model_seed=rr[0]['config']['seed']))
out_csv(O/'tests/t1_pairing_audit.csv',pair_rows)
rows=[]
for row in csv.DictReader(open(R/'t1_independent_audit.csv')):
 if row['audit']!='pass':continue
 s=json.loads((R/'t1_runs'/row['id']/'summary.json').read_text());f=s['final'];p=s['population'];row.update(expected_widths=json.dumps(f['expected_widths']),physical_connections=f['physical_connections'],expected_connections=f['expected_connections'],physical_parameter_count=f['parameter_count'],work=f['work'],proposal_work=f['proposal_work'],total_work=f['work']+f['proposal_work'],population_mc_se=p['conditional_mc_se'],accuracy=p['clean_accuracy'],wall_seconds=s['wall_seconds']);rows.append(row)
out_csv(O/'statistical_results/t1_independent_detailed.csv',rows)
by=defaultdict(dict)
for r in rows:by[int(r['block'])][int(r['m'])]=r
blocks=[]
for b in range(1,11):
 d=by[b];complete=all(m in d for m in (1,2,4))
 if complete:
  j=[float(d[m]['joint_kl']) for m in (1,2,4)];feasible=all(d[m]['status']=='completed_feasible' for m in (1,2,4));order=j[0]<j[1]<j[2];blocks.append(dict(block=b,prospective=b>1,all_feasible=feasible,strictly_increasing=order,composite_success=feasible and order,kl_m1=j[0],kl_m2=j[1],kl_m4=j[2],delta_21=j[1]-j[0],delta_42=j[2]-j[1],spearman=float(spearmanr([1,2,4],j).statistic)))
out_csv(O/'statistical_results/t1_paired_blocks.csv',blocks)
pros=[b for b in blocks if b['prospective']];summary=dict(verified_runs=len(rows),completed_blocks=len(blocks),prospective_completed=len(pros),prospective_assigned=9,prospective_composite_success=sum(b['composite_success'] for b in pros),all_composite_success=sum(b['composite_success'] for b in blocks),risk_checks=sum(int(r['risk_checks']) for r in rows),risk_violations=sum(int(r['risk_violations']) for r in rows),levels=[])
for m in (1,2,4):
 a=[r for r in rows if int(r['m'])==m];p=[r for r in a if r['status']=='completed_feasible'];summary['levels'].append(dict(m=m,n=len(a),feasible=len(p),mean_joint_kl=float(np.mean([float(r['joint_kl']) for r in a])) if a else None,mean_feasible_joint_kl=float(np.mean([float(r['joint_kl']) for r in p])) if p else None,mean_nll=float(np.mean([float(r['nll']) for r in a])) if a else None))
if len(pros)==9:
 bt=binomtest(summary['prospective_composite_success'],9,p=.5,alternative='greater');ci=binomtest(summary['prospective_composite_success'],9).proportion_ci();summary['primary_directional_p']=bt.pvalue;summary['composite_success_exact_ci95']=[ci.low,ci.high]
 rng=np.random.default_rng(20261201);contrast=[]
 for k in ('delta_21','delta_42'):
  for group,bs in [('all',pros),('feasible_only',[b for b in pros if b['all_feasible']])]:
   if not bs:continue
   x=np.array([b[k] for b in bs]);nz=x[x!=0];pv=binomtest(int((nz>0).sum()),len(nz),p=.5,alternative='greater').pvalue if len(nz) else 1.;ci=np.quantile(rng.choice(x,(10000,len(x)),replace=True).mean(axis=1),[.025,.975]);contrast.append(dict(contrast=k,group=group,n=len(x),mean=float(x.mean()),median=float(np.median(x)),ci95=ci.tolist(),p=pv))
 for group in ('all','feasible_only'):
  pp=sorted([x for x in contrast if x['group']==group],key=lambda x:x['p']);mx=0
  for i,p in enumerate(pp):mx=max(mx,min(1,p['p']*(len(pp)-i)));p['holm_p']=mx
 summary['contrasts']=contrast
(O/'statistical_results/t1_followup_summary.json').write_text(json.dumps(summary,indent=2))

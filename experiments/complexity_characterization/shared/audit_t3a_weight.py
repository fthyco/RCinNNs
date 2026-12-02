import csv,json,hashlib,math,sys,copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
R=Path(__file__).resolve().parent
sys.path[:0]=[str(R/'experiments/representational_complexity'),str(R/'experiments/priority_investigations'),str(R/'experiments/priority_investigations/round6')]
import corrective as c,quality as q,quality_weight_control as w
from reference_solver import load_model
import torch
torch.set_num_threads(1);c.c.o.install('fused');c.c.RefModel.formulation='latent'
primary={r['id']:r for r in csv.DictReader((R/'t23_audit.csv').open()) if r['group']=='T3A' and r['audit']=='pass'}
rows=[]
for r in json.loads((R/'t3a_weight_manifest.json').read_text()):
 d=R/'t23_runs'/r['id'];p=d/'checkpoint.pt';s=d/'summary.json'
 if not s.exists():continue
 ref_id=r['id'].replace('redundant_boundary_weighted','redundant');row=dict(id=r['id'],block=r['block'],m=r['m'],arm=r['arm'],reference_id=ref_id)
 try:
  v=json.loads(s.read_text());a=SimpleNamespace(**v['config']);row['status']=v['status']
  for k,val in r['config'].items():assert getattr(a,k)==val,(k,getattr(a,k),val)
  data,prob,clean,rho,meta=w.weighted_make(a);ref=copy.copy(a);ref.quality='redundant';refdata,*_=q.quality_make(ref)
  tr,va,te,hs=data;rt,rv,re,rhs=refdata
  assert torch.equal(torch.unique(tr[0],dim=0),torch.unique(rt[0],dim=0)) and len(tr[0])==len(rt[0])==2048
  assert torch.equal(torch.bincount(tr[1].long(),minlength=2),torch.bincount(rt[1].long(),minlength=2))
  assert hs['validation_sha256']==rhs['validation_sha256'] and hs['evaluation_sha256']==rhs['evaluation_sha256']
  assert hs['train_sha256']!=rhs['train_sha256'];assert meta['reference_train_sha256']==rhs['train_sha256']
  ck=torch.load(p,weights_only=False);assert ck['step']==8000 and ck['config']==v['config'] and ck['base']==c.BASE and ck['hashes']==hs
  m=load_model(ck,a);k=[float(z.detach()) for z in m.costs()];risk=m.risk();assert math.isclose(sum(k),sum(v['final']['kl']),rel_tol=1e-7,abs_tol=1e-7);assert risk<=.01+1e-12
  ins=json.loads((d/'instrumentation.json').read_text());assert ins[-1]['step']==8000
  uq,ct=torch.unique(tr[0],dim=0,return_counts=True);ct=ct.double();ess=float(ct.sum().square()/ct.square().sum())
  row.update(audit='pass',joint_kl=sum(k),structural_kl=k[0],weight_kl=sum(k[1:]),nll=v['population']['conditional_nll'],marginal_nll=v['population']['marginal_nll'],train_nll=v['train_independent']['conditional_nll'],validation_nll=v['final']['validation']['conditional_nll'],clean_accuracy=v['population']['clean_accuracy'],unique=len(uq),multiplicity_ess=ess,mean_boundary_distance=meta['mean_boundary_distance'],effective_scale=ins[-1]['effective_scale'],mean_logged_effective_scale=sum(z['effective_scale'] for z in ins)/len(ins),physical_connections=v['final']['physical_connections'],expected_connections=v['final']['expected_connections'],work=v['final']['work']+v['final']['proposal_work'],risk=risk,risk_checks=v['risk_checks'],risk_violations=v['risk_violations'],wall_seconds=v['wall_seconds'],checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),support_sha256=meta['support_sha256'],**hs)
  if ref_id in primary:
   old=primary[ref_id];assert old['train_sha256']==rhs['train_sha256'] and old['validation_sha256']==hs['validation_sha256'] and old['evaluation_sha256']==hs['evaluation_sha256'];row['pair_audit']='pass'
   for z in ['joint_kl','nll','marginal_nll','multiplicity_ess','mean_boundary_distance','effective_scale','physical_connections','work']:row['delta_'+z]=row[z]-float(old[z])
 except Exception as e:row.update(audit='fail',error=repr(e))
 rows.append(row)
if rows:
 with (R/'t3a_weight_audit.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));writer.writeheader();writer.writerows(rows)
valid=[r for r in rows if r['audit']=='pass'];pairs=[r for r in valid if r.get('pair_audit')=='pass'];rng=np.random.default_rng(4221);out=[]
for m in (1,2):
 rr=[r for r in pairs if r['m']==m]
 if not rr:continue
 for metric in ['joint_kl','nll','marginal_nll','multiplicity_ess','mean_boundary_distance','effective_scale','physical_connections','work']:
  a=np.array([r['delta_'+metric] for r in rr]);b=a[rng.integers(0,len(a),size=(10000,len(a)))].mean(axis=1);out.append(dict(m=m,metric=metric,n=len(a),mean=float(a.mean()),ci95_low=float(np.quantile(b,.025)),ci95_high=float(np.quantile(b,.975))))
info=dict(n_audited=len(valid),n_paired=len(pairs),n_audit_failed=len(rows)-len(valid),complete=len(pairs)==20,feasible=sum(r['status']=='completed_feasible' for r in valid),risk_checks=sum(r['risk_checks'] for r in valid),risk_violations=sum(r['risk_violations'] for r in valid),effects=out,interpretation='Exploratory paired weighting-only intervention at fixed 128-point support, not causal decomposition of the hard support interventions or control of adaptive likelihood multiplier.')
(R/'t3a_weight_summary.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info,indent=2))

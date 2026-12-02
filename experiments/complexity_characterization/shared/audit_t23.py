import sys,json,csv,math,hashlib
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
R=Path(__file__).resolve().parent
sys.path[:0]=[str(R/'experiments/representational_complexity'),str(R/'experiments/priority_investigations'),str(R/'experiments/priority_investigations/round6')]
import corrective as c,t123_extended as ext,quality
from reference_solver import load_model
import torch
torch.set_num_threads(1);c.c.o.install('fused');c.c.RefModel.formulation='latent'
rows=[]
for r in json.loads((R/'t23_manifest.json').read_text()):
 d=R/'t23_runs'/r['id'];p=d/'checkpoint.pt';s=d/'summary.json'
 if not s.exists():continue
 a=SimpleNamespace(**json.loads(s.read_text())['config']);v=json.loads(s.read_text());row=dict(id=r['id'],block=r['block'],m=r['m'],group=r['group'],arm=r['arm'],status=v['status'])
 try:
  for k,val in r['config'].items():
   if k=='epsilon' and getattr(a,'policy',None) in ('oracle','estimated'):continue
   assert getattr(a,k)==val,(k,getattr(a,k),val)
  data,prob,clean,rho,meta=quality.quality_make(a) if r['group']=='T3A' else ext.data(a)
  ck=torch.load(p,weights_only=False);assert ck['step']==8000 and ck['config']==v['config'] and ck['base']==c.BASE and ck['hashes']==data[3]
  m=load_model(ck,a);k=[float(z.detach()) for z in m.costs()];risk=m.risk();assert math.isclose(sum(k),sum(v['final']['kl']),rel_tol=1e-7,abs_tol=1e-7);assert risk<=.01+1e-12
  tr,va,te,hs=data; x=tr[0][:,0]; uniq,counts=torch.unique(tr[0],dim=0,return_counts=True); counts=counts.double(); occ=int(torch.unique((x*64).long().clamp(0,63)).numel()); ess=float(counts.sum().square()/counts.square().sum()); ins=json.loads((d/'instrumentation.json').read_text());assert ins[-1]['step']==8000
  row.update(audit='pass',joint_kl=sum(k),structural_kl=k[0],weight_kl=sum(k[1:]),risk=risk,risk_checks=v['risk_checks'],risk_violations=v['risk_violations'],nll=v['population']['conditional_nll'],marginal_nll=v['population']['marginal_nll'],entropy=v['population']['entropy_floor'],excess=v['population']['conditional_excess'],clean_accuracy=v['population']['clean_accuracy'],train_nll=v['train_independent']['conditional_nll'],validation_nll=v['final']['validation']['conditional_nll'],epsilon=a.epsilon,physical_connections=v['final']['physical_connections'],expected_connections=v['final']['expected_connections'],widths=str(m.widths),work=v['final']['work']+v['final']['proposal_work'],wall_seconds=v['wall_seconds'],unique=len(uniq),multiplicity_ess=ess,occupied_bins_64=occ,mean_boundary_distance=float(torch.minimum(torch.remainder(2*a.m*x,1),1-torch.remainder(2*a.m*x,1)).mean()/(2*a.m)),effective_scale=ins[-1]['effective_scale'],mean_logged_effective_scale=sum(z['effective_scale'] for z in ins)/len(ins),checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),train_sha256=hs['train_sha256'],validation_sha256=hs['validation_sha256'],evaluation_sha256=hs['evaluation_sha256'])
  if r['group']=='T2A':
   frac={'homogeneous':1.,'heterogeneous':.5,'localized':.25,'boundary':.5,'away':.5}[a.profile]; rr=ext.rate_for_entropy(a.entropy_target/frac); xx=va[0][:,0]; ff=torch.remainder(2*a.m*xx,1); u=2*torch.minimum(ff,1-ff); mask={'homogeneous':torch.ones(len(xx),dtype=torch.bool),'heterogeneous':xx<.5,'localized':xx<.25,'boundary':u<.5,'away':u>=.5}[a.profile]; hv=float(mask.double().mean())*ext.H(rr)
   assert abs(v['data']['theoretical_entropy']-.15)<1e-9
   row.update(theoretical_entropy=v['data']['theoretical_entropy'],validation_entropy=hv,validation_excess=row['validation_nll']-hv,entropy_mismatch=row['entropy']-.15,flip_rate=rr)
  if r['group']=='T2C':
   h,info=ext.estimate_entropy(tr);row.update(true_flip=.1,estimated_flip=info['estimated_flip'],estimated_entropy=h,true_entropy=ext.H(.1),estimation_error=info['estimated_flip']-.1)
   if a.policy=='estimated':assert abs(a.epsilon-(h+.15))<1e-12
 except Exception as e:row.update(audit='fail',error=repr(e))
 rows.append(row)
if rows:
 with (R/'t23_audit.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
print('audit',len(rows),'passed',sum(r.get('audit')=='pass' for r in rows));print([(r['id'],r.get('audit'),r.get('nll'),r.get('error')) for r in rows])

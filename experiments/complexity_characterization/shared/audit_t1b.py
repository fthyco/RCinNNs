import json,math,hashlib,csv,sys
from pathlib import Path
from types import SimpleNamespace
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'experiments/representational_complexity'),str(R/'experiments/priority_investigations')]
import corrective as c
import teacher2d
from reference_solver import load_model
import torch
torch.set_num_threads(1);c.c.o.install('fused');c.c.RefModel.formulation='latent'
rows=[]
for r in json.loads((R/'t1b_manifest.json').read_text()):
 d=R/'t1b_runs'/r['id'];p=d/'checkpoint.pt';s=d/'summary.json'
 if not s.exists():continue
 result=json.loads(s.read_text());f=result['final'];pop=result['population'];row=dict(id=r['id'],block=r['block'],m=r['m'],status=result['status'],nll=pop['conditional_nll'],marginal_nll=pop['marginal_nll'],train_nll=result['train_independent']['conditional_nll'],risk_checks=result['risk_checks'],risk_violations=result['risk_violations'],expected_widths=str(f['expected_widths']),physical_connections=f['physical_connections'],expected_connections=f['expected_connections'],parameter_count=f['parameter_count'],work=f['work'],proposal_work=f['proposal_work'],total_work=f['work']+f['proposal_work'],wall_seconds=result['wall_seconds'],accuracy=pop['clean_accuracy'],population_mc_se=pop['conditional_mc_se'])
 try:
  a=SimpleNamespace(**result['config']);ck=torch.load(p,weights_only=False);assert ck['step']==8000 and ck['config']==r['config'];assert ck['base']==c.BASE;assert ck['hashes']==teacher2d.make(a)[0][3];m=load_model(ck,a);k=[float(z.detach()) for z in m.costs()];risk=m.risk();assert math.isclose(sum(k),sum(f['kl']),rel_tol=1e-7,abs_tol=1e-7);assert risk<=.01+1e-12;row.update(audit='pass',joint_kl=sum(k),structural_kl=k[0],weight_kl=sum(k[1:]),risk=risk,widths=str(m.widths),checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
 except Exception as e:row.update(audit='fail',error=repr(e))
 rows.append(row)
if rows:
 with (R/'t1b_audit.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
print('audited',len(rows),'pass',sum(r['audit']=='pass' for r in rows))

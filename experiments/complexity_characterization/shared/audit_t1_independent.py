import json,math,hashlib,csv,sys
from pathlib import Path
from types import SimpleNamespace
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'experiments/representational_complexity'),str(R/'experiments/priority_investigations')]
import corrective as c
from reference_solver import load_model
import torch
torch.set_num_threads(1);c.c.o.install('fused');c.c.RefModel.formulation='latent'
rows=[]
for r in json.loads((R/'t1_independent_manifest.json').read_text()):
 d=R/'t1_runs'/r['id'];p=d/'checkpoint.pt';s=d/'summary.json'
 if not s.exists():continue
 result=json.loads(s.read_text());row=dict(id=r['id'],block=r['block'],m=r['m'],status=result['status'],nll=result['population']['conditional_nll'],marginal_nll=result['population']['marginal_nll'],train_nll=result['train_independent']['conditional_nll'],risk_checks=result['risk_checks'],risk_violations=result['risk_violations'])
 try:
  a=SimpleNamespace(**result['config']);ck=torch.load(p,weights_only=False);assert ck['step']==8000 and ck['config']==r['config'];assert ck['hashes']==c.make(a)[0][3];m=load_model(ck,a);k=[float(z.detach()) for z in m.costs()];risk=m.risk();assert math.isclose(sum(k),sum(result['final']['kl']),rel_tol=1e-7,abs_tol=1e-7);assert risk<=.01+1e-12;row.update(audit='pass',joint_kl=sum(k),structural_kl=k[0],weight_kl=sum(k[1:]),risk=risk,widths=str(m.widths),checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
 except Exception as e:row.update(audit='fail',error=repr(e))
 rows.append(row)
if rows:
 with (R/'t1_independent_audit.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
print(rows)

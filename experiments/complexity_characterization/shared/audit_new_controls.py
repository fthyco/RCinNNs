import json,math,hashlib,csv,copy,sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'experiments'/'representational_complexity'),str(ROOT/'experiments'/'priority_investigations'),str(ROOT/'experiments'/'priority_investigations'/'round6')]
import corrective as c
from reference_solver import load_model
from coordinate_identity import Model
from diva.model import normal_kl
from diva.multilayer import FLOOR
import torch
from torch.nn import functional as F
torch.set_num_threads(1);c.c.o.install('fused');c.c.RefModel.formulation='latent'
rows=[]
for r in json.loads((ROOT/'targeted_controls_manifest.json').read_text()):
 d=ROOT/'new_runs'/r['id'];old=ROOT/'runs'/r['archived_reference']
 if not (d/'sequential_summary.json').exists():continue
 a=SimpleNamespace(**json.loads((d/'config.json').read_text()));seq=json.loads((d/'sequential_summary.json').read_text())
 for st in seq['stages']:
  t=st['step'];p=d/f'stage_{t}_checkpoint.pt';b=copy.copy(a);b.n=st['N'];oldst=json.loads((old/f'stage_{t}.json').read_text());row=dict(id=r['id'],step=t,block=r['block'],arm=r['arm'])
  try:
   h=c.make(b)[0][3];ck=torch.load(p,weights_only=False);assert h==st['hashes']==oldst['hashes']==ck.get('stage_hashes',ck['hashes'])
   if r['arm']=='fixed_restart':
    m=Model(a.seed,int(a.initial),96);m.load_state_dict(ck['model']);v=float(sum(normal_kl(mu,F.softplus(rho)+FLOOR).sum() for mu,rho in zip(m.mu,m.rho)).detach());assert math.isclose(v,st['parameter_kl'],rel_tol=1e-7,abs_tol=1e-7);row.update(parameter_kl=v)
   else:
    m=load_model(ck,SimpleNamespace(**ck['config']));k=[float(x.detach()) for x in m.costs()];risk=m.risk();assert math.isclose(sum(k),st['joint_kl'],rel_tol=1e-7,abs_tol=1e-7);assert risk<=.01+1e-12 and math.isclose(risk,st['risk'],rel_tol=1e-7,abs_tol=1e-7);row.update(structural_kl=k[0],weight_kl=sum(k[1:]),joint_kl=sum(k),risk=risk)
   row.update(status='pass',checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
  except Exception as e:row.update(status='fail',error=repr(e))
  rows.append(row)
fields=list(dict.fromkeys(k for r in rows for k in r));out=ROOT/'new_checkpoint_audit.csv'
with out.open('w',newline='') as f:w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
print('new checkpoint audits:',sum(r['status']=='pass' for r in rows),'/',len(rows));print([r for r in rows if r['status']=='fail'])

import sys,json,csv,math,hashlib
from pathlib import Path
from types import SimpleNamespace
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'experiments/representational_complexity')]
import corrective as c,t123_extended as ext
from coordinate_identity import Model
from diva.model import normal_kl
from diva.multilayer import FLOOR
import torch
from torch.nn import functional as F
torch.set_num_threads(1);c.c.o.install('fused')
rows=[]
for r in json.loads((R/'t2_fixed_manifest.json').read_text()):
 d=R/'t23_runs'/r['id'];p=d/'checkpoint.pt';s=d/'summary.json'
 if not s.exists():continue
 row=dict(id=r['id'],block=r['block'],m=r['m'],arm=r['arm'],group='T2D');v=json.loads(s.read_text());a=SimpleNamespace(**json.loads((d/'config.json').read_text()))
 try:
  assert all(getattr(a,k)==val for k,val in r['config'].items() if k!='epsilon');assert v['steps']==8000 and tuple(v['widths'])==(16,16,16);data,prob,clean,rho,meta=ext.data(a);ck=torch.load(p,weights_only=False);assert ck['hashes']==data[3];paired=R/'t23_runs'/r['paired_id'];pc=torch.load(paired/'checkpoint.pt',weights_only=False);assert pc['hashes']==ck['hashes'];m=Model(a.seed,16,96);m.load_state_dict(ck['model']);kl=float(sum(normal_kl(x,F.softplus(y)+FLOOR).sum() for x,y in zip(m.mu,m.rho)).detach());assert math.isclose(kl,v['parameter_kl'],rel_tol=1e-8);assert abs(meta['theoretical_entropy']-.15)<1e-9
  row.update(audit='pass',status=v['status'],parameter_kl=kl,nll=v['population']['conditional_nll'],marginal_nll=v['population']['marginal_nll'],entropy=v['population']['entropy_floor'],excess=v['population']['conditional_excess'],clean_accuracy=v['population']['clean_accuracy'],train_nll=v['train_independent']['conditional_nll'],validation_nll=v['trace'][-1]['validation']['conditional_nll'],epsilon=a.epsilon,physical_connections=v['physical_connections'],work=v['work'],wall_seconds=v['wall_seconds'],checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
 except Exception as e:row.update(audit='fail',error=repr(e))
 rows.append(row)
if rows:
 with (R/'t2_fixed_audit.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
print(rows)

import hashlib,json,sys,math,csv
from pathlib import Path
R=Path(__file__).resolve().parent
sys.path[:0]=[str(R/'experiments/representational_complexity/references'),str(R/'experiments/representational_complexity')]
import fixed_bayesian as f
from coordinate_identity import Model
from diva.model import normal_kl
from diva.multilayer import FLOOR
from torch.nn import functional as F
import torch
from types import SimpleNamespace
import teacher2d
from generators.controlled import make
torch.set_num_threads(1)
rows=[]
for r in json.loads((R/'t1c_manifest.json').read_text()):
 d=R/'t1c_runs'/r['id'];s=d/'summary.json';p=d/'checkpoint.pt';dd=R/r['paired_dir']/r['paired_id']
 if not s.exists():continue
 z=json.loads(s.read_text());a=SimpleNamespace(**r['config']);q=json.loads((dd/'summary.json').read_text());df=q['final'];ck=torch.load(p,weights_only=False);dc=torch.load(dd/'checkpoint.pt',weights_only=False);cfg=json.loads((d/'config.json').read_text());cfg={k:v for k,v in cfg.items() if k not in ('out','resume','stop_after')};data=(teacher2d.make if r['family']=='teacher' else make)(a)[0];assert cfg==r['config'];assert z['hashes']==ck['hashes']==dc['hashes']==data[3];assert z['steps']==8000 and dc['step']==8000;assert tuple(ck['widths'])==(16,16,16)
 m=Model(a.seed,16,96);m.load_state_dict(ck['model']);kl=float(sum(normal_kl(v,F.softplus(w)+FLOOR).sum() for v,w in zip(m.mu,m.rho)).detach());assert math.isclose(kl,z['parameter_kl'],rel_tol=1e-10);assert z['work']==8000*32*8*560;assert len(z['trace'])==20
 f_ok=max(z['population']['conditional_nll'],z['train_independent']['conditional_nll'])<=a.epsilon;d_ok=max(q['population']['conditional_nll'],q['train_independent']['conditional_nll'])<=a.epsilon;assert f_ok==(z['status']=='completed_feasible');assert d_ok==(q['status']=='completed_feasible')
 rows.append(dict(id=r['id'],paired_id=r['paired_id'],family=r['family'],block=r['block'],m=r['m'],fixed_parameter_kl=kl,diva_joint_kl=sum(df['kl']),diva_weight_kl=sum(df['kl'][1:]),diva_structural_kl=df['kl'][0],fixed_nll=z['population']['conditional_nll'],diva_nll=q['population']['conditional_nll'],fixed_marginal_nll=z['population']['marginal_nll'],diva_marginal_nll=q['population']['marginal_nll'],fixed_train_nll=z['train_independent']['conditional_nll'],diva_train_nll=q['train_independent']['conditional_nll'],fixed_feasible=f_ok,diva_feasible=d_ok,fixed_connections=z['physical_connections'],diva_connections=df['physical_connections'],fixed_work=z['work'],diva_work=df['work']+df['proposal_work'],fixed_wall_seconds=z['wall_seconds'],diva_wall_seconds=q['wall_seconds'],fixed_accuracy=z['population']['clean_accuracy'],diva_accuracy=q['population']['clean_accuracy'],audit='pass',checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
if rows:
 with (R/'t1c_audit.csv').open('w',newline='') as h:
  w=csv.DictWriter(h,rows[0].keys());w.writeheader();w.writerows(rows)
print('audited',len(rows))

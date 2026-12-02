import json,sys,argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from t23_campaign import run
from resume_t23 import resume
R=Path(__file__).resolve().parent
rows=[]
for r in json.loads((R/'t23_manifest.json').read_text()):
 if r['group']=='T3A' and r['arm']=='redundant':
  c=dict(r['config'],quality='redundant_boundary_weighted');rows.append(dict(r,id=r['id'].replace('redundant','redundant_boundary_weighted'),group='T3A_WEIGHT',arm='redundant_boundary_weighted',script='experiments/priority_investigations/round6/quality_weight_control.py',config=c))
p=R/'t3a_weight_manifest.json'
if not p.exists():p.write_text(json.dumps(rows,indent=2)+'\n')
assert json.loads(p.read_text())==rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--preflight',action='store_true');a=p.parse_args()
 if a.preflight:
  sys.path.insert(0,str(R/'experiments/priority_investigations/round6'));import quality_weight_control as w
  import torch;torch.set_num_threads(1);w.q.validate_pin();res=[]
  for r in rows:
   x=SimpleNamespace(family='oscillatory',noise=0.,hetero=False,teacher_depth=1,teacher_id=0,**r['config']);d,p,c,rho,m=w.weighted_make(x);res.append(dict(id=r['id'],hashes=d[3],support_sha256=m['support_sha256'],unique=m['unique_observations'],weighted_distance=m['mean_boundary_distance'],reference_distance=m['reference_mean_boundary_distance']))
  (R/'t3a_weight_preflight.json').write_text(json.dumps(res,indent=2)+'\n');print('same-support controls verified',len(res))
 else:
  with ThreadPoolExecutor(max_workers=a.workers) as ex:list(ex.map(resume,rows))

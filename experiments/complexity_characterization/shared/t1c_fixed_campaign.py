import json, os, sys, subprocess, time, argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
R=Path(__file__).resolve().parent
rows=[]
for fam,manifest,d in [('oscillatory','t1_independent_manifest.json','t1_runs'),('teacher','t1b_manifest.json','t1b_runs')]:
 for r in json.loads((R/manifest).read_text()):
  rows.append(dict(id='F_'+r['id'],family=fam,block=r['block'],m=r['m'],paired_id=r['id'],paired_dir=d,config=dict(r['config'],initial='16'),script='experiments/representational_complexity/references/t1c_fixed.py'))
rows.sort(key=lambda r:(r['block'],r['m'],r['family']))
manifest=R/'t1c_manifest.json'
if not manifest.exists():manifest.write_text(json.dumps(rows,indent=2))
assert json.loads(manifest.read_text())==rows
for d in ('t1c_runs','t1c_logs'): (R/d).mkdir(exist_ok=True)
def run(r):
 d=R/'t1c_runs'/r['id'];log=R/'t1c_logs'/f"{r['id']}.log";j=log.with_suffix('.json')
 if (d/'summary.json').exists():return
 if d.exists():d.rename(d.with_name(d.name+'_interrupted_'+str(time.time_ns())))
 cmd=[sys.executable,str(R/r['script']),'--out',str(d)]
 for k,v in r['config'].items():
  if isinstance(v,bool):
   if v:cmd+=['--'+k.replace('_','-')]
  elif v is not None:cmd+=['--'+k.replace('_','-'),str(v)]
 t=time.monotonic()
 with log.open('w') as f:
  p=subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
 res=dict(id=r['id'],command=cmd,status='completed' if p.returncode==0 and (d/'summary.json').exists() else 'failed',returncode=p.returncode,wall_seconds=time.monotonic()-t)
 j.write_text(json.dumps(res,indent=2));print(res['id'],res['status'],res['wall_seconds'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--blocks',type=int,default=10);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
 with ThreadPoolExecutor(max_workers=a.workers) as ex:list(ex.map(run,[r for r in rows if r['block']<=a.blocks]))

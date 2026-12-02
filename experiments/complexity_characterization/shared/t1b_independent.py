from pathlib import Path
import json,os,sys,subprocess,time,hashlib
from concurrent.futures import ThreadPoolExecutor
R=Path(__file__).resolve().parent
base=json.loads((R/'runs/T1_osc_m1/config.json').read_text());rows=[]
for b in range(1,11):
 for m in (1,2,4):
  c=dict(base,family='teacher',m=m,seed=[42,123,456,789,1000][(b-1)%5],data_seed=600000001+(b-1)*2000000,eval_seed=700000001+(b-1)*2000000);rows.append(dict(id=f'I1B_b{b:02}_m{m}',block=b,m=m,config=c,script='experiments/representational_complexity/teacher2d.py'))
p=R/'t1b_manifest.json'
if not p.exists():p.write_text(json.dumps(rows,indent=2))
assert json.loads(p.read_text())==rows
(R/'t1b_manifest_freeze.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n')
(R/'t1b_runs').mkdir(exist_ok=True);(R/'t1b_logs').mkdir(exist_ok=True)
def run(r):
 d=R/'t1b_runs'/r['id'];lg=R/'t1b_logs'/f"{r['id']}.log";j=lg.with_suffix('.json')
 if j.exists():return
 cmd=[sys.executable,str(R/r['script']),'--out',str(d)]
 for k,v in r['config'].items():
  if isinstance(v,bool):
   if v:cmd+=['--'+k.replace('_','-')]
  elif v is not None:cmd+=['--'+k.replace('_','-'),str(v)]
 t=time.monotonic();result=dict(id=r['id'],command=cmd)
 with lg.open('w') as f:
  try:
   q=subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,timeout=360,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'});result.update(returncode=q.returncode,status='completed' if q.returncode==0 and (d/'summary.json').exists() else 'failed')
  except subprocess.TimeoutExpired:result['status']='timeout'
 result['wall_seconds']=time.monotonic()-t;j.write_text(json.dumps(result,indent=2));print(r['id'],result['status'],result['wall_seconds'],flush=True)
if __name__=='__main__':
 import argparse
 q=argparse.ArgumentParser();q.add_argument('--blocks',type=int,default=10);q.add_argument('--workers',type=int,default=2);a=q.parse_args()
 with ThreadPoolExecutor(max_workers=a.workers) as ex:list(ex.map(run,[r for r in rows if r['block']<=a.blocks]))

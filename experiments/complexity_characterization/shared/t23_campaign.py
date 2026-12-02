import json,sys,os,subprocess,time,argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
R=Path(__file__).resolve().parent
rows=[]
for b in range(1,11):
 common=dict(seed=[42,123,456,789,1000][(b-1)%5],data_seed=800000001+(b-1)*2000000,eval_seed=900000001+(b-1)*2000000,n=2048,steps=8000,mc=256,epsilon=.15,initial='2')
 for m in (1,2):
  for profile in ('homogeneous','heterogeneous','localized','boundary','away'):
   rows.append(dict(id=f'I2_b{b:02}_m{m}_{profile}',block=b,m=m,group='T2A',arm=profile,script='experiments/representational_complexity/t123_extended.py',config=dict(common,m=m,profile=profile,entropy_target=.15,policy='oracle',kappa=.05)))
 for policy in ('raw','oracle','estimated'):
  rows.append(dict(id=f'I2E_b{b:02}_{policy}',block=b,m=1,group='T2C',arm=policy,script='experiments/representational_complexity/t123_extended.py',config=dict(common,m=1,noise=.1,policy=policy,kappa=.15)))
 for m in (1,2):
  for quality in ('representative','redundant','undercovered','informative'):
   rows.append(dict(id=f'I3Q_b{b:02}_m{m}_{quality}',block=b,m=m,group='T3A',arm=quality,script='experiments/priority_investigations/round6/quality.py',config=dict(common,m=m,data_seed=1000000001+(b-1)*2000000,eval_seed=1100000001+(b-1)*2000000,scale=2048,quality=quality)))
p=R/'t23_manifest.json'
if not p.exists():p.write_text(json.dumps(rows,indent=2)+'\n')
assert json.loads(p.read_text())==rows
for d in ('t23_runs','t23_logs'):(R/d).mkdir(exist_ok=True)
def run(r):
 d=R/'t23_runs'/r['id'];lg=R/'t23_logs'/f"{r['id']}.log";j=lg.with_suffix('.json')
 if (d/'summary.json').exists():return
 if d.exists():d.rename(d.with_name(d.name+'_interrupted_'+str(time.time_ns())))
 cmd=[sys.executable,str(R/r['script']),'--out',str(d)]
 for k,v in r['config'].items():cmd+=['--'+k.replace('_','-'),str(v)]
 t=time.monotonic();out=dict(id=r['id'],command=cmd)
 with lg.open('w') as f:
  p=subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
 out.update(returncode=p.returncode,status='completed' if p.returncode==0 and (d/'summary.json').exists() else 'failed',wall_seconds=time.monotonic()-t);j.write_text(json.dumps(out,indent=2));print(r['id'],out['status'],round(out['wall_seconds'],2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--blocks',type=int,default=10);p.add_argument('--workers',type=int,default=4);p.add_argument('--m',type=int,choices=[1,2]);p.add_argument('--groups',nargs='+',default=['T2A','T2C','T3A']);a=p.parse_args()
 selected=[r for r in rows if r['block']<=a.blocks and (a.m is None or r['m']==a.m) and r['group'] in a.groups]
 with ThreadPoolExecutor(max_workers=a.workers) as ex:list(ex.map(run,selected))

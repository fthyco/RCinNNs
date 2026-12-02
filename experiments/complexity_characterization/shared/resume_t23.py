"""Resume interrupted frozen T2A/T2C/T3A runs without modifying Stable.
Use only after the original scheduler has exited. Completed outputs are skipped.
"""
import argparse, json, os, subprocess, sys, time, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from t23_campaign import rows,run
R=Path(__file__).resolve().parent

def resume(r):
 rid=r['id'];d=R/'t23_runs'/rid;logs=R/'t23_logs';log=logs/(rid+'.log');meta=log.with_suffix('.json')
 if (d/'summary.json').exists():return
 if not (d/'checkpoint.pt').exists():return run(r)
 import torch
 ck=torch.load(d/'checkpoint.pt',weights_only=False,map_location='cpu')
 assert ck['base']=='c42ca65d3586e04faf03a45e808c56c40e09fa56' and 0<ck['step']<=r['config']['steps']
 old=R/'interrupted_runs'/(rid+'_'+str(time.time_ns()));old.parent.mkdir(exist_ok=True);d.rename(old)
 for p in (log,meta):
  if p.exists():shutil.copy2(p,old/p.name)
 cmd=[sys.executable,str(R/r['script']),'--out',str(d),'--resume',str(old/'checkpoint.pt')]
 for k,v in r['config'].items():cmd+=['--'+k.replace('_','-'),str(v)]
 t=time.monotonic()
 with log.open('a') as f:
  print(f'\nResuming step {ck["step"]} from {old}',file=f,flush=True)
  p=subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
 result=dict(id=rid,command=cmd,returncode=p.returncode,status='completed' if p.returncode==0 and (d/'summary.json').exists() else 'failed',resumed_from_step=ck['step'],previous_segment=str(old),wall_seconds_this_segment=time.monotonic()-t,previous_segment_wall_seconds='not recovered; do not treat final segment as total wall time')
 meta.write_text(json.dumps(result,indent=2));print(rid,result['status'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--blocks',type=int,default=10);p.add_argument('--workers',type=int,default=4);p.add_argument('--groups',nargs='+',default=['T2A','T2C','T3A']);a=p.parse_args();
 with ThreadPoolExecutor(max_workers=a.workers) as ex:list(ex.map(resume,[r for r in rows if r['block']<=a.blocks and r['group'] in a.groups]))

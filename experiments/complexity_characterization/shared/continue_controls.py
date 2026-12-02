import json,sys,os,subprocess,time,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
R=Path(__file__).resolve().parent
rows=json.loads((R/'targeted_controls_manifest.json').read_text());archive=R/'interrupted_runs';archive.mkdir(exist_ok=True)
def run(r):
 rid=r['id'];d=R/'new_runs'/rid;logs=R/'new_logs';j=logs/f'{rid}.json';oldlog=logs/f'{rid}.log';
 if j.exists():return
 prev=archive/rid
 if d.exists():
  assert not prev.exists();d.rename(prev);shutil.copy2(oldlog,archive/f'{rid}.log')
 if r['arm']=='fixed_restart':
  ck=sorted(prev.glob('stage_*_checkpoint.pt'))[-1];script='fixed_sequential_resume.py'
 else:
  ck=prev/'checkpoint.pt';script='sequential_resume_v1.py'
 cmd=[sys.executable,str(R/'experiments/priority_investigations/round6'/script),'--out',str(d),'--resume',str(ck)]
 for k,v in r['config'].items():cmd+=['--'+k.replace('_','-'),str(v)]
 start=time.monotonic();result=dict(id=rid,command=cmd,resumed=True,interrupted_checkpoint=str(ck),wall_time_scope='continuation only; interrupted attempt wall time unavailable')
 with oldlog.open('w') as f:
  q=subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'});result.update(returncode=q.returncode,status='completed' if q.returncode==0 and (d/'sequential_summary.json').exists() else 'failed')
 result['wall_seconds']=time.monotonic()-start;j.write_text(json.dumps(result,indent=2));print(rid,result['status'],result['wall_seconds'],flush=True)
if __name__=='__main__':
 with ThreadPoolExecutor(max_workers=4) as p:list(p.map(run,[r for r in rows if r['block'] in (3,4)]))

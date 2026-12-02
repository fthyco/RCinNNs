import json, sys, os, subprocess, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
rows=json.loads((ROOT/'confirm_t3_manifest.json').read_text());new=[]
for r in rows:
 if r['arm'] not in ('retain','fixed_warm'):continue
 a='optimizer_reset' if r['arm']=='retain' else 'fixed_restart'
 cfg=dict(r['config']);cfg['sequential_arm' if a=='optimizer_reset' else 'baseline_arm']='optimizer_reset' if a=='optimizer_reset' else 'restart'
 new.append(dict(id=f"N3_b{r['block']:02d}_{a}",block=r['block'],arm=a,script=r['script'],config=cfg,archived_reference=r['id']))
manifest=ROOT/'targeted_controls_manifest.json'
if not manifest.exists():manifest.write_text(json.dumps(new,indent=2))
assert json.loads(manifest.read_text())==new

def run(r):
 dst=ROOT/'new_runs'/r['id'];log=ROOT/'new_logs'/f"{r['id']}.log";js=log.with_suffix('.json')
 if js.exists():return json.loads(js.read_text())
 cmd=[sys.executable,str(ROOT/r['script']),'--out',str(dst)]
 for k,v in r['config'].items():cmd.extend(['--'+k.replace('_','-'),str(v)])
 t=time.monotonic();result={'id':r['id'],'command':cmd}
 with log.open('w') as f:
  try:
   p=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=180,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'});result.update(returncode=p.returncode,status='completed' if p.returncode==0 else 'failed')
  except subprocess.TimeoutExpired:result.update(status='timeout')
 result['wall_seconds']=time.monotonic()-t;js.write_text(json.dumps(result,indent=2));print(result['id'],result['status'],result['wall_seconds'],flush=True);return result
if __name__=='__main__':
 (ROOT/'new_runs').mkdir(exist_ok=True);(ROOT/'new_logs').mkdir(exist_ok=True)
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--blocks',type=int,default=10);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
 with ThreadPoolExecutor(max_workers=a.workers) as pool:list(pool.map(run,[r for r in new if r['block']<=a.blocks]))

import json,sys,os,subprocess,time,argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
R=Path(__file__).resolve().parent
rows=[dict(id=f'S3_b{r["block"]:02}_structure_reset',block=r['block'],m=r['config']['m'],group='T3B',arm='structure_reset',script='experiments/priority_investigations/round6/sequential_structure_audited.py',config=dict(r['config'],sequential_arm='structure_reset'),paired_id=r['id']) for r in json.loads((R/'confirm_t3_manifest.json').read_text()) if r['arm']=='retain']
p=R/'t3_reset_manifest.json'
if not p.exists():p.write_text(json.dumps(rows,indent=2)+'\n')
assert json.loads(p.read_text())==rows
for d in ('t23_runs','t23_logs'):(R/d).mkdir(exist_ok=True)
from t23_campaign import run
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--blocks',type=int,default=10);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
 with ThreadPoolExecutor(max_workers=a.workers) as ex:list(ex.map(run,[r for r in rows if r['block']<=a.blocks]))

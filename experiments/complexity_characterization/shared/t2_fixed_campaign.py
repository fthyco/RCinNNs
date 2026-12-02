import json,argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from t23_campaign import rows as primary,run
R=Path(__file__).resolve().parent
rows=[dict(r,id='F_'+r['id'],group='T2D',script='experiments/representational_complexity/references/t2_fixed.py',config=dict(r['config'],initial='16'),paired_id=r['id']) for r in primary if r['group']=='T2A']
p=R/'t2_fixed_manifest.json'
if not p.exists():p.write_text(json.dumps(rows,indent=2)+'\n')
assert json.loads(p.read_text())==rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--blocks',type=int,default=10);p.add_argument('--workers',type=int,default=4);p.add_argument('--m',type=int,choices=[1,2]);a=p.parse_args()
 with ThreadPoolExecutor(max_workers=a.workers) as ex:list(ex.map(run,[r for r in rows if r['block']<=a.blocks and (a.m is None or r['m']==a.m)]))

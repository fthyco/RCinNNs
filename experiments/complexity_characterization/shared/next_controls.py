from targeted_controls import ROOT,new,run
from concurrent.futures import ThreadPoolExecutor
import argparse
p=argparse.ArgumentParser();p.add_argument('--first',type=int,required=True);p.add_argument('--last',type=int,required=True);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
with ThreadPoolExecutor(max_workers=a.workers) as pool:list(pool.map(run,[r for r in new if a.first<=r['block']<=a.last]))

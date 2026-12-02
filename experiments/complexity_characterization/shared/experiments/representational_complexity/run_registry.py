"""Execute registered configurations without overwriting or silently dropping failures."""
import argparse, concurrent.futures as cf, hashlib, json, os, subprocess, sys
from pathlib import Path
from configs.registry import conditions
ROOT=Path(__file__).resolve().parent

def one(row,root):
    cfg=row['config'];key=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:16];out=root/key
    if (out/'summary.json').exists():return dict(id=key,status='already_completed',aliases=row['aliases'])
    if out.exists():return dict(id=key,status='existing_incomplete',aliases=row['aliases'])
    if row['status']=='blocked':
        out.mkdir();(out/'status.json').write_text(json.dumps(dict(status='blocked',config=cfg,aliases=row['aliases'])));return dict(id=key,status='blocked',aliases=row['aliases'])
    cmd=[sys.executable,str(ROOT/'corrective.py'),'--out',str(out)]
    for k,v in cfg.items():
        if v is None or v is False:continue
        cmd.append('--'+k.replace('_','-'))
        if v is not True:cmd.append(str(v))
    with (root/(key+'.log')).open('x') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
    path=out/'summary.json';status=json.loads(path.read_text())['status'] if path.exists() else (json.loads((out/'status.json').read_text())['status'] if (out/'status.json').exists() else 'implementation_failure')
    return dict(id=key,status=status,exit_code=r.returncode,aliases=row['aliases'],config=cfg)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=2);p.add_argument('--family',choices=['all','T1','T2','T3','T4','T5'],default='all');p.add_argument('--limit',type=int);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);rows=[r for r in conditions() if a.family=='all' or any(x.startswith(a.family) for x in r['aliases'])]
    if a.limit is not None:rows=rows[:a.limit]
    if not 1<=a.workers<=max(1,min(os.cpu_count() or 1,4)):p.error('worker cap 4; check memory separately')
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for f in cf.as_completed([pool.submit(one,row,a.out) for row in rows]):
            rec=f.result();print(json.dumps(rec),flush=True)
            with (a.out/'ledger.jsonl').open('a') as log:log.write(json.dumps(rec)+'\n')
if __name__=='__main__':main()

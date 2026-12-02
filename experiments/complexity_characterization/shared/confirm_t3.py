"""Prospective, limited T3 replication; development results excluded.
One independent data seed per block, five blocks m1 and five m2.
All conditions use 8,000 updates and fixed likelihood scale 2048.
"""
import json,hashlib,os,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SEQ='experiments/priority_investigations/round6/sequential_t123.py'
BAY='experiments/priority_investigations/round6/fixed_sequential_confirm.py'
ARM={'retain':(SEQ,{'sequential_arm':'retain'}),'restart':(SEQ,{'sequential_arm':'restart'}),'frozen':(SEQ,{'sequential_arm':'frozen_structure'}),'fixed_warm':(BAY,{'baseline_arm':'retain'})}

def build():
    rows=[]
    for block in range(10):
        m=1+block%2; seed=[42,123,456,789,1000][block//2];ds=200000001+2000000*block;ev=300000001+2000000*block
        for arm,(script,flags) in ARM.items():
            cfg=dict(data_seed=ds,seed=seed,eval_seed=ev,mc=256,steps=8000,epsilon=.15,initial='2',n=8192,m=m,scale=2048,**flags)
            if arm=='fixed_warm':cfg['initial']='8' if m==1 else '16'
            rows.append(dict(id=f'C3_b{block+1:02d}_{arm}',block=block+1,arm=arm,script=script,config=cfg))
    return rows

def run(row):
    dst=ROOT/'runs'/row['id'];log=ROOT/'logs'/f"{row['id']}.log";js=log.with_suffix('.json')
    if js.exists():raise FileExistsError(f'No selective retry: {js}')
    cmd=[sys.executable,str(ROOT/row['script']),'--out',str(dst)]
    for k,v in row['config'].items():cmd.extend(['--'+k.replace('_','-'),str(v)])
    start=time.time();out={'id':row['id'],'command':cmd,'started':start}
    with log.open('w') as f:
        try:
            p=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=300,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'});out.update(returncode=p.returncode,execution_status='completed' if p.returncode==0 else 'failed')
        except subprocess.TimeoutExpired:out.update(execution_status='timeout')
    out['wall_seconds']=time.time()-start;js.write_text(json.dumps(out,indent=2));print(row['id'],out['execution_status'],round(out['wall_seconds'],2),flush=True)

if __name__=='__main__':
    path=ROOT/'confirm_t3_manifest.json'
    if '--freeze' in sys.argv:
        assert not path.exists();path.write_text(json.dumps(build(),indent=2));print(len(build()),hashlib.sha256(path.read_bytes()).hexdigest());sys.exit()
    # The development extension completes first; no simultaneous oversubscription.
    while sum(1 for p in (ROOT/'logs').glob('*.json') if not p.name.startswith('C3_'))<30:time.sleep(2)
    rows=json.loads(path.read_text());assert len(rows)==40
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(run,rows))

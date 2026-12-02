import argparse, hashlib, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parent
RC='experiments/representational_complexity/corrective.py'
R6='experiments/priority_investigations/round6/'
def manifest():
    rows=[]
    def add(id,script=RC,**kw):
        config=dict(data_seed=48000001,seed=456,eval_seed=49100001,mc=256,steps=8000,epsilon=.15,initial='2',n=2048,m=1);config.update(kw)
        rows.append(dict(id=id,script=script,config=config))
    add('T3_seq_retain',R6+'sequential_t123.py',n=8192,sequential_arm='retain',scale=2048)
    add('T3_seq_restart',R6+'sequential_t123.py',n=8192,sequential_arm='restart',scale=2048)
    add('T3_seq_frozen',R6+'sequential_t123.py',n=8192,sequential_arm='frozen_structure',scale=2048)
    add('T3_seq_optimizer_reset',R6+'sequential_t123.py',n=8192,sequential_arm='optimizer_reset',scale=2048)
    add('T1_osc_m1',scale=2048);add('T1_osc_m2',m=2,scale=2048);add('T1_osc_m4',m=4,scale=2048)
    add('T2_raw10',noise=.1);add('T2_oracle10',noise=.1,epsilon=.4750829733914482)
    add('T3_seq_structure_reset',R6+'sequential_t123.py',n=8192,sequential_arm='structure_reset',scale=2048)
    add('T3_seq_controller_reset',R6+'sequential_t123.py',n=8192,sequential_arm='controller_reset',scale=2048)
    add('T3_fixed_retain',R6+'fixed_sequential_t123.py',n=8192,initial='8',baseline_arm='retain',scale=2048)
    add('T3_fixed_restart',R6+'fixed_sequential_t123.py',n=8192,initial='8',baseline_arm='restart',scale=2048)
    add('T3_quality_informative',R6+'quality.py',scale=2048,quality='informative');add('T3_quality_redundant',R6+'quality.py',scale=2048,quality='redundant');add('T3_quality_undercovered',R6+'quality.py',scale=2048,quality='undercovered')
    return rows

def run(r):
    dst=ROOT/'runs'/r['id']; log=ROOT/'logs'/f"{r['id']}.log"
    cmd=[sys.executable,str(ROOT/r['script']),'--out',str(dst)]
    for k,v in r['config'].items():cmd.extend(['--'+k.replace('_','-'),str(v)])
    start=time.time();out={'id':r['id'],'command':cmd,'started':start}
    with log.open('w') as f:
        try:
            p=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=240,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'});out.update(returncode=p.returncode,execution_status='completed' if p.returncode==0 else 'failed')
        except subprocess.TimeoutExpired:out.update(execution_status='timeout')
    out['wall_seconds']=time.time()-start
    (ROOT/'logs'/f"{r['id']}.json").write_text(json.dumps(out,indent=2));print(r['id'],out['execution_status'],round(out['wall_seconds'],2),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');p.add_argument('--workers',type=int,default=4);p.add_argument('--manifest',default='development_manifest.json');a=p.parse_args();path=ROOT/a.manifest
    if a.freeze:
        assert not path.exists();path.write_text(json.dumps(manifest(),indent=2));print(len(manifest()),hashlib.sha256(path.read_bytes()).hexdigest());return
    rows=json.loads(path.read_text());(ROOT/'runs').mkdir(exist_ok=True);(ROOT/'logs').mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:list(pool.map(run,rows))
if __name__=='__main__':main()

import run_all as r, json, time, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=r.ROOT
# do not compete with the prior batch; wait for its children to finish before starting the extension
if __name__=='__main__':
    rows=json.loads((ROOT/'extension_manifest.json').read_text())
    while len(list((ROOT/'logs').glob('*.json')))<16:
        time.sleep(2)
    for row in rows:
        # convert the one flag to a separate argv token; run function accepts scalar args, so explicit wrapper below
        pass
    def run(row):
        dst=ROOT/'runs'/row['id'];log=ROOT/'logs'/f"{row['id']}.log"
        cmd=[sys.executable,str(ROOT/row['script']),'--out',str(dst)]
        for k,v in row['config'].items():
            if isinstance(v,bool):
                if v:cmd.append('--'+k.replace('_','-'))
            else:cmd.extend(['--'+k.replace('_','-'),str(v)])
        start=time.time();out={'id':row['id'],'command':cmd,'started':start}
        with log.open('w') as f:
            try:
                p=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=240,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'});out.update(returncode=p.returncode,execution_status='completed' if p.returncode==0 else 'failed')
            except subprocess.TimeoutExpired:out.update(execution_status='timeout')
        out['wall_seconds']=time.time()-start
        (ROOT/'logs'/f"{row['id']}.json").write_text(json.dumps(out,indent=2));print(row['id'],out['execution_status'],round(out['wall_seconds'],2),flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(run,rows))

"""Run pre-registered G1 frontier cells; preserve failures and split mismatches."""
import argparse, json, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def write(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',required=True);p.add_argument('--group',required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--registry',type=Path,default=HERE/'frontier_registry.json');a=p.parse_args()
    registry=read(a.registry)
    prior=read(HERE/'results/g1_v1.json')['records']+read(HERE/'results/g1_spambase_retry.json')['records']
    cells=[c for c in registry['cells'] if c['task']==a.task and c['group']==a.group and c['status']=='planned']
    assert cells,'unregistered/empty group'
    expected=[r['hashes'] for r in prior if r['task']==a.task]
    assert len(expected)==3 and all(h==expected[0] for h in expected)
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    records=[]
    for c in cells:
        name=f"{c['method']}_e{c['epsilon']:.2f}_w{c['width'] or 'adaptive'}"
        out=a.out/name
        args=[sys.executable,str(HERE/'pilot.py'),'--task',c['task'],'--method',c['method'],'--epsilon',str(c['epsilon']),'--seed',str(registry['seed']),'--split',str(registry['split']),'--steps',str(registry['steps']),'--out',str(out)]
        if c['width'] is not None:args+=['--width',str(c['width'])]
        with (a.out/(name+'.log')).open('w') as log:
            ret=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT)
        try:
            r=read(out/'result.json')
            assert ret.returncode==0 and r['status']=='completed' and r['hashes']==expected[0]
            assert r['task']==c['task'] and r['method']==c['method'] and r['epsilon']==c['epsilon'] and r['width']==c['width']
            assert r['seed']==registry['seed'] and r['split']==registry['split'] and r['steps']==registry['steps']
            assert not r['smoke'] and not r['test_scored'] and r['stable_pin']==registry['stable_pin']
            r.update(registry_group=a.group,cell=name)
        except Exception as e:
            r=dict(c,status='failed',cell=name,error=repr(e),returncode=ret.returncode)
            if (out/'failure.json').exists():r['worker_failure']=read(out/'failure.json')
        records.append(r)
        print('FRONTIER_RECORD '+json.dumps(r,allow_nan=False),flush=True)
        write(a.out/'summary.json',dict(protocol=registry['protocol'],task=a.task,group=a.group,planned=len(cells),completed=sum(r['status']=='completed' for r in records),records=records))
    if any(r['status']!='completed' for r in records):sys.exit(1)
if __name__=='__main__':main()

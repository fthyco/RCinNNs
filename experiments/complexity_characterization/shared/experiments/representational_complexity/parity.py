"""Fresh adapter parity; run from frozen repository with its dependencies."""
import argparse, json, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def adapted(out,steps):
    import preflight as p
    data=p.c.g.g3.data('SpiralHard',42)
    p.make_data=lambda *args:(data,data[2][1],data[2][1])
    args=argparse.Namespace(out=out,m=1,noise=0.,n=len(data[0][1]),seed=42,data_seed=314159,initial=2,steps=steps,epsilon=.15,mc=16)
    p.run(args)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=1200);p.add_argument('--child',action='store_true');a=p.parse_args();out=a.out.resolve()
    if a.child:adapted(out,a.steps);return
    out.mkdir(parents=True,exist_ok=False)
    subprocess.run([sys.executable,str(ROOT/'run.py'),'--seed','42','--steps',str(a.steps),'--out',str(out/'native')],check=True)
    subprocess.run([sys.executable,str(__file__),'--child','--steps',str(a.steps),'--out',str(out/'adapter')],check=True)
    base=json.loads(next((out/'native').rglob(f'SpiralHard_42_no_rb_{a.steps}.json')).read_text());candidate=json.loads((out/'adapter'/f'oscillatory_42_no_rb_{a.steps}.json').read_text())
    for row in candidate['trace']:row.pop('structural_audit')
    fields=['trace','train','state_hash','optimizer_hash','archive_hash','hashes','work','proposal_work','constraint_trace']
    result={k:base[k]==candidate[k] for k in fields};result['proposal_decisions']=[(r['step'],r['winner'],r['accepted']) for r in base['proposals']]==[(r['step'],r['winner'],r['accepted']) for r in candidate['proposals']]
    result['mc_counters']=base['mc_counters']==json.loads((out/'adapter'/'summary.json').read_text())['mc_counters']
    (out/'parity.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
    if not all(result.values()):raise SystemExit(1)
if __name__=='__main__':main()

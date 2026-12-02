"""E07.1: same stable binary algorithm, select a supported 2-D task."""
import argparse, json, time, traceback, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/'code'), str(ROOT/'code'/'src')]
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import torch
import certified_screening as c

def run(task, seed, steps, epsilon, out):
    out.mkdir(parents=True, exist_ok=False)
    c.AUDIT=True; torch.set_num_threads(1); c.o.install('fused'); c.g.AblationModel=c.RefModel; c.RefModel.formulation='latent'
    counters=c.monte_carlo_gradients.install(c.g,8,8,True); c.g.proposal=c.pairwise; c.g.ROOT=out
    start=time.perf_counter()
    try:
        c.g.run((task,seed,'400',steps,'after','no_rb',epsilon))
        f=out/f'{task}_{seed}_no_rb_{steps}.json'; d=json.loads(f.read_text()); d.update(formulation='latent_certified_risk_repair_constraint',mc_counters=counters,wall=time.perf_counter()-start); f.write_text(json.dumps(d,indent=2,allow_nan=False)); print('DONE',task,seed,flush=True)
    except Exception as e:
        (out/'failure.json').write_text(json.dumps(dict(task=task,seed=seed,steps=steps,predictive_constraint=epsilon,error=str(e),status='representation_infeasible' if isinstance(e,c.RepresentationInfeasible) else 'error',traceback=traceback.format_exc()),indent=2)); raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',choices=['xor','radial','DoubleMoon','Spiral','SpiralHard'],required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--steps',type=int,default=8000);p.add_argument('--epsilon',type=float,default=.15);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.task,a.seed,a.steps,a.epsilon,a.out.resolve())

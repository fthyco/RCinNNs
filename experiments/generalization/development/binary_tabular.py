"""E07.2 binary feature-dimension adapter; stable source is read-only."""
import argparse, inspect, json, os, sys, time, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'code'/'src')]
import torch
import certified_screening as c
import tabular_data

def replace(src, old, new):
    assert src.count(old)==1, (old,src.count(old))
    return src.replace(old,new)

def run(task,seed,steps,epsilon,out,adapt=True):
    out.mkdir(parents=True,exist_ok=False)
    c.AUDIT=True;torch.set_num_threads(1);c.o.install('fused');c.g.AblationModel=c.RefModel;c.RefModel.formulation='latent';c.g.proposal=c.pairwise;c.g.ROOT=out
    if adapt:
        src=replace(inspect.getsource(c.g.run),'m=AblationModel(seed,2,96);','m=AblationModel(seed,2,96,input_dim=x.shape[1]);')
        exec(compile(src,'<E07.2 input adapter>','exec'),c.g.__dict__)
        src=replace(inspect.getsource(c.monte_carlo_gradients.install),'(2 if binary else m.input_dim)','m.input_dim')
        exec(compile(src,'<E07.2 work adapter>','exec'),c.monte_carlo_gradients.__dict__)
    if task in ('BreastCancer','WineCultivarBinary'):
        assert adapt
        c.g.g3.data=tabular_data.data
    counters=c.monte_carlo_gradients.install(c.g,8,8,True)
    start=time.perf_counter()
    try:
        c.g.run((task,seed,'400',steps,'after','no_rb',epsilon))
        f=out/f'{task}_{seed}_no_rb_{steps}.json';d=json.loads(f.read_text());d.update(formulation='latent_certified_risk_repair_constraint',mc_counters=counters,wall=time.perf_counter()-start,adapter='input_dim_and_work' if adapt else 'none');f.write_text(json.dumps(d,indent=2,allow_nan=False));print('DONE',task,seed,flush=True)
    except Exception as e:
        (out/'failure.json').write_text(json.dumps(dict(task=task,seed=seed,steps=steps,epsilon=epsilon,error=str(e),traceback=traceback.format_exc()),indent=2));raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--steps',type=int,default=8000);p.add_argument('--epsilon',type=float,default=.15);p.add_argument('--out',type=Path,required=True);p.add_argument('--no-adapter',action='store_true');a=p.parse_args();run(a.task,a.seed,a.steps,a.epsilon,a.out.resolve(),not a.no_adapter)

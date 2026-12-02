"""E09 objective comparison: shared target-independent allocation; no auxiliary gradient."""
import argparse, inspect, json, os, sys, time, traceback
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
ROOT=Path(__file__).resolve().parent.parent
# works as experiments/E09_penalized/worker.py or local e09/worker.py
if not (ROOT/'code').exists(): ROOT=ROOT.parent
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'code'/'src')]
import torch
import certified_screening as c

def install(mode):
    torch.set_num_threads(1);c.AUDIT=True;c.o.install('fused');c.RefModel.formulation='latent';c.g.AblationModel=c.RefModel;c.g.proposal=c.pairwise
    src=inspect.getsource(c.monte_carlo_gradients.install)
    old='if dual.ema is None or dual.ema>dual.target:'
    assert src.count(old)==1
    exec(compile(src.replace(old,'if False:'),'<E09 no auxiliary>','exec'),c.monte_carlo_gradients.__dict__)
    src=inspect.getsource(c.g.run)
    a=src.index('   if mode==\'scheduled\':');b=src.index('   target=tuple(max(a,b)',a)
    src=src[:a]+"   target=tuple(min(m.budget,r+2) for r in m.required_all())\n"+src[b:]
    # Remove unreachable trial-close block so no epsilon-dependent control remains.
    a=src.index("  if order=='after' and t%400==0");b=src.index('  if t%400==0 or t==steps:',a)
    src=src[:a]+src[b:]
    exec(compile(src,'<E09 independent capacity>','exec'),c.g.__dict__)
    if mode!='adaptive':
        value=float(mode);Base=c.g.DualConstraint
        class Constant(Base):
            @property
            def multiplier(self):return value
            def observe_train_nll(self, nll):
                self.ema=nll if self.ema is None else self.decay*self.ema+(1-self.decay)*nll
        c.g.DualConstraint=Constant
    return c.monte_carlo_gradients.install(c.g,8,8,True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['adaptive','1','10','100'],required=True);p.add_argument('--steps',type=int,default=8000);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
    try:
        counters=install(a.mode);c.g.ROOT=a.out
        c.g.run(('SpiralHard',42,'400',a.steps,'after','no_rb',.15))
        path=a.out/f'SpiralHard_42_no_rb_{a.steps}.json';d=json.loads(path.read_text());d.update(objective_mode=a.mode,capacity_policy='required_all_plus_two',auxiliary=False,mc_counters=counters,wall=time.perf_counter()-start);path.write_text(json.dumps(d,indent=2,allow_nan=False));print('DONE',a.mode,flush=True)
    except Exception as e:
        (a.out/'failure.json').write_text(json.dumps(dict(mode=a.mode,steps_requested=a.steps,error=str(e),traceback=traceback.format_exc()),indent=2));raise
if __name__=='__main__':main()

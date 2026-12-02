import argparse,json,resource
from pathlib import Path
import torch
import certified_screening as c
Original=c.g.DualConstraint

def fixed_class(value):
    class Fixed(Original):
        @property
        def multiplier(self): return value
    return Fixed

def run(variant,seed,steps,out):
    c.AUDIT=True;torch.set_num_threads(1);c.o.install('fused');c.g.AblationModel=c.RefModel;c.RefModel.formulation='latent';c.g.proposal=c.pairwise
    counters=c.monte_carlo_gradients.install(c.g,8,8,True);c.monte_carlo_gradients.AUX_ENABLED=True
    c.g.DualConstraint=Original if variant=='adaptive' else fixed_class(float(variant))
    c.g.ROOT=out;out.mkdir(parents=True,exist_ok=False)
    c.g.run(('SpiralHard',seed,'400',steps,'after','no_rb',.15))
    f=out/f'SpiralHard_{seed}_no_rb_{steps}.json';d=json.loads(f.read_text());d.update(multiplier_variant=variant,mc_counters=counters,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);f.write_text(json.dumps(d,indent=2,allow_nan=False));print('DONE',variant,seed,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('variant',choices=['adaptive','1','10','100']);p.add_argument('seed',type=int);p.add_argument('steps',type=int);p.add_argument('out',type=Path);a=p.parse_args();run(a.variant,a.seed,a.steps,a.out.resolve())

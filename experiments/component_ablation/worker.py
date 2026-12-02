import argparse,json,time,resource
from pathlib import Path
import certified_screening as c
import torch

def run(variant,seed,steps,out):
    c.AUDIT=True; torch.set_num_threads(1); c.o.install('fused'); c.g.AblationModel=c.RefModel; c.RefModel.formulation='latent'; c.g.proposal=c.pairwise
    counters=c.monte_carlo_gradients.install(c.g,8,8,True)
    c.monte_carlo_gradients.AUX_ENABLED=variant not in ('no_aux','both')
    c.g.ROOT=out;out.mkdir(parents=True,exist_ok=False)
    source_variant='no_search' if variant in ('no_search','both') else 'no_rb'
    f=out/f'SpiralHard_{seed}_{source_variant}_{steps}.json'
    start=time.perf_counter()
    c.g.run(('SpiralHard',seed,'400',steps,'after',source_variant,.15))
    d=json.loads(f.read_text());d.update(component_variant=variant,mc_counters=counters,wall=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    f.write_text(json.dumps(d,indent=2,allow_nan=False)); print('DONE',variant,seed,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('variant',choices=['full','no_aux','no_search','both']);p.add_argument('seed',type=int);p.add_argument('steps',type=int);p.add_argument('out',type=Path);a=p.parse_args();run(a.variant,a.seed,a.steps,a.out.resolve())

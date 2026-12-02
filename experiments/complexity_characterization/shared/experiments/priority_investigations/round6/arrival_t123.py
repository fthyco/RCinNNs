"""Nested evidence-arrival interventions for sequential adapters; no changes to Stable."""
import argparse,copy,sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'representational_complexity'))
import corrective as c
import torch
from diva.data import dataset_fingerprint
from generators.controlled import make as native_make

def make(a,arrival):
    b=copy.copy(a);b.n=8192;d,p,clean,rho,meta=native_make(b);x,y=d[0]
    assert a.family=='oscillatory' and not a.hetero and a.noise==0
    frac=torch.remainder(2*a.m*x[:,0],1.);dist=torch.minimum(frac,1-frac)/(2*a.m)
    if arrival=='representative':ids=torch.arange(8192)
    elif arrival=='informative':ids=torch.argsort(dist,stable=True)
    elif arrival=='coverage_completion':ids=torch.argsort(dist,descending=True,stable=True)
    elif arrival=='redundant':ids=torch.cat([torch.arange(128),torch.arange(128).repeat(3),torch.arange(128,7808)])
    else:raise ValueError(arrival)
    assert len(ids)==8192
    tr=(x[ids[:a.n]],y[ids[:a.n]]);h=dict(d[3]);h['train_sha256']=dataset_fingerprint(*tr)
    meta=dict(meta,arrival=arrival,unique_observations=int(ids[:a.n].unique().numel()),mean_boundary_distance=float(dist[ids[:a.n]].mean()),nested_verified=True)
    return (tr,d[1],d[2],h),p,clean,rho,meta

if __name__=='__main__':
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--arrival',required=True,choices=['representative','informative','coverage_completion','redundant']);p.add_argument('--backend',choices=['diva','fixed_bayesian'],default='diva');a,remaining=p.parse_known_args();sys.argv=[sys.argv[0]]+remaining;c.make=lambda cfg:make(cfg,a.arrival)
    if a.backend=='diva':
        import sequential_t123;sequential_t123.main()
    else:
        import fixed_sequential_confirm;fixed_sequential_confirm.main()

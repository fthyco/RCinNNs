"""Experimental-only same-support empirical weighting diagnostic, not a Stable change.
Fixed class counts, N, nominal likelihood scaling, split hashes, support and seeds.
"""
import copy, math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import quality as q
import torch
from diva.data import dataset_fingerprint

def weighted_make(a):
    b=copy.copy(a);b.quality='redundant'
    data,prob,clean,rho,meta=q.quality_make(b)
    x,y=data[0]
    # All repeated observations have identical labels (clean deterministic task).
    u,inv,counts=torch.unique(x,dim=0,sorted=True,return_inverse=True,return_counts=True)
    yy=torch.zeros(len(u),dtype=y.dtype);yy[inv]=y
    assert torch.equal(yy[inv],y) and len(u)==128
    frac=torch.remainder(2*a.m*u[:,0],1.);dist=torch.minimum(frac,1-frac)/(2*a.m)
    allocated=torch.ones(len(u),dtype=torch.long)
    for k in (0,1):
        idx=torch.where(yy==k)[0];n=int((y==k).sum());assert len(idx)==64
        remaining=n-len(idx);w=torch.exp(-8*a.m*dist[idx]);target=remaining*w/w.sum();floor=target.floor().long()
        allocated[idx]+=floor;left=remaining-int(floor.sum());order=torch.argsort(target-floor,descending=True,stable=True);allocated[idx[order[:left]]]+=1
    ids=torch.repeat_interleave(torch.arange(len(u)),allocated)
    ids=ids[torch.randperm(len(ids),generator=torch.Generator().manual_seed(a.data_seed+8123))]
    tr=(u[ids].clone(),yy[ids].clone());assert len(ids)==a.n and torch.equal(torch.unique(tr[0],dim=0),u)
    assert torch.equal(torch.bincount(tr[1].long(),minlength=2),torch.bincount(y.long(),minlength=2))
    h=dict(data[3]);h['train_sha256']=dataset_fingerprint(*tr)
    meta=dict(meta);meta.pop('quality_indices',None);meta.update(quality=a.quality,unique_observations=len(u),reference_train_sha256=data[3]['train_sha256'],multiplicities=allocated.tolist(),reference_multiplicities=counts.tolist(),mean_boundary_distance=float(dist[ids].mean()),reference_mean_boundary_distance=float(dist[inv].mean()),weighting_rule='one count per support point, distribute remainder per class by largest remainder proportional to exp(-8*m*distance)',support_sha256=dataset_fingerprint(u,yy))
    assert meta['mean_boundary_distance']<meta['reference_mean_boundary_distance']
    return (tr,data[1],data[2],h),prob,clean,rho,meta
if __name__=='__main__':
    p=q.c.parser();p.add_argument('--quality',choices=['redundant_boundary_weighted'],required=True);a=p.parse_args();q.validate_pin();assert a.scale==2048 and a.n==2048;q.c.make=weighted_make;q.c.run(a)

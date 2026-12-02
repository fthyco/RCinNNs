"""A genuine 2-D teacher family with explicit topology and balanced complexity intervention.
A fixed total positive mass .25, m disjoint diamond-shaped decision regions.
The teacher max of affine absolute-value pyramids is exactly ReLU representable:
abs(z)=ReLU(z)+ReLU(-z); max(a,b)=b+ReLU(a-b).
"""
import math,torch
import corrective as c
from diva.data import dataset_fingerprint

def make(a):
    ngrid=math.ceil(math.sqrt(a.m));radius=math.sqrt(.25/(2*a.m));assert radius<=.5/ngrid+1e-12
    centers=torch.tensor([((i%ngrid+.5)/ngrid,(i//ngrid+.5)/ngrid) for i in range(a.m)],dtype=torch.float64)
    def split(n,s):
        g=lambda z:torch.Generator().manual_seed(z)
        x=torch.stack([torch.rand(n,generator=g(s),dtype=torch.float64),torch.rand(n,generator=g(s+200000),dtype=torch.float64)],1)
        logit=(radius-(x[:,None,:]-centers).abs().sum(-1)).max(1).values;clean=(logit>0).double();rho=torch.full_like(clean,a.noise);p=clean*(1-rho)+(1-clean)*rho;y=(torch.rand(n,generator=g(s+100000),dtype=torch.float64)<p).double();return (x,y),p,clean,rho
    tr=tuple(v[:a.n].clone() for v in split(8192,a.data_seed+1)[0]);va=split(1024,a.data_seed+2)[0];te,p,clean,rho=split(4096,a.data_seed+3)
    hashes={k:dataset_fingerprint(*v) for k,v in zip(('train_sha256','validation_sha256','evaluation_sha256'),(tr,va,te))};meta=dict(teacher='max_signed_diamond_relu',functional_proxy='number_of_connected_positive_regions',positive_regions=a.m,positive_mass_theory=.25,centers=centers.tolist(),radius=radius,positive_mass_empirical=float(clean.mean()))
    return (tr,va,te,hashes),p,clean,rho,meta
if __name__=='__main__':
    a=c.parser().parse_args();assert a.family=='teacher';torch.set_num_threads(1);c.make=make;c.run(a)

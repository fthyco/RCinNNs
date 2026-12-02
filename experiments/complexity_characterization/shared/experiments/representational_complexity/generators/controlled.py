"""Registered synthetic populations. No training or evaluation-dependent tuning."""
import math, torch
from diva.data import dataset_fingerprint

def make(a):
    rng=lambda s:torch.Generator().manual_seed(s)
    teacher=None; threshold=0.; meta={}
    if a.family=='teacher':
        g=rng(a.data_seed+900000+a.teacher_id); sizes=[2]+[a.m]*a.teacher_depth+[1]
        teacher=[(torch.randn((i,j),generator=g,dtype=torch.float64)/math.sqrt(i),torch.randn(j,generator=g,dtype=torch.float64)*.3) for i,j in zip(sizes,sizes[1:])]
        def logits(x):
            for w,b in teacher[:-1]: x=(x@w+b).relu()
            w,b=teacher[-1];return (x@w+b).flatten()
        grid=torch.rand((16384,2),generator=rng(a.data_seed+800000),dtype=torch.float64);z=logits(grid);threshold=float(z.median());meta['teacher_logit_std']=float(z.std());meta['teacher_abs_margin_quantiles']=(z-threshold).abs().quantile(torch.tensor([.1,.5,.9],dtype=z.dtype)).tolist()
        if z.std()<1e-8:raise ValueError('degenerate teacher, preserve failure')
    def split(count,s):
        x1=torch.rand(count,generator=rng(s),dtype=torch.float64);x2=torch.rand(count,generator=rng(s+200000),dtype=torch.float64)
        x=torch.stack((x1, x2 if a.family!='oscillatory' else torch.zeros_like(x1)),1)
        if a.family=='teacher':clean=(logits(x)>threshold).double()
        else:
            z=torch.sin(2*math.pi*a.m*x1)
            if a.family=='checkerboard':z=z*torch.sin(2*math.pi*a.m*x2)
            clean=(z>0).double()
        rho=torch.full_like(clean,a.noise)
        if a.hetero:rho=torch.where(x1<.5,torch.zeros_like(rho),torch.full_like(rho,a.noise))
        p=clean*(1-rho)+(1-clean)*rho;u=torch.rand(count,generator=rng(s+100000),dtype=torch.float64);y=(u<p).double()
        return (x,y),p,clean,rho
    maximum,_,_,_=split(8192,a.data_seed+1)
    tr=tuple(v[:a.n].clone() for v in maximum); direct,_,_,_=split(a.n,a.data_seed+1)
    assert all(torch.equal(x,y) for x,y in zip(tr,direct)), 'nested prefix mismatch'
    va,_,_,_=split(1024,a.data_seed+2);te,p,clean,rho=split(4096,a.data_seed+3)
    if a.family!='teacher':
        cells=(tr[0][:,0]*2*a.m).long().clamp_max(2*a.m-1)
        if a.family=='checkerboard':cells=cells*2*a.m+(tr[0][:,1]*2*a.m).long().clamp_max(2*a.m-1)
        nregions=(2*a.m)**(2 if a.family=='checkerboard' else 1);counts=torch.bincount(cells,minlength=nregions);meta.update(regions=nregions,empty_regions=int((counts==0).sum()),min_region_count=int(counts.min()),boundary_length= (2*(2*a.m-1) if a.family=='checkerboard' else 2*a.m-1))
    meta.update(train_positive=float(tr[1].mean()),maximum_sha256=dataset_fingerprint(*maximum),nested_verified=True)
    h={k:dataset_fingerprint(*v) for k,v in zip(('train_sha256','validation_sha256','evaluation_sha256'),(tr,va,te))}
    return (tr,va,te,h),p,clean,rho,meta

"""Evidence quality controls with independent coverage/duplication metrics."""
import sys,copy,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'representational_complexity'))
import corrective as c
import torch
from diva.data import dataset_fingerprint
from generators.controlled import make as native_make

def make(a):
    base=native_make(a);d,p,clean,rho,meta=base;tx,ty=d[0];assert a.n==2048 and a.family=='oscillatory' and not a.noise
    big=copy.copy(a);big.n=8192;maximum=native_make(big)[0][0];x,y=maximum
    frac=torch.remainder(2*a.m*x[:,0],1.);distance=torch.minimum(frac,1-frac)/(2*a.m);g=torch.Generator().manual_seed(a.data_seed+8123)
    if a.quality=='representative':ids=torch.arange(a.n)
    else:
        chosen=[]
        for k in (0,1):
            count=int((ty==k).sum());eligible=torch.where(y==k)[0]
            if a.quality=='redundant':
                n=min(len(eligible),64 if a.severity=='high' else 256);sel=eligible[:n].repeat(math.ceil(count/n))[:count]
            elif a.quality=='random':sel=eligible[torch.randperm(len(eligible),generator=g)[:count]]
            elif a.severity=='high':sel=eligible[torch.argsort(distance[eligible],descending=a.quality=='undercovered',stable=True)[:count]]
            else:
                # Soft preference, all candidate observations have strictly positive probability.
                v=distance[eligible]*4*a.m;w=torch.exp((v if a.quality=='undercovered' else -v)*2);sel=eligible[torch.multinomial(w,count,replacement=False,generator=g)]
            chosen.append(sel)
        ids=torch.cat(chosen);ids=ids[torch.randperm(len(ids),generator=g)]
    tr=(x[ids].clone(),y[ids].clone());assert torch.equal(torch.bincount(tr[1].long(),minlength=2),torch.bincount(ty.long(),minlength=2))
    counts=torch.bincount(ids,minlength=8192).double();nonzero=counts[counts>0];bins=torch.bincount((tr[0][:,0]*64).long().clamp_max(63),minlength=64).double();f=bins/bins.sum();u=torch.ones_like(f)/64;mid=(f+u)/2;js=float((torch.xlogy(f,f/mid).sum()+torch.xlogy(u,u/mid).sum())/2);h=dict(d[3]);h['train_sha256']=dataset_fingerprint(*tr)
    meta=dict(meta,quality=a.quality,severity=a.severity,unique_observations=int((counts>0).sum()),duplicate_fraction=1-int((counts>0).sum())/a.n,kish_duplicate_ess=float(counts.sum().square()/counts.square().sum()),spatial_coverage=float((bins>0).double().mean()),population_js_divergence=js,boundary_region_fraction=float((distance[ids]<.05/a.m).double().mean()),mean_boundary_distance=float(distance[ids].mean()),quality_indices=ids.tolist(),class_counts=torch.bincount(tr[1].long(),minlength=2).tolist(),note='Kish duplicate ESS is a multiplicity proxy, not exact statistical ESS. Hard support interventions are not identifiable by importance reweighting.')
    return (tr,d[1],d[2],h),p,clean,rho,meta
if __name__=='__main__':
    p=c.parser();p.add_argument('--quality',choices=['representative','redundant','undercovered','informative','random'],required=True);p.add_argument('--severity',choices=['low','high'],default='high');a=p.parse_args();torch.set_num_threads(1);c.make=make;c.run(a)

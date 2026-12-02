"""P21.B fixed N/s, class-count-matched sampling intervention; preserve evaluation."""
import sys, hashlib, math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'representational_complexity'))
import corrective as c
import torch
from diva.data import dataset_fingerprint
PIN='9c92ad978c33519653b4ddb16d0bf7607a26d618'

def validate_pin():
    b=Path(c.__file__).read_bytes();assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==PIN

def quality_make(a):
    base=make(a);data,prob,clean,rho,meta=base
    assert a.n==2048 and a.family=='oscillatory' and a.noise==0 and not a.hetero
    if a.quality=='representative':return base
    import copy
    big=copy.copy(a);big.n=8192;maximum=make(big)[0][0];x,y=maximum;tx,ty=data[0];indices=[]
    frac=torch.remainder(2*a.m*x[:,0],1.);distance=torch.minimum(frac,1-frac)/(2*a.m)
    for k in (0,1):
        count=int((ty==k).sum());eligible=torch.where(y==k)[0]
        if a.quality=='redundant':selected=eligible[:64].repeat(math.ceil(count/64))[:count]
        else:
            ranks=torch.argsort(distance[eligible],descending=a.quality=='undercovered',stable=True);selected=eligible[ranks[:count]]
        indices.append(selected)
    ids=torch.cat(indices);ids=ids[torch.randperm(len(ids),generator=torch.Generator().manual_seed(a.data_seed+8123))];tr=(x[ids].clone(),y[ids].clone())
    assert torch.equal(torch.bincount(tr[1].long(),minlength=2),torch.bincount(ty.long(),minlength=2))
    h=dict(data[3]);h['train_sha256']=dataset_fingerprint(*tr);meta=dict(meta);meta.update(quality=a.quality,unique_observations=int(ids.unique().numel()),class_counts=torch.bincount(tr[1].long(),minlength=2).tolist(),mean_boundary_distance=float(distance[ids].mean()),representative_train_sha256=data[3]['train_sha256'],nested_verified=False,quality_indices=ids.tolist());return (tr,data[1],data[2],h),prob,clean,rho,meta
make=c.make
if __name__=='__main__':
    p=c.parser();p.add_argument('--quality',choices=['representative','redundant','undercovered','informative'],required=True);a=p.parse_args();validate_pin();assert a.scale==2048 and a.n==2048;c.make=quality_make;c.run(a)

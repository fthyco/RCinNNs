"""Development extension: explicit task families and uncertainty policies.
Native corrective training kernel, no changes to Stable sources.
"""
import copy, math, torch
from scipy.optimize import brentq
from scipy.spatial import cKDTree
import corrective as c
from diva.data import dataset_fingerprint
from generators.controlled import make as native_make

def H(p):
    return 0. if p==0 else -p*math.log(p)-(1-p)*math.log1p(-p)

def rate_for_entropy(h):
    if not 0<=h<=math.log(2):raise ValueError('infeasible entropy target')
    return 0. if h==0 else brentq(lambda r:H(r)-h,1e-15,.5)

def data(a):
    if a.teacher_nested or a.profile!='native':
        assert a.family in ('oscillatory','checkerboard','teacher')
        # The teacher is a ReLU spline with m disjoint triangular bumps.
        # Each positive interval has length 1/(2m), so the clean positive mass is .5. The exact functional proxy is m connected positive components.
        assert not a.teacher_nested or (a.family=='teacher' and a.m>=1)
        h=a.entropy_target
        frac={'homogeneous':1.,'heterogeneous':.5,'localized':.25,'boundary':.5,'away':.5}.get(a.profile)
        r=a.noise if frac is None else rate_for_entropy(h/frac)
        def split(n,s):
            g=lambda z:torch.Generator().manual_seed(z)
            x1=torch.rand(n,generator=g(s),dtype=torch.float64);x2=torch.rand(n,generator=g(s+200000),dtype=torch.float64)
            x=torch.stack((x1,x2 if a.family!='oscillatory' else torch.zeros_like(x1)),1)
            if a.teacher_nested:
                centers=(torch.arange(a.m,dtype=torch.float64)+.5)/a.m
                logits=(1-2*a.m*(x1[:,None]-centers).abs()).clamp_min(0).sum(1)-.5
                clean=(logits>0).double()
            else:
                z=torch.sin(2*math.pi*a.m*x1)
                if a.family=='checkerboard':z=z*torch.sin(2*math.pi*a.m*x2)
                clean=(z>0).double()
            # For oscillatory x uniform, normalized boundary distance U~Unif(0,1).
            # For checkerboard, min of two iid U, median = 1-sqrt(.5).
            frac_x=torch.remainder(2*a.m*x1,1);u=2*torch.minimum(frac_x,1-frac_x)
            if a.family=='checkerboard':
                frac_y=torch.remainder(2*a.m*x2,1);u=torch.minimum(u,2*torch.minimum(frac_y,1-frac_y));cut=1-math.sqrt(.5)
            else:cut=.5
            masks={'native':torch.ones(n,dtype=torch.bool),'homogeneous':torch.ones(n,dtype=torch.bool),'heterogeneous':x1<.5,'localized':x1<.25,'boundary':u<cut,'away':u>=cut}
            if a.teacher_nested and a.profile in ('boundary','away'):raise ValueError('teacher boundary profile not implemented')
            rho=r*masks[a.profile].double();p=clean*(1-rho)+(1-clean)*rho;y=(torch.rand(n,generator=g(s+100000),dtype=torch.float64)<p).double()
            return (x,y),p,clean,rho
        tr=split(8192,a.data_seed+1)[0];tr=tuple(v[:a.n].clone() for v in tr);va=split(1024,a.data_seed+2)[0];te,p,clean,rho=split(4096,a.data_seed+3)
        hashes={k:dataset_fingerprint(*v) for k,v in zip(('train_sha256','validation_sha256','evaluation_sha256'),(tr,va,te))}
        meta=dict(profile=a.profile,theoretical_entropy=H(r)*(frac if frac is not None else 1),sample_entropy=float(-(torch.xlogy(rho,rho)+torch.xlogy(1-rho,1-rho)).mean()),rho=r,teacher_components=a.m if a.teacher_nested else None,train_positive=float(tr[1].mean()))
        return (tr,va,te,hashes),p,clean,rho,meta
    return native_make(a)

def estimate_entropy(train):
    """Training-only two-fold nearest-neighbor disagreement, homogeneous symmetric flip.
    Assumes deterministic locally constant clean labels and negligible nearest-neighbor boundary crossing.
    Cross-boundary pairs can upward-bias estimate; not general aleatoric identification.
    """
    x,y=train;x=x.numpy();y=y.numpy();d=[]
    for test,ref in [(slice(None,None,2),slice(1,None,2)),(slice(1,None,2),slice(None,None,2))]:
        _,idx=cKDTree(x[ref]).query(x[test],k=1);d.extend((y[test]!=y[ref][idx]).tolist())
    disagreement=sum(d)/len(d)
    if disagreement>.5:raise ValueError('disagreement exceeds identifiable symmetric-noise domain')
    r=(1-math.sqrt(1-2*disagreement))/2
    return H(r),dict(disagreement=disagreement,estimated_flip=r,n=len(d),assumptions='homogeneous symmetric independent flips; local clean-label constancy')

def main():
    p=c.parser();p.add_argument('--teacher-nested',action='store_true');p.add_argument('--profile',choices=['native','homogeneous','heterogeneous','localized','boundary','away'],default='native');p.add_argument('--entropy-target',type=float,default=.15);p.add_argument('--policy',choices=['raw','oracle','estimated'],default='raw');p.add_argument('--kappa',type=float,default=.15);a=p.parse_args();torch.set_num_threads(1);d=data(a)
    meta=d[4];meta.update(constraint_policy=a.policy)
    if a.policy=='oracle':a.epsilon=meta.get('theoretical_entropy',H(a.noise))+a.kappa
    elif a.policy=='estimated':
        assert a.profile=='native' and not a.hetero
        h,info=estimate_entropy(d[0][0]);a.epsilon=h+a.kappa;meta.update(estimated_entropy=h,estimator=info)
    meta['effective_epsilon']=a.epsilon;c.make=lambda _:d;c.run(a)
if __name__=='__main__':main()

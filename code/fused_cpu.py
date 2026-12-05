"""Exact CPU float64 optimizations. No fastmath, no changed RNG law."""
import numpy as np, torch
from numba import njit
from functools import lru_cache
from torch.nn import functional as F
import coordinate_cache as old
import coordinate_identity as identity
import multiclass
from diva.multilayer import CoordinateAdam, MultilayerDIVA, FLOOR, inclusion
from diva.model import normal_kl
U=np.uint64
orig_step=CoordinateAdam.step
orig_binary=MultilayerDIVA.costs
@njit(cache=True,inline='always')
def mix(x):
    x=x+U(0x9e3779b97f4a7c15);x=(x^(x>>U(30)))*U(0xbf58476d1ce4e5b9);x=(x^(x>>U(27)))*U(0x94d049bb133111eb);return x^(x>>U(31))
@njit(cache=True)
def uniforms(seed,layer,samples,coords):
    k=len(samples);n=len(coords);a=np.empty((k,n),np.float64);b=np.empty((k,n),np.float64)
    for i in range(k):
        for j in range(n):
            h=mix(seed^layer^samples[i]^coords[j]);a[i,j]=(float(mix(h^U(0x32671))>>U(12))+.5)*2.**-52;b[i,j]=(float(mix(h^U(0x89239))>>U(12))+.5)*2.**-52
    return a,b

def fused_noise(seed,j,s,k):
    a,b=uniforms(U(seed),old.layer_mix(j),old.sample_mix(k).ravel(),old.coordinate_mix(s).ravel())
    # Keep NumPy transcendental evaluation and ordering identical.
    return torch.from_numpy((np.sqrt(-2*np.log(a))*np.cos(2*np.pi*b)).reshape((k,*s)))

def vector_kl(m):
    shapes=[a.shape for a in m.mu];sizes=[a.numel() for a in m.mu]
    mu=torch.cat([a.reshape(-1) for a in m.mu]);rho=torch.cat([b.reshape(-1) for b in m.rho]);return [v.reshape(s) for v,s in zip(normal_kl(mu,F.softplus(rho)+FLOOR).split(sizes),shapes)]

def costs(m,weighting='inclusion',q=None,vec=False):
    q=m.laws() if q is None else q;p=[inclusion(v) for v in q]
    k=vector_kl(m) if vec else [normal_kl(a,F.softplus(b)+FLOOR) for a,b in zip(m.mu,m.rho)]
    s=0*m.rate_mu.sum()
    for i,w in enumerate(m.widths):
        if w>1:s=s+(q[i]*(q[i].clamp_min(1e-300).log()-old.prior_log_mass(w))).sum()
    if weighting=='unweighted':h=sum(v.sum() for v in k[:-1])
    else:h=sum((k[2*i]*p[i]*(p[i-1][:,None] if i else 1)).sum()+(k[2*i+1]*p[i]).sum() for i in range(m.depth))+(k[-2]*(p[-1][:,None] if k[-2].ndim==2 else p[-1])).sum()
    return s,k[-1].sum(),h

@lru_cache(maxsize=8)
def corrections(b1,b2,dtype):
    t=torch.arange(65537,dtype=dtype);return 1-t.new_tensor(b1).pow(t),1-t.new_tensor(b2).pow(t)
@torch.no_grad()
def cached_step(self):
    for group in self.param_groups:
        b1,b2=group['betas']
        for p in group['params']:
            if p.grad is None:continue
            s=self.state[p]
            if not s:s.update(step=torch.zeros_like(p,dtype=torch.long),exp_avg=torch.zeros_like(p),exp_avg_sq=torch.zeros_like(p))
            s['step'].add_(1);s['exp_avg'].lerp_(p.grad,1-b1);s['exp_avg_sq'].mul_(b2).addcmul_(p.grad,p.grad,value=1-b2)
            if p.device.type=='cpu' and int(s['step'].max())<=65536:
                a,b=corrections(b1,b2,p.dtype);c1,c2=a[s['step']],b[s['step']]
            else:
                t=s['step'].to(p.dtype);c1,c2=1-t.new_tensor(b1).pow(t),1-t.new_tensor(b2).pow(t)
            p.add_(-group['lr']*(s['exp_avg']/c1)/(s['exp_avg_sq'].sqrt()/c2.sqrt()+group['eps']))

def install(mode):
    old.install('cache');MultilayerDIVA.costs=lambda m,weighting='inclusion':costs(m,weighting,vec=mode in ('vector','all')) if mode!='reference' else orig_binary(m,weighting)
    if mode in ('fused','vector','all','adam'):identity.noise=fused_noise
    if mode in ('vector','all'):multiclass.Model.costs=lambda m,weighting='inclusion',q=None:costs(m,weighting,q,True)
    CoordinateAdam.step=cached_step if mode in ('all','adam') else orig_step

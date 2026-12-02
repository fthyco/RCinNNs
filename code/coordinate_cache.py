"""G7.8 exact-coordinate noise cache, constant prior/cut cache, local law reuse."""
from functools import lru_cache
import numpy as np, torch
from torch.nn import functional as F
import coordinate_identity as identity
import multiclass
from diva.model import log_width_mass, normal_kl
from diva.multilayer import FLOOR, inclusion, MultilayerDIVA
U=np.uint64
original_noise=identity.noise
original_cuts=MultilayerDIVA.cuts
original_costs=multiclass.Model.costs

@lru_cache(maxsize=256)
def coordinate_mix(s):
    ids=identity.keys(s).numpy().astype(np.uint64)[None,:]
    return identity.mix(ids+U(0xdeadbeef))
@lru_cache(maxsize=32)
def sample_mix(k):
    return identity.mix(np.arange(k,dtype=np.uint64)[:,None]+U(0xabc9))
@lru_cache(maxsize=32)
def layer_mix(j):
    return identity.mix(U(j)+U(0x1379))
def fast_noise(seed,j,s,k):
    h=identity.mix(U(seed)^layer_mix(j)^sample_mix(k)^coordinate_mix(s))
    a=((identity.mix(h^U(0x32671))>>U(12)).astype(np.float64)+.5)*2.**-52
    b=((identity.mix(h^U(0x89239))>>U(12)).astype(np.float64)+.5)*2.**-52
    return torch.from_numpy((np.sqrt(-2*np.log(a))*np.cos(2*np.pi*b)).reshape((k,*s)))
@lru_cache(maxsize=128)
def constant_cuts(m):
    import math
    from diva.model import _inv_softplus
    return torch.tensor([_inv_softplus(-math.log1p(-.9)/d) for d in range(1,m)],dtype=torch.float64)
@lru_cache(maxsize=128)
def prior_log_mass(m):
    return log_width_mass(constant_cuts(m),-.7,1.)
def fast_cuts(self,m):
    assert self.rate_mu.device.type=='cpu' and self.rate_mu.dtype==torch.float64
    return constant_cuts(m)
def fast_costs(self,weighting='inclusion',q=None):
    q=self.laws() if q is None else q
    p=[inclusion(v) for v in q];k=[normal_kl(a,F.softplus(b)+FLOOR) for a,b in zip(self.mu,self.rho)];s=0*self.rate_mu.sum()
    for i,m in enumerate(self.widths):
        if m>1:s=s+(q[i]*(q[i].clamp_min(1e-300).log()-prior_log_mass(m))).sum()
    h=sum((k[2*i]*p[i]*(p[i-1][:,None] if i else 1)).sum()+(k[2*i+1]*p[i]).sum() for i in range(self.depth))+(k[-2]*p[-1][:,None]).sum()
    return s,k[-1].sum(),h

def install(mode):
    identity.noise=fast_noise if mode in ('noise','cache','reuse') else original_noise
    MultilayerDIVA.cuts=fast_cuts if mode in ('cache','reuse') else original_cuts
    multiclass.Model.costs=fast_costs if mode in ('cache','reuse') else original_costs

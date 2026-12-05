"""Experimental arbitrary-depth DIVA; CPU float64, independent prefix laws."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .model import _inv_softplus, log_width_mass, normal_kl
from .optimization import DualConstraint

FLOOR = 1e-5
DTYPE = torch.float64

def generator(seed):
    return torch.Generator().manual_seed(int(seed))

def inclusion(q):
    return q.flip(0).cumsum(0).flip(0)

class CoordinateAdam(torch.optim.Optimizer):
    """Adam with age per coordinate, including newly allocated coordinates."""
    def __init__(self, groups):
        super().__init__(groups, dict(lr=.001, betas=(.9, .999), eps=1e-8))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            b1, b2 = group['betas']
            for p in group['params']:
                if p.grad is None:
                    continue
                s = self.state[p]
                if not s:
                    s.update(step=torch.zeros_like(p, dtype=torch.long), exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
                s['step'].add_(1)
                s['exp_avg'].lerp_(p.grad, 1-b1)
                s['exp_avg_sq'].mul_(b2).addcmul_(p.grad, p.grad, value=1-b2)
                t = s['step'].to(p.dtype)
                c1, c2 = 1-t.new_tensor(b1).pow(t), 1-t.new_tensor(b2).pow(t)
                p.add_(-group['lr']*(s['exp_avg']/c1)/(s['exp_avg_sq'].sqrt()/c2.sqrt()+group['eps']))

class MultilayerDIVA(nn.Module):
    """Fixed depth, independently learned widths, physically resized tensors."""
    def __init__(self, input_dim, widths, seed=42, budget=32, policy='restore'):
        super().__init__()
        self.input_dim, self.widths, self.budget = input_dim, tuple(widths), budget
        self.depth, self.policy = len(self.widths), policy
        if input_dim < 1 or not self.depth or budget < 2 or any(not 1 <= w <= budget for w in self.widths) or policy not in ('restore', 'discard'):
            raise ValueError('invalid architecture')
        g = generator(seed)
        self.mu = nn.ParameterList([nn.Parameter(.25*torch.randn(s, generator=g, dtype=DTYPE)) for s in self.shapes(self.widths)[:-1]]+[nn.Parameter(torch.tensor(-.25, dtype=DTYPE))])
        self.rho = nn.ParameterList([nn.Parameter(torch.full_like(p, _inv_softplus(.1-FLOOR))) for p in self.mu])
        self.rate_mu = nn.Parameter(torch.full((self.depth,), -.6, dtype=DTYPE))
        self.rate_rho = nn.Parameter(torch.full((self.depth,), _inv_softplus(.7-FLOOR), dtype=DTYPE))
        self.retired = [(torch.empty(0, dtype=torch.long), torch.empty((0, 2), dtype=DTYPE)) for _ in self.mu]

    def shapes(self, widths):
        return [s for a,b in zip((self.input_dim,*widths[:-1]), widths) for s in ((a,b),(b,))]+[(widths[-1],),()]

    def cuts(self, m):
        return self.rate_mu.new_tensor([_inv_softplus(-math.log1p(-.9)/d) for d in range(1,m)])

    def laws(self):
        return [log_width_mass(self.cuts(m), self.rate_mu[i], F.softplus(self.rate_rho[i])+FLOOR).exp() if m>1 else (1+0*self.rate_mu[i]+0*self.rate_rho[i]).reshape(1) for i,m in enumerate(self.widths)]

    def costs(self, weighting='inclusion'):
        if weighting not in ('inclusion','unweighted'):
            raise ValueError('invalid weighting')
        q = self.laws(); p = [inclusion(v) for v in q]
        k = [normal_kl(a,F.softplus(b)+FLOOR) for a,b in zip(self.mu,self.rho)]
        structural = 0*self.rate_mu.sum()
        for i,m in enumerate(self.widths):
            if m>1:
                structural = structural+(q[i]*(q[i].clamp_min(1e-300).log()-log_width_mass(self.cuts(m),-.7,1.))).sum()
        if weighting=='unweighted':
            hidden = sum(v.sum() for v in k[:-1])
        else:
            hidden = sum((k[2*i]*p[i]*(p[i-1][:,None] if i else 1)).sum()+(k[2*i+1]*p[i]).sum() for i in range(self.depth))+(k[-2]*p[-1]).sum()
        return structural,k[-1],hidden

    def optimizer(self):
        return CoordinateAdam([dict(params=self.mu,lr=.035),dict(params=self.rho,lr=.0105),dict(params=[self.rate_mu,self.rate_rho],lr=.007)])

    def draws(self, seed, samples):
        g=generator(seed)
        return [a+(F.softplus(b)+FLOOR)*torch.randn((samples,*s),generator=g,dtype=DTYPE)[(slice(None),*tuple(slice(v) for v in a.shape))] for a,b,s in zip(self.mu,self.rho,self.shapes((self.budget,)*self.depth))]

    def sample(self, q, samples, seed):
        g=generator(seed)
        return torch.stack([torch.searchsorted(v.detach().cumsum(0),torch.rand(samples,generator=g,dtype=DTYPE)).clamp_max(len(v)-1)+1 for v in q],1)

    def logits(self, x, ds, weights):
        h=x[None].expand(len(ds),-1,-1)
        for i,m in enumerate(self.widths):
            h=(torch.bmm(h,weights[2*i])+weights[2*i+1][:,None,:]).relu()*(torch.arange(m)[None,None,:]<ds[:,i,None,None])
        return (h*weights[-2][:,None,:]).sum(-1)+weights[-1][:,None]

    def fit(self, x, y, seed, samples=24):
        if samples<2:
            raise ValueError('at least two independent samples required')
        q=self.laws(); ds=self.sample(q,samples,seed+13859)
        z=self.logits(x,ds,self.draws(seed,samples))
        loss=F.binary_cross_entropy_with_logits(z,y.expand_as(z),reduction='none').mean(1)
        lp=sum(v.clamp_min(1e-300).log()[ds[:,i]-1] for i,v in enumerate(q))
        d=loss.detach(); baseline=(d.sum()-d)/(samples-1)
        score=((d-baseline)*lp).mean()
        return loss.mean()+score-score.detach(),loss.mean()

    def tail(self,i,m):
        c=_inv_softplus(-math.log1p(-.9)/m)
        return float(torch.special.ndtr((self.rate_mu.new_tensor(c)-self.rate_mu[i])/(F.softplus(self.rate_rho[i])+FLOOR)).detach())

    def required(self,i):
        return next((m for m in range(1,self.budget+1) if self.tail(i,m)<=.01),self.budget)

    @torch.no_grad()
    def resize(self,opt,widths):
        widths=tuple(widths)
        if len(widths)!=self.depth or any(not 1<=v<=self.budget for v in widths):
            raise ValueError('invalid widths')
        if widths==self.widths:
            return opt
        def keys(s,g):
            if not s: return torch.zeros(1,dtype=torch.long)
            if len(s)==1: return torch.arange(s[0])
            return (torch.arange(s[0])[:,None]*g[1]+torch.arange(s[1])[None,:]).flatten()
        old=[list(self.mu),list(self.rho)]; new=[[],[]]; states=[]; archive=[]
        for j,(a,b,g) in enumerate(zip(self.shapes(self.widths),self.shapes(widths),self.shapes((self.budget,)*self.depth))):
            ok,nk=keys(a,g),keys(b,g); rk,rv=self.retired[j]
            vals=torch.stack([p[j].detach().flatten() for p in old],1)
            ak,av=torch.cat((ok,rk)),torch.cat((vals,rv)); order=ak.argsort(); ak,av=ak[order],av[order]
            active=av.new_tensor([0.,_inv_softplus(1-FLOOR)]).expand(len(nk),2).clone()
            idx=torch.searchsorted(ak,nk).clamp_max(len(ak)-1); found=ak[idx]==nk; active[found]=av[idx[found]]
            keep=~torch.isin(ak,nk); archive.append((ak[keep].clone(),av[keep].clone()) if self.policy=='restore' else (rk[:0].clone(),rv[:0].clone()))
            oi=torch.searchsorted(ok,nk).clamp_max(len(ok)-1); shared=ok[oi]==nk
            for i in range(2):
                p=old[i][j]; r=nn.Parameter(active[:,i].reshape(b).clone()); new[i].append(r); st={}
                for name,v in opt.state.get(p,{}).items():
                    z=torch.zeros(b,dtype=v.dtype); z.flatten()[shared]=v.flatten()[oi[shared]]; st[name]=z
                if st: states.append((r,st))
        self.mu,self.rho=map(nn.ParameterList,new); self.widths=widths; self.retired=archive
        no=self.optimizer()
        for p,st in states: no.state[p]=st
        for p in (self.rate_mu,self.rate_rho):
            if p in opt.state: no.state[p]={k:v.clone() for k,v in opt.state[p].items()}
        return no

    def memory(self,opt):
        def size(t): return t.numel()*t.element_size()
        return dict(parameters=sum(size(p) for p in self.parameters()),optimizer=sum(size(v) for st in opt.state.values() for v in st.values()),archive=sum(size(k)+size(v) for k,v in self.retired))


def update(model,opt,x,y,n,seed,dual,samples=24,weighting='inclusion'):
    opt.zero_grad(set_to_none=True)
    surrogate,fit=model.fit(x,y,seed,samples)
    objective=dual.multiplier*n*surrogate+sum(model.costs(weighting))
    if not torch.isfinite(objective): raise FloatingPointError('nonfinite objective')
    objective.backward()
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise FloatingPointError('nonfinite gradient')
    opt.step(); dual.observe_train_nll(float(fit.detach()))
    return float(fit.detach())

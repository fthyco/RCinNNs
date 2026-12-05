"""DIVA single-hidden-layer binary variational architecture.
Extracted from executed R2 source 1212c58648a5399544cd8c4a14be3d215a869600; only induced posterior.
"""
from __future__ import annotations
import copy
import math
from dataclasses import dataclass, replace
from math import exp, expm1, isfinite, log, log1p
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F

@dataclass(frozen=True)
class WidthConfig:
    input_dim: int = 1
    max_width: int = 5
    quantile: float = 0.90
    prior_rate_mu: float = -0.7
    prior_rate_std: float = 1.0
    prior_weight_std: float = 1.0
    initial_rate_mu: float = -0.6
    initial_rate_std: float = 0.7
    quadrature_points: int = 8
    weight_samples: int = 3

    def validate(self) -> None:
        if type(self.input_dim) is not int or self.input_dim < 1:
            raise ValueError("input_dim must be positive integer")
        if type(self.max_width) is not int or not 2 <= self.max_width <= 64:
            raise ValueError("max_width must be integer between 2 and 64")
        if not isfinite(self.quantile) or not 0 < self.quantile < 1:
            raise ValueError("quantile must be in (0,1)")
        if type(self.quadrature_points) is not int or self.quadrature_points < 2:
            raise ValueError("quadrature_points must be >=2")
        if type(self.weight_samples) is not int or self.weight_samples < 1:
            raise ValueError("weight_samples must be >=1")
        if not all(isfinite(v) for v in (self.prior_rate_mu, self.prior_rate_std,
                          self.prior_weight_std, self.initial_rate_mu,
                          self.initial_rate_std)):
            raise ValueError("Gaussian settings must be finite")
        if min(self.prior_rate_std, self.prior_weight_std, self.initial_rate_std) <= 0:
            raise ValueError("prior and initial standard deviations must be positive")


def _inv_softplus(y: float) -> float:
    if y <= 0 or not isfinite(y):
        raise ValueError("positive finite softplus inverse input required")
    return y + log1p(-exp(-y)) if y > 20 else log(expm1(y))


def _raw_scale(std: float, floor: float) -> float:
    if not isfinite(std) or std <= floor:
        raise ValueError("std must exceed positivity floor")
    return _inv_softplus(std - floor)


def normal_kl(mu: torch.Tensor, std: torch.Tensor,
              prior_mu: float = 0.0, prior_std: float = 1.0) -> torch.Tensor:
    """Elementwise KL[N(mu,std^2)||N(prior_mu,prior_std^2)]."""
    if prior_std <= 0 or not isfinite(prior_std):
        raise ValueError("prior_std must be positive finite")
    if not torch.isfinite(mu).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("q Gaussian tensors must be finite with positive std")
    ratio = std / prior_std
    return 0.5 * (ratio.square() + ((mu - prior_mu) / prior_std).square()
                  - 1.0 - 2.0 * torch.log(ratio))

def log_width_mass(cuts, mu, sigma):
    """Log interval masses of a Gaussian on the reference's decreasing cutpoints."""
    z = (cuts - mu) / sigma
    hi, lo = z[:-1], z[1:]
    # Subtract smaller CDF values on the left or survival values on the right.
    # Select arguments before the subtraction so unused rounded tails cannot leak NaNs.
    right_tail = lo > 0
    large = torch.special.log_ndtr(torch.where(right_tail, -lo, hi))
    small = torch.special.log_ndtr(torch.where(right_tail, -hi, lo))
    middle = large + torch.log(-torch.expm1(small - large))
    return torch.cat((torch.special.log_ndtr(-z[:1]), middle, torch.special.log_ndtr(z[-1:])))

DEFAULT_INITIAL_CAPACITY=16
DEFAULT_RESOURCE_BUDGET=128
# Engineering allocation quantile (different from the rate-to-D quantile).
DEFAULT_ALLOCATION_QUANTILE=.99


def _seed(seed, salt):
    return (int(seed) ^ int(salt)) % (2**63-1)

def _slot_tensors(model):
    mu=torch.stack(tuple(model.neuron_mu),0)
    raw=torch.stack(tuple(model.neuron_raw_std),0)
    return mu,F.softplus(raw)+model.scale_floor


class DIVAPosterior(nn.Module):
    """Physically allocated prefix with a Gaussian-induced width law."""
    def __init__(self, native, *, ids=None, row_data=None, noise_capacity=128):
        super().__init__()
        k=native.config.max_width
        self.config=copy.deepcopy(native.config)
        self.family="induced"
        self.gain_mode="none"
        self.noise_capacity=noise_capacity
        if ids is None: ids=tuple(range(k))
        ids=tuple(ids)
        if ids!=tuple(range(len(ids))) or not 1<=len(ids)<=k<=noise_capacity:
            raise ValueError("invalid physical prefix")
        self.slot_ids=ids
        self.scale_floor=native.weights.SCALE_FLOOR
        if row_data is None:
            row_data={j:(native.weights.neuron_mu[j],native.weights.neuron_raw_std[j]) for j in ids}
        self.neuron_mu=nn.ParameterList([nn.Parameter(row_data[j][0].detach().clone()) for j in ids])
        self.neuron_raw_std=nn.ParameterList([nn.Parameter(row_data[j][1].detach().clone()) for j in ids])
        self.output_mu=nn.Parameter(native.weights.output_mu.detach().clone())
        self.output_raw_std=nn.Parameter(native.weights.output_raw_std.detach().clone())
        self.register_buffer("widths",native.widths.detach().clone())
        self.register_buffer("log_prior",native.log_prior.detach().clone())
        self.register_buffer("cuts",native.cuts.detach().clone())
        self.rate_mu=nn.Parameter(native.rate_mu.detach().clone())
        self.rate_raw_std=nn.Parameter(native.rate_raw_std.detach().clone())

    def q_width(self):
        std=F.softplus(self.rate_raw_std)+self.scale_floor
        return log_width_mass(self.cuts,self.rate_mu,std).exp()

    def structural_parameters(self):
        return [self.rate_mu,self.rate_raw_std]

    def named_bayesian_parameters(self):
        names={f"neuron_mu:{j}":p for j,p in zip(self.slot_ids,self.neuron_mu)}
        names.update({f"neuron_raw_std:{j}":p for j,p in zip(self.slot_ids,self.neuron_raw_std)})
        for key in ("output_mu","output_raw_std","rate_mu","rate_raw_std"):
            names[key]=getattr(self,key)
        return names

    def optimizer(self):
        groups=[
            {"params":[*self.neuron_mu,self.output_mu],"lr":.035},
            {"params":[*self.neuron_raw_std,self.output_raw_std],"lr":.0105},
            {"params":self.structural_parameters(),"lr":.007},
        ]
        return torch.optim.Adam(groups,foreach=False)

    def _prefix_logits(self, contributions, bias):
        # contributions [draws,batch,m] with sorted canonical slot IDs.
        # Padding with one zero prefix preserves D=1 when slot 0 is pruned.
        cumulative=contributions.cumsum(-1)
        cumulative=torch.cat((torch.zeros_like(cumulative[...,:1]),cumulative),dim=-1)
        ids=torch.tensor(self.slot_ids,dtype=self.widths.dtype,device=self.widths.device)
        counts=torch.searchsorted(ids,self.widths,right=False)
        return cumulative.index_select(-1,counts)+bias[...,None]

    def _posterior_samples(self,*,samples,seed):
        g=torch.Generator(device="cpu").manual_seed(seed)
        dim=self.config.input_dim+2
        noise=torch.randn((samples,self.noise_capacity,dim),
                          generator=g,dtype=torch.float64)
        bias_noise=torch.randn(samples,dtype=torch.float64,
                               generator=torch.Generator().manual_seed(_seed(seed,0x5A17)))
        ids=torch.tensor(self.slot_ids,dtype=torch.long)
        mu=torch.stack(tuple(self.neuron_mu),0)
        std=F.softplus(torch.stack(tuple(self.neuron_raw_std),0))+self.scale_floor
        w=mu[None,:,:]+std[None,:,:]*noise.index_select(1,ids)
        bias=self.output_mu+self.output_std()*bias_noise
        return w,bias

    def local_contributions(self,x,*,seed):
        mu=torch.stack(tuple(self.neuron_mu),0)
        std=F.softplus(torch.stack(tuple(self.neuron_raw_std),0))+self.scale_floor
        samples=self.config.weight_samples
        mean=x@mu[:,:-2].T+mu[:,-2]
        variance=x.square()@std[:,:-2].square().T+std[:,-2].square()
        ids=torch.tensor(self.slot_ids,dtype=torch.long)
        g=torch.Generator().manual_seed(seed)
        aff=torch.randn((samples,len(x),self.noise_capacity),
                        generator=g,dtype=x.dtype).index_select(-1,ids)
        out=torch.randn((samples,len(x),self.noise_capacity),
                        generator=g,dtype=x.dtype).index_select(-1,ids)
        bias_noise=torch.randn((samples,len(x)),dtype=x.dtype,
                               generator=torch.Generator().manual_seed(_seed(seed,0xA129)))
        unit=(mean+variance.sqrt()*aff).relu()*(mu[:,-1]+std[:,-1]*out)
        return unit,self.output_mu+self.output_std()*bias_noise

    def output_std(self):
        return F.softplus(self.output_raw_std)+self.scale_floor

    def predictive(self,x,*,seed=1003,samples=64):
        w,bias=self._posterior_samples(samples=samples,seed=seed)
        dim=self.config.input_dim
        hidden=(torch.einsum("ni,ski->snk",x,w[:,:,:dim])+
                w[:,None,:,dim]).relu()
        contributions=hidden*w[:,None,:,dim+1]
        logits=self._prefix_logits(contributions,bias[:,None])
        return logits.sigmoid().mean(0)@self.q_width()

    def neuron_inclusion_probabilities(self, q=None):
        """P(D >= j+1) for each allocated zero-based slot j.

        The final width cell represents the entire upper tail. Its mass
        therefore contributes to every allocated row that belongs to it.
        Keep this computation differentiable with respect to the width law.
        """
        if q is None:
            q=self.q_width()
        inclusion=torch.flip(torch.cumsum(torch.flip(q,(0,)),0),(0,))
        idx=torch.tensor(self.slot_ids,dtype=torch.long,device=q.device)
        return inclusion.index_select(0,idx)

    def hidden_row_kl(self):
        """Unweighted per-row KL for physically allocated hidden neurons."""
        mu,std=_slot_tensors(self)
        return normal_kl(mu,std,prior_std=self.config.prior_weight_std).sum(-1)

    def parameter_kl_components(self, *, weighting="inclusion"):
        if weighting not in ("inclusion", "unweighted"):
            raise ValueError("unknown hidden KL weighting")
        q=self.q_width()
        logq=q.clamp_min(1e-300).log()
        width_kl=(q*(logq-self.log_prior)).sum()
        output_kl=normal_kl(
            self.output_mu,self.output_std(),
            prior_std=self.config.prior_weight_std)
        per=self.hidden_row_kl()
        neuron_kl=((self.neuron_inclusion_probabilities(q)*per).sum()
                   if weighting=="inclusion" else per.sum())
        return width_kl,output_kl,neuron_kl


def _copy_adam_state(state, *, row=None):
    if not state:
        return {}
    out={}
    for name,value in state.items():
        if not torch.is_tensor(value):
            out[name]=copy.deepcopy(value)
        elif row is not None and name in ("exp_avg","exp_avg_sq","max_exp_avg_sq"):
            out[name]=value[row].detach().clone()
        else:
            out[name]=value.detach().clone()
    return out

class PhysicalSession:
    def __init__(self,model,optimizer,*,limit=None,pruned=(),archive=None):
        self.model,self.optimizer=model,optimizer
        self.k=model.config.max_width
        self.limit=self.k if limit is None else limit
        self.pruned=set(pruned)
        self.archive=copy.deepcopy(archive or {})
        self.history=[]
        self._validate()

    def _validate(self):
        ids=self.model.slot_ids
        if (type(self.limit) is not int or not 1<=self.limit<=self.k or
            any(j>=self.limit or j in self.pruned for j in ids) or
            any(type(j) is not int or j<0 or j>=self.k for j in self.pruned) or
            set(ids)&set(self.archive) or set(self.pruned)&set(self.archive) or
            any(j<0 or j>=self.k for j in self.archive)):
            raise ValueError("inconsistent physical session and canonical slot map")
        if not ids or not all(id in self.model.slot_ids for id in ids):
            raise ValueError("physical neuron shape invalid")
        live_params=set(self.model.parameters())
        if set(p for g in self.optimizer.param_groups for p in g["params"]) != live_params:
            raise ValueError("optimizer points to stale or extraneous parameters")
        for p,state in self.optimizer.state.items():
            if p not in live_params:
                raise ValueError("orphan Adam parameter state")
            for name in ("exp_avg","exp_avg_sq","max_exp_avg_sq"):
                if name in state and state[name].shape!=p.shape:
                    raise ValueError("incorrect Adam moment shape")
        if any(j in self.pruned for j in ids):
            raise ValueError("pruned slot still physical")

    def clone(self):
        m=copy.deepcopy(self.model)
        o=m.optimizer()
        old=self.model.named_bayesian_parameters()
        new=m.named_bayesian_parameters()
        for name,p in new.items():
            state=_copy_adam_state(self.optimizer.state.get(old[name],{}))
            if state:o.state[p]=state
        return PhysicalSession(m,o,limit=self.limit,
                               pruned=self.pruned,archive=self.archive)

def _unbounded_partition(config, K):
    """Prior p(D) for d=1,...,K-1 and an aggregated event D>=K."""
    if type(K) is not int or K<2:
        raise ValueError("physical support must have at least two slots")
    cuts=torch.tensor([_inv_softplus(-math.log1p(-config.quantile)/d)
                       for d in range(1,K)],dtype=torch.float64)
    return (torch.arange(1,K+1,dtype=torch.float64),cuts,
            log_width_mass(cuts,config.prior_rate_mu,config.prior_rate_std))


def _proxy(old,K):
    cfg=replace(old.config,max_width=K)
    widths,cuts,prior=_unbounded_partition(cfg,K)
    return SimpleNamespace(config=cfg,
        weights=SimpleNamespace(SCALE_FLOOR=old.scale_floor,output_mu=old.output_mu,output_raw_std=old.output_raw_std),
        widths=widths,cuts=cuts,log_prior=prior,
        rate_mu=old.rate_mu,rate_raw_std=old.rate_raw_std)

def _copy_state(old_session,new_model):
    old=old_session.model;oldopt=old_session.optimizer
    result=new_model.optimizer()
    names_old=old.named_bayesian_parameters()
    for name,p in new_model.named_bayesian_parameters().items():
        if name in names_old:
            state=_copy_adam_state(oldopt.state.get(names_old[name],{}))
            if state:result.state[p]=state
    PhysicalSession(new_model,result,limit=new_model.config.max_width)
    return result

class DIVASession:
    def __init__(self,session,*,resource_budget=128,allocation_quantile=.99):
        self.session=session
        self.resource_budget=resource_budget
        self.allocation_quantile=allocation_quantile
        self.events=[]

    def clone(self):
        """Completely independent physical network, optimizer and event log."""
        copy_session=DIVASession(
            self.session.clone(),resource_budget=self.resource_budget,
            allocation_quantile=self.allocation_quantile)
        copy_session.events=copy.deepcopy(self.events)
        return copy_session

    @property
    def model(self):
        return self.session.model

    @property
    def optimizer(self):
        return self.session.optimizer

def make(input_dim,seed,budget):
    if type(budget) is not int or budget<16:raise ValueError("budget below initial width")
    cfg=WidthConfig(input_dim=input_dim,max_width=16,prior_weight_std=1.)
    cfg.validate()
    floor=1e-5;shape=(16,input_dim+2)
    weights=SimpleNamespace(SCALE_FLOOR=floor,
        neuron_mu=.25*torch.randn(shape,dtype=torch.float64,generator=torch.Generator().manual_seed(seed)),
        neuron_raw_std=torch.full(shape,_raw_scale(.1,floor),dtype=torch.float64),
        output_mu=torch.tensor(-.25,dtype=torch.float64),
        output_raw_std=torch.tensor(_raw_scale(.1,floor),dtype=torch.float64))
    widths,cuts,prior=_unbounded_partition(cfg,16)
    native=SimpleNamespace(config=cfg,weights=weights,widths=widths,cuts=cuts,log_prior=prior,
        rate_mu=widths.new_tensor(cfg.initial_rate_mu),
        rate_raw_std=widths.new_tensor(_raw_scale(cfg.initial_rate_std,floor)))
    model=DIVAPosterior(native,noise_capacity=budget)
    return DIVASession(PhysicalSession(model,model.optimizer()),resource_budget=budget)

def generator(seed):
    return torch.Generator(device="cpu").manual_seed(int(seed))

@torch.no_grad()
def required_width(model, rho=.99, budget=64):
    """Exact induced law: D=ceil(c/softplus(eta)); use monotone survival.
    Return the smallest m <= budget with P(D<=m)>=rho, plus pressure.
    No need to construct a large reference partition.
    """
    if model.family != "induced" or not 0<rho<1 or budget<2:
        raise ValueError("direct allocation supports the induced posterior only")
    c = -math.log1p(-model.config.quantile)
    sd = F.softplus(model.rate_raw_std) + model.scale_floor
    def tail(d):
        x=c/d
        cut=x+math.log(-math.expm1(-x)) if x>20 else math.log(math.expm1(x))
        return float(torch.special.ndtr((model.rate_mu.new_tensor(cut)-model.rate_mu)/sd))
    if tail(budget)>1-rho:
        return budget, True
    lo,hi=1,budget
    while lo<hi:
        mid=(lo+hi)//2
        if tail(mid)<=1-rho: hi=mid
        else: lo=mid+1
    return lo, lo>=budget

class DirectAllocator:
    """Coarsen/refine induced partition while retaining canonical row identities.
    Retired row values are stored on CPU outside active optimizer. Reinstated
    rows start fresh Adam state, matching legacy physical reactivation policy.
    No categorical tail coarsening is claimed.
    """
    def __init__(self):
        self.retired={}
    @torch.no_grad()
    def allocate(self,s):
        old_s=s.session; old=s.model
        if old.family!="induced" or old_s.pruned:
            raise ValueError("DIVA requires induced unpruned prefix")
        m,pressure=required_width(old,s.allocation_quantile,s.resource_budget)
        K=min(s.resource_budget,max(2,m+1))
        if K==old_s.k and m==old_s.limit:
            return dict(kind="unchanged",pressure=pressure,old_K=K,new_K=K,old_m=m,new_m=m)
        values=dict(self.retired)
        values.update(old_s.archive)
        values.update({j:(a.detach().clone(),b.detach().clone()) for j,a,b in
                       zip(old.slot_ids,old.neuron_mu,old.neuron_raw_std)})
        raw=_raw_scale(old.config.prior_weight_std,old.scale_floor)
        def birth():
            return (torch.zeros(old.config.input_dim+2,dtype=torch.float64),
                    torch.full((old.config.input_dim+2,),raw,dtype=torch.float64))
        for j in range(K):
            if j not in values: values[j]=birth()
        ids=tuple(range(m))
        new=DIVAPosterior(_proxy(old,K),ids=ids,
             row_data={j:values[j] for j in ids},noise_capacity=old.noise_capacity)
        opt=_copy_state(old_s,new)
        new_s=PhysicalSession(new,opt,limit=m,archive={j:values[j] for j in range(m,K)})
        self.retired={j:v for j,v in values.items() if j>=K}
        q0,q1=old.q_width(),new.q_width()
        common=min(K,old_s.k)-1
        for a,b in ((q0,q1),(old.log_prior.exp(),new.log_prior.exp())):
            torch.testing.assert_close(a[:common],b[:common],atol=3e-12,rtol=0)
            torch.testing.assert_close(a[common:].sum(),b[common:].sum(),atol=3e-12,rtol=0)
        kl0=float(old.parameter_kl_components()[0])
        kl1=float(new.parameter_kl_components()[0])
        if (K>old_s.k and kl1<kl0-2e-10) or (K<old_s.k and kl1>kl0+2e-10):
            raise AssertionError("width KL violates partition monotonicity")
        oldnames=old.named_bayesian_parameters();newnames=new.named_bayesian_parameters()
        for name in oldnames.keys() & newnames.keys():
            torch.testing.assert_close(oldnames[name],newnames[name],atol=0,rtol=0)
            a=old_s.optimizer.state.get(oldnames[name],{})
            b=opt.state.get(newnames[name],{})
            if a.keys()!=b.keys():raise AssertionError("Adam state keys changed")
            for key in a:
                if torch.is_tensor(a[key]):torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
                elif a[key]!=b[key]:raise AssertionError("Adam state changed")
        s.session=new_s
        row=dict(kind="direct_resize",old_K=old_s.k,new_K=K,old_m=len(old.slot_ids),
                 new_m=m,pressure=pressure,width_kl_before=kl0,width_kl_after=kl1,
                 retired_rows=len(self.retired))
        s.events.append(row)
        return row


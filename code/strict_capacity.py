"""Equal-risk capacity floor. Enforce at optimizer and proposal boundaries."""
import math
import torch
from torch.nn import functional as F
from adaptive_capacity import Model as Base
from diva.multilayer import FLOOR
from diva.model import _inv_softplus
from risk_repair import repair, RepresentationInfeasible
EPS=.01
class Model(Base):
    def __init__(self,*a,**k):
        super().__init__(*a,**k)
        self.delta=-math.expm1(math.log1p(-EPS)/self.depth)
        self.z=float(torch.special.ndtri(torch.tensor(self.delta,dtype=torch.float64)))
        self.cuts_cache=[_inv_softplus(-math.log1p(-.9)/w) for w in range(1,self.budget+1)]
    @torch.no_grad()
    def required_all(self):
        mu=self.rate_mu.tolist(); sig=(F.softplus(self.rate_rho)+FLOOR).tolist(); out=[]
        for a,b in zip(mu,sig):
            x=a+b*self.z
            lo,hi=1,self.budget
            while lo<hi:
                mid=(lo+hi)//2
                if self.cuts_cache[mid-1]<=x:hi=mid
                else:lo=mid+1
            out.append(lo)
        return tuple(out)
    def required(self,i):return self.required_all()[i]
    @torch.no_grad()
    def risk(self):
        mu=self.rate_mu.tolist();sig=(F.softplus(self.rate_rho)+FLOOR).tolist()
        tails=[.5*math.erfc((a-self.cuts_cache[w-1])/(b*math.sqrt(2))) for a,b,w in zip(mu,sig,self.widths)]
        return 1-math.prod(1-r for r in tails)
    def safe_target(self,target):
        result=repair(self.rate_mu.tolist(),(F.softplus(self.rate_rho)+FLOOR).tolist(),self.cuts_cache,target)
        if result.status=='infeasible':
            raise RepresentationInfeasible(f"step={getattr(self,'risk_step',0)} seed={getattr(self,'risk_seed',None)} initial={target} cap_risk={result.cap_risk:.17g}")
        if result.status=='repaired':
            self.risk_repairs=getattr(self,'risk_repairs',[])+[dict(step=getattr(self,'risk_step',0),old=tuple(target),new=result.widths,risk_before=result.initial_risk,risk_after=result.risk)]
        return result.widths
    def enforce(self,opt):
        req=self.required_all();target=tuple(max(a,b) for a,b in zip(self.widths,req));return self.resize(opt,self.safe_target(target))

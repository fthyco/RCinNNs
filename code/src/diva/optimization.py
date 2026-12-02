"""DIVA constrained optimization with fixed uniform minibatches."""
import math
import torch
import torch.nn.functional as F

TARGET_NLL=0.15
DUAL_LR=0.07
EMA_DECAY=0.90
DUAL_MIN=1.0
DUAL_MAX=100.0
ADAPT_INTERVAL=20
CHECK_INTERVAL=40
RESOURCE_BUDGET=64
ALLOCATION_QUANTILE=0.99

class DualConstraint:
    """Scalar projected dual ascent with train-only predictive NLL EMA."""

    def __init__(self,*,target=TARGET_NLL,lr=DUAL_LR,decay=EMA_DECAY,
                 minimum=DUAL_MIN,maximum=DUAL_MAX):
        if not all(math.isfinite(z) for z in (target,lr,decay,minimum,maximum)):
            raise ValueError("dual values must be finite")
        if not (0<target<math.log(2) and 0<lr<=1 and 0<=decay<1
                and 0<minimum<=1<=maximum):
            raise ValueError("invalid fixed dual controller")
        self.target,self.lr,self.decay=target,lr,decay
        self.minimum,self.maximum=minimum,maximum
        self.log_lambda=0.0
        self.ema=None
        self.updates=0

    @property
    def multiplier(self):
        return math.exp(self.log_lambda)

    def observe_train_nll(self,nll):
        """Only TRAIN scalar accepted. No validation object/labels accessible."""
        v=float(nll)
        if not (math.isfinite(v) and v>=0):
            raise FloatingPointError("invalid expected TRAIN NLL for dual")
        self.ema=(v if self.ema is None else
                  self.decay*self.ema+(1-self.decay)*v)
        self.log_lambda=min(math.log(self.maximum),
                            max(math.log(self.minimum),
                                self.log_lambda+self.lr*(self.ema-self.target)))
        self.updates+=1
        return self.multiplier

def expected_loss(s,x,y,seed):
    u,b=s.model.local_contributions(x,seed=seed)
    z=s.model._prefix_logits(u,b)
    ce=F.binary_cross_entropy_with_logits(z,y[None,:,None].expand_as(z),reduction="none")
    return ce.mean((0,1))@s.model.q_width()

def objective(s,x,y,n,seed,lam,*,kl_weighting="inclusion"):
    fit=expected_loss(s,x,y,seed)
    return lam*n*fit+sum(s.model.parameter_kl_components(weighting=kl_weighting)),fit

def update(s,x,y,n,seed,dual,*,kl_weighting="inclusion"):
    s.optimizer.zero_grad(set_to_none=True)
    lam=dual.multiplier
    obj,fit=objective(s,x,y,n,seed,lam,kl_weighting=kl_weighting)
    if not torch.isfinite(obj):raise FloatingPointError("nonfinite objective")
    obj.backward()
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in s.model.parameters()):
        raise FloatingPointError("nonfinite or missing gradient")
    s.optimizer.step()
    dual.observe_train_nll(float(fit.detach()))
    return float(fit.detach()),lam


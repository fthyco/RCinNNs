"""Shared nested draws; pathwise and score gradients use different sample counts."""
import torch
from torch.nn import functional as F

def components(m,x,y,seed,S_w,S_d,loss_fn):
    S=max(S_w,S_d);q=m.laws();ds=m.sample(q,S,seed+13859);w=m.draws(seed,S)
    a=loss_fn(m.logits(x,ds[:S_w],[v[:S_w] for v in w]),y).mean(1)
    d=a.detach()[:S_d]
    if S_d>S_w:
        with torch.no_grad():
            e=loss_fn(m.logits(x,ds[S_w:],[v[S_w:].detach() for v in w]),y).mean(1)
        d=torch.cat((d,e))
    b=(d.sum()-d)/(S_d-1)
    score=sum(((d-b)*v.clamp_min(1e-300).log()[ds[:S_d,j]-1]).mean() for j,v in enumerate(q))
    return a.mean(),score

def install(g,S_w,S_d,binary):
    counters=dict(forward_draws=0,pathwise_draws=0,score_draws=0,aux_draws=0,main_backward_proxy=0,aux_backward_proxy=0)
    loss_fn=(lambda z,y:F.binary_cross_entropy_with_logits(z,y.expand_as(z),reduction='none')) if binary else g.losses
    def step(m,opt,dual,x,y,n,seed,t):
        opt.zero_grad(set_to_none=True)
        fit,sur=components(m,x,y,seed,S_w,S_d,loss_fn)
        obj=dual.multiplier*n*(fit+sur-sur.detach())+sum(m.costs());aux=0
        if dual.ema is None or dual.ema>dual.target:
            d2=torch.tensor(m.widths,dtype=torch.long).expand(4,-1);z2=m.logits(x,d2,m.draws(seed+981231,4));a=loss_fn(z2,y).mean();obj=obj+dual.multiplier*n*.1*(a-a.detach());aux=4
        obj.backward()
        if not torch.isfinite(obj) or any(p.grad is None or not torch.isfinite(p.grad).all() for p in m.parameters()):raise FloatingPointError('nonfinite')
        opt.step();dual.observe_train_nll(float(fit.detach()));w=m.widths
        unit=len(x)*((2 if binary else m.input_dim)*w[0]+sum(a*b for a,b in zip(w,w[1:]))+(1 if binary else m.output_dim)*w[-1])
        counters['forward_draws']+=max(S_w,S_d);counters['pathwise_draws']+=S_w;counters['score_draws']+=S_d;counters['aux_draws']+=aux;counters['main_backward_proxy']+=unit*S_w;counters['aux_backward_proxy']+=unit*aux
        return unit*(max(S_w,S_d)+aux)
    g.ablated_step=step;return counters

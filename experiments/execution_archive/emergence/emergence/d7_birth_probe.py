"""Development-only D7 capacity frontier and controlled newborn exposure.
No held-out test scoring, no adaptive-law or risk claim from fixed-width probes.
"""
import argparse,copy,json,time
from pathlib import Path
from d7_development import Packed,evaluate,data,D,torch,F,DualConstraint
from d7_attention_development import Attention
from diva.model import normal_kl,_inv_softplus
from diva.multilayer import FLOOR
from coordinate_identity import keys,noise
FAMILIES=("CNN","Attention")
WIDTHS=(1,2,4)
ANCHOR_STEPS=800
WINDOW=400
TARGET=.15
torch.set_num_threads(1)
def write(p,r):
    p.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
def cost(m):
    return sum(normal_kl(a,F.softplus(b)+FLOOR).sum() for a,b in zip(m.mu,m.rho))
def fixed_laws(m):
    return [torch.nn.functional.one_hot(torch.tensor(w-1),w).to(dtype=D) for w in m.widths]
@torch.no_grad()
def score(m,opt,dual,tr,va,seed,t,label):
    # Deterministic realized architecture; use the same D7 marginal/conditional evaluator.
    assert "laws" not in m.__dict__
    m.laws=lambda:fixed_laws(m)
    try:
        train=evaluate(m,tr,555+seed,128)
        val=evaluate(m,va,919191+seed,128)
    finally:
        del m.laws
    return dict(label=label,step=t,widths=list(m.widths),train=train,validation=val,
                parameter_kl=float(cost(m)),allocated_parameters=sum(p.numel() for p in m.mu),
                multiplier=dual.multiplier,ema=dual.ema,
                train_feasible=train["conditional_nll"]<=TARGET,val_ceiling=val["nll"]<=TARGET+.015)
def make(family,width,seed):
    m=Packed(seed,2,2,32) if family=="CNN" else Attention(seed,1,2,16)
    opt=m.optimizer()
    opt=m.resize(opt,(width,)*m.depth)
    # All fixed-width references start with the same coordinate-indexed initialization,
    # irrespective of whether that coordinate existed in the prototype's width-2 constructor.
    with torch.no_grad():
        for j,(a,b) in enumerate(zip(m.mu,m.rho)):
            if j<len(m.mu)-1:a.copy_(.25*noise(seed+910000,j,tuple(a.shape),1)[0])
            else:a.fill_(-.25)
            b.fill_(_inv_softplus(.1-FLOOR))
        m.retired=[(torch.empty(0,dtype=torch.long),torch.empty((0,2),dtype=D)) for _ in m.mu]
    return m,m.optimizer(),DualConstraint(target=TARGET)
def step(m,opt,dual,tr,seed,t):
    x,y=tr;n=len(y)
    ids=torch.randperm(n,generator=torch.Generator().manual_seed(seed+300000+t))[:32]
    xx,yy=x[ids],y[ids]
    ds=torch.tensor(m.widths,dtype=torch.long).expand(8,-1)
    opt.zero_grad(set_to_none=True)
    z=m.logits(xx,ds,m.draws(8000000+seed+t,8))
    fit=F.binary_cross_entropy_with_logits(z,yy.expand_as(z))
    # Fixed structure: the latent KL is deliberately absent; all realized weights count once.
    obj=dual.multiplier*n*fit+cost(m)
    obj.backward()
    assert torch.isfinite(obj) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in list(m.mu)+list(m.rho))
    opt.step();dual.observe_train_nll(float(fit.detach()))
def grow(state,prior,seed,tr):
    m,opt,dual=copy.deepcopy(state)
    assert {id(p) for g in opt.param_groups for p in g["params"]}=={id(p) for p in m.parameters()}
    assert not any(len(k) for k,v in m.retired)
    old=m.widths
    new=tuple(2*w for w in old)
    old_keys=[keys(s) for s in m.shapes(old)]
    ds=torch.tensor(old).expand(8,-1)
    with torch.no_grad():
        prefix=m.logits(tr[0][:8],ds,m.draws(seed+99,8))
        opt=m.resize(opt,new)
        fresh=[]
        for j,s in enumerate(m.shapes(new)):
            mask=~torch.isin(keys(s),old_keys[j])
            fresh.append(mask.reshape(s))
            a,b=m.mu[j],m.rho[j]
            assert torch.all(a[mask.reshape(s)]==0)
            torch.testing.assert_close((F.softplus(b)+FLOOR)[mask.reshape(s)],torch.full_like(a[mask.reshape(s)],.1))
            if prior:b[mask.reshape(s)]=_inv_softplus(1.-FLOOR)
        z=m.logits(tr[0][:8],ds,m.draws(seed+99,8))
        torch.testing.assert_close(prefix,z,atol=1e-11,rtol=0)
        n=sum(int(v.sum()) for v in fresh)
        k=sum(float(normal_kl(a,F.softplus(b)+FLOOR)[v].sum()) for a,b,v in zip(m.mu,m.rho,fresh))
        expected=0. if prior else n*.5*(.01-1.-2*__import__("math").log(.1))
        assert abs(k-expected)<1e-9
    return (m,opt,dual),dict(new_coordinates=n,initial_new_kl=k,old_widths=list(old),new_widths=list(new),prefix_error=float((prefix-z).abs().max()))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family",choices=FAMILIES,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    (tr,va),meta=data()
    assert meta["block"]==0 and meta["seed"]==61060000
    seed=meta["seed"];anchor_width=2 if a.family=="CNN" else 1
    result=dict(protocol="D7-birth-probe-v1",family=a.family,block=0,split=meta["split"],seed=seed,
                hashes={k:meta["hashes"][k] for k in ("train_sha256","validation_sha256")},
                test_scored=False,anchor_steps=ANCHOR_STEPS,window=WINDOW,
                fixed={},candidates={},notes="Fixed-width diagnostic only. Same Gaussian priors, native weight KL, dual target, batches and coordinate noise. No learned structural law or risk claim. Candidate continuation is not the original adaptive admission rule.")
    start=time.perf_counter()
    for w in WIDTHS:
        state=make(a.family,w,seed);m,opt,dual=state
        trace=[]
        for t in range(1,ANCHOR_STEPS+WINDOW+1):
            step(m,opt,dual,tr,seed,t)
            if t in (400,800,1200):
                trace.append(score(m,opt,dual,tr,va,seed,t,"fixed"))
                print(a.family,"fixed",w,json.dumps(trace[-1],allow_nan=False),flush=True)
            if w==anchor_width and t==ANCHOR_STEPS:
                anchor=copy.deepcopy(state)
        result["fixed"][str(w)]=trace
        write(a.out/"partial.json",result)
    # Compare immediate proposals and equal 400-update continuation of the very same anchor.
    # No extra learning of candidate is credited for free: fixed anchor also continues 400 steps.
    for label,prior in (("birth01",False),("birth_prior",True)):
        state,check=grow(anchor,prior,seed,tr);m,opt,dual=state
        trace=[score(m,opt,dual,tr,va,seed,ANCHOR_STEPS,label)]
        for t in range(ANCHOR_STEPS+1,ANCHOR_STEPS+WINDOW+1):
            step(m,opt,dual,tr,seed,t)
            if t in (900,1000,1200):
                trace.append(score(m,opt,dual,tr,va,seed,t,label))
        result["candidates"][label]=dict(birth=check,trace=trace)
        print(a.family,label,json.dumps(result["candidates"][label],allow_nan=False),flush=True)
        write(a.out/"partial.json",result)
    result.update(status="complete",wall_seconds=time.perf_counter()-start)
    write(a.out/"result.json",result);(a.out/"partial.json").unlink()
if __name__=="__main__":main()

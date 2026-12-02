"""P0.2/P1.1 independent same-family witness and projected-dual reference.
No frozen source edits, no normalized proposal scoring; not Stable DIVA.
"""
import sys,math,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'representational_complexity'))
import corrective as c
import torch
from torch.nn import functional as F
from diva.model import _inv_softplus
from diva.multilayer import FLOOR, generator, inclusion

def load_model(ck,a):
    m=c.c.RefModel(a.seed,2,96);m.mode='scheduled';m.resize(m.optimizer(),tuple(ck['widths']));m.load_state_dict(ck['model']);m.retired=ck['archive'];return m

def witness(ck,a):
    # Distribute the constructive spline scale across four affine layers.
    m=c.c.RefModel(a.seed,2,96);m.mode='scheduled';w=tuple(ck['widths']);m.resize(m.optimizer(),w)
    with torch.no_grad():
        amp=max(float(ck['model']['6.weight'].abs().max()),1.);f=amp**.25
        for j in range(4):
            weight=ck['model'][f'{2*j}.weight'];bias=ck['model'][f'{2*j}.bias'];s=f if j<3 else f**-3
            m.mu[2*j].copy_((weight.T if j<3 else weight.flatten())*s);m.mu[2*j+1].copy_((bias if j<3 else bias.squeeze())*(f**(j+1) if j<3 else 1.))
        for r in m.rho:r.fill_(_inv_softplus(a.sigma-FLOOR))
        for j,k in enumerate(w):
            lo=_inv_softplus(math.log(10)/k);hi=_inv_softplus(math.log(10)/(k-1));sig=(hi-lo)/16
            m.rate_mu[j]=(hi+lo)/2;m.rate_rho[j]=_inv_softplus(sig-FLOOR)
    return m

def main():
    p=c.parser();p.add_argument('--start',type=Path,required=True);p.add_argument('--start-kind',choices=['witness','stable'],required=True);p.add_argument('--sigma',type=float,default=.001);p.add_argument('--dual-lr',type=float,default=.07);p.add_argument('--initial-dual',type=float,default=1.);p.add_argument('--reference-steps',type=int,default=2000);a=p.parse_args();torch.set_num_threads(1);out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);data,prob,clean,_,meta=c.make(a);ck=torch.load(a.start,weights_only=False);assert ck['hashes']==data[3];c.c.o.install('fused');c.c.RefModel.formulation='latent';m=witness(ck,a) if a.start_kind=='witness' else load_model(ck,a);opt=m.optimizer();m.risk_seed=a.seed;opt=m.enforce(opt);start=time.perf_counter();x,y=data[0];n=len(y);lam=a.initial_dual;ema=None;trace=[];work=0;maxrisk=m.risk();zero=0
    def snapshot(t):
        val,_=c.evaluate(m,data[1],data[1][1],data[1][1],128,a.eval_seed+700000);q=m.laws();e=[float(inclusion(v).sum()) for v in q];w=m.widths;return dict(step=t,validation=val,joint_kl=float(sum(m.costs())),expected_connections=2*e[0]+e[0]*e[1]+e[1]*e[2]+e[2],physical_connections=2*w[0]+w[0]*w[1]+w[1]*w[2]+w[2],widths=w,risk=m.risk(),multiplier=lam,ema=ema,work=work)
    trace.append(snapshot(0))
    for t in range(1,a.reference_steps+1):
        ids=torch.randperm(n,generator=generator(a.seed+300000+t))[:32];opt.zero_grad(set_to_none=True);fit,score=c.c.monte_carlo_gradients.components(m,x[ids],y[ids],8000000+a.seed+t,8,8,lambda z,y:F.binary_cross_entropy_with_logits(z,y.expand_as(z),reduction='none'));obj=lam*n*(fit+score-score.detach())+sum(m.costs());obj.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters());opt.step();v=float(fit.detach());ema=v if ema is None else .9*ema+.1*v;lam=min(100.,max(0.,lam+a.dual_lr*(ema-a.epsilon)));zero+=int(lam==0.);m.risk_step=t;opt=m.enforce(opt);maxrisk=max(maxrisk,m.risk());w=m.widths;work+=32*8*(2*w[0]+w[0]*w[1]+w[1]*w[2]+w[2])
        if t%200==0 or t==a.reference_steps:trace.append(snapshot(t));print(t,trace[-1]['joint_kl'],trace[-1]['validation']['conditional_nll'],lam,flush=True)
    final=snapshot(a.reference_steps);pop,_=c.evaluate(m,data[2],prob,clean,a.mc,a.eval_seed);tr,_=c.evaluate(m,data[0],y,y,a.mc,a.eval_seed+500000);val,_=c.evaluate(m,data[1],data[1][1],data[1][1],a.mc,a.eval_seed+700000);final['validation']=val
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()};result=dict(method='same_family_projected_dual_reference' if a.reference_steps else 'same_family_constructive_witness',config=cfg,initial=trace[0],final=final,train=tr,population=pop,trace=trace,max_risk=maxrisk,zero_multiplier_updates=zero,wall_seconds=time.perf_counter()-start,hashes=data[3],status='completed_feasible' if max(tr['conditional_nll'],pop['conditional_nll'])<=a.epsilon and maxrisk<=.01+1e-12 else 'predictively_infeasible');c.atomic_json(out/'summary.json',result);torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),archive=m.retired,widths=m.widths,dual={'multiplier':lam,'ema':ema},hashes=data[3],base=c.BASE,config=cfg),out/'checkpoint.pt')
if __name__=='__main__':main()

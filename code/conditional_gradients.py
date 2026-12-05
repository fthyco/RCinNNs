"""Cyclic Rao-Blackwellized structural gradients, validation-only."""
import argparse, concurrent.futures as cf, json, time
from pathlib import Path
import torch
from torch.nn import functional as F
import structural_timescale as g3

def conditional(m,x,y,seed,q,i,contexts=2):
    width=m.widths[i]
    with torch.no_grad():
        ds=m.sample(q,contexts,seed+93271).repeat_interleave(width,0)
        ds[:,i]=torch.arange(1,width+1).repeat(contexts)
        w=[v.repeat_interleave(width,0) for v in m.draws(seed+78121,contexts)]
        z=m.logits(x,ds,w)
        ce=F.binary_cross_entropy_with_logits(z,y.expand_as(z),reduction='none').mean(1).reshape(contexts,width).mean(0)
    return q[i]@ce

def check():
    torch.set_num_threads(1);m=g3.Audit(42,'T0');x=torch.randn(7,2,dtype=torch.float64);y=(x[:,0]>0).double();q=m.laws();i=1;seed=12
    val=conditional(m,x,y,seed,q,i);ds=m.sample(q,2,seed+93271);w=m.draws(seed+78121,2);ref=0
    for j in range(m.widths[i]):
        d=ds.clone();d[:,i]=j+1;z=m.logits(x,d,w);ref=ref+q[i][j]*F.binary_cross_entropy_with_logits(z,y.expand_as(z)).detach()
    g=torch.autograd.grad(val,(m.rate_mu,m.rate_rho),retain_graph=True);h=torch.autograd.grad(ref,(m.rate_mu,m.rate_rho));torch.testing.assert_close(val,ref)
    for a,b in zip(g,h):torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-10)
    print('conditional gradient check PASS',flush=True)

def run(job):
    mode,seed,steps,out=job;torch.set_num_threads(1);tr,va,_,hashes=g3.data('SpiralHard',seed);x,y=tr;n=len(y);m=g3.Audit(seed,'T0');opt=m.optimizer();dual=g3.DualConstraint();trace=[];work=fwd_count=back_count=0;events=[];start=time.process_time();traincpu=0.
    for t in range(1,steps+1):
        ts=time.process_time();ids=torch.randperm(n,generator=g3.generator(seed+300000+t))[:32];xx,yy=x[ids],y[ids]
        if t%20==0:
            old=m.widths;opt=m.resize(opt,tuple(m.required(i) for i in range(3)))
            if old!=m.widths:events.append([t,old,m.widths])
        i=(t-1)%m.depth;extra=2*m.widths[i];S=24+extra if mode=='iid_budget' else 24
        q=m.laws();noise=8000000+seed+t;ds=m.sample(q,S,noise+13859);w=m.draws(noise,S)
        opt.zero_grad(set_to_none=True);z=m.logits(xx,ds,w);loss=F.binary_cross_entropy_with_logits(z,yy.expand_as(z),reduction='none').mean(1);d=loss.detach();b=(d.sum()-d)/(S-1);fit=loss.mean()
        parts=[((d-b)*v.clamp_min(1e-300).log()[ds[:,j]-1]).mean() for j,v in enumerate(q)]
        if mode=='rb':parts[i]=conditional(m,xx,yy,noise,q,i)
        sur=sum(parts);obj=dual.multiplier*n*(fit+sur-sur.detach())+sum(m.costs());obj.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in m.parameters()):raise FloatingPointError('bad gradient')
        opt.step();dual.observe_train_nll(float(fit.detach()));w=m.widths;count=S+(extra if mode=='rb' else 0);fwd_count+=count;back_count+=S;work+=len(ids)*count*(2*w[0]+sum(a*b for a,b in zip(w,w[1:]))+w[-1]);traincpu+=time.process_time()-ts
        if t%400==0 or t==steps:
            v=g3.evaluate(m,va,919191+seed,'DIVA-current',128);trace.append(dict(step=t,validation=v,dual=dual.multiplier,**g3.snap(m,opt,'DIVA-current')));print(mode,seed,t,round(v['accuracy'],4),round(v['nll'],4),flush=True)
    train=g3.evaluate(m,tr,555+seed,'DIVA-current',128)
    r=dict(mode=mode,seed=seed,steps=steps,hashes=hashes,trace=trace,train=train,events=events,work=work,forward_samples=fwd_count,backprop_samples=back_count,train_cpu=traincpu,total_cpu=time.process_time()-start)
    Path(out,f'{mode}_{seed}.json').write_text(json.dumps(r,indent=2,allow_nan=False));return mode,seed,trace[-1]['validation']

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[42,123]);p.add_argument('--modes',nargs='+',default=['rb','iid_budget']);p.add_argument('--steps',type=int,default=4000);p.add_argument('--out',default='/mnt/data/diva_g5b_runs');a=p.parse_args();check();Path(a.out).mkdir(exist_ok=True)
    jobs=[(m,s,a.steps,a.out) for s in a.seeds for m in a.modes if not Path(a.out,f'{m}_{s}.json').exists()]
    with cf.ProcessPoolExecutor(max_workers=4) as pool:
        for f in cf.as_completed([pool.submit(run,j) for j in jobs]):print('DONE',f.result(),flush=True)

"""Matched-split exploratory DIVA/MLP benchmark. AWN geometries regenerated; new splits."""
import argparse,json,time,concurrent.futures as cf
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from diva.data import episode,dataset_fingerprint
from diva.multilayer import MultilayerDIVA,DualConstraint,generator,inclusion,update
TASKS=['xor','radial','DoubleMoon','Spiral','SpiralHard']; SEEDS=[42,123,456,789,1000]
def data(task,seed):
    if task in ('xor','radial'):
        _,tr,va,te,h=episode(task,512,seed); return tr,va,te,h
    # Geometry: NEC AWN dataset.py at 3fa5e5fb81bea9ba84bf1cb5b2f518bdf36b3345.
    rng=np.random.RandomState(0); n=5000 if task=='SpiralHard' else 2500
    if task=='DoubleMoon':
        t=rng.rand(n)*np.pi; a=np.stack((10*np.cos(t)-5+rng.randn(n)*.3,10*np.sin(t)+rng.randn(n)*.3),1)
        t=rng.rand(n)*np.pi; b=np.stack((-10*np.cos(t)-rng.randn(n)*.3+5,-10*np.sin(t)-rng.randn(n)*.3+5),1)
    else:
        rep=2 if task=='SpiralHard' else 1
        def arm():
            t=np.sqrt(rng.rand(n))*rep*4*np.pi
            return np.stack((-np.cos(t)*t+rng.randn(n)*.3,np.sin(t)*t+rng.randn(n)*.3),1)/rep
        a=arm(); b=-arm()
    x=torch.from_numpy(np.concatenate((a,b)).astype(np.float32)).double(); y=torch.cat((torch.zeros(n,dtype=torch.float64),torch.ones(n,dtype=torch.float64)))
    g=generator(20261128); ids=[torch.randperm(n,generator=g)+c*n for c in range(2)]
    split=[torch.cat([v[lo:hi] for v in ids]) for lo,hi in [(0,int(n*.72)),(int(n*.72),int(n*.8)),(int(n*.8),n)]]
    x=(x-x[split[0]].mean(0))/x[split[0]].std(0,unbiased=False)
    tr,va,te=[(x[i],y[i]) for i in split]; h={k:dataset_fingerprint(*v) for k,v in zip(('train_sha256','validation_sha256','evaluation_sha256'),(tr,va,te))}; return tr,va,te,h
@torch.no_grad()
def ev(m,xy,seed,method,samples=256):
    x,y=xy
    if method=='FixedMLP':
        z=m(x).squeeze(-1);return dict(nll=float(F.binary_cross_entropy_with_logits(z,y)),accuracy=float(((z>=0)==y.bool()).double().mean()))
    q=m.laws();ds=m.sample(q,samples,seed+13859);pred=torch.zeros_like(y);conditional=0.
    for i in range(0,samples,32):
        k=min(32,samples-i);z=m.logits(x,ds[i:i+k],m.draws(seed+i,k));pred+=z.sigmoid().sum(0)/samples;conditional+=float(F.binary_cross_entropy_with_logits(z,y.expand_as(z),reduction='sum'))/(samples*len(y))
    return dict(nll=float(F.binary_cross_entropy(pred.clamp(1e-12,1-1e-12),y)),accuracy=float(((pred>=.5)==y.bool()).double().mean()),conditional_nll=conditional)
def run(job):
    task,seed,method,steps,out=job;torch.set_num_threads(1);torch.manual_seed(seed);tr,va,te,h=data(task,seed);x,y=tr;n=len(y);t0=time.process_time();trace=[];work=0
    if method=='DIVA': m=MultilayerDIVA(2,(8,)*3,seed,24,'restore');opt=m.optimizer();dual=DualConstraint()
    else: m=nn.Sequential(nn.Linear(2,24),nn.ReLU(),nn.Linear(24,24),nn.ReLU(),nn.Linear(24,24),nn.ReLU(),nn.Linear(24,1)).double();opt=torch.optim.Adam(m.parameters(),lr=.01)
    for t in range(1,steps+1):
        ids=torch.randperm(n,generator=generator(seed+300000+t))[:32]
        if method=='DIVA':
            if t%20==0:opt=m.resize(opt,tuple(m.required(i) for i in range(3)))
            update(m,opt,x[ids],y[ids],n,8000000+seed+t,dual,24,'inclusion');w=m.widths;work+=len(ids)*24*(2*w[0]+sum(a*b for a,b in zip(w,w[1:]))+w[-1])
        else:opt.zero_grad(set_to_none=True);F.binary_cross_entropy_with_logits(m(x[ids]).squeeze(-1),y[ids]).backward();opt.step();work+=len(ids)*1224
        if t%400==0 or t==steps:
            v=ev(m,va,919191+seed,method);w=list(m.widths) if method=='DIVA' else [24]*3;e=[float(inclusion(q).sum().detach()) for q in m.laws()] if method=='DIVA' else w;tail=[m.tail(i,a) for i,a in enumerate(w)] if method=='DIVA' else None;trace.append(dict(step=t,validation=v,widths=w,expected_widths=e,tail=tail))
    sec=time.process_time()-t0;train=ev(m,tr,555+seed,method);test=ev(m,te,901001+seed,method,512)
    r=dict(task=task,seed=seed,method=method,steps=steps,counts=[len(z[1]) for z in (tr,va,te)],hashes=h,trace=trace,train=train,test=test,constraint_met_estimate=train.get('conditional_nll',1)<=.15 if method=='DIVA' else None,forward_mac_proxy=work,cpu_seconds_including_validation=sec,torch_version=str(torch.__version__))
    (Path(out)/f'{task}_{seed}_{method}.json').write_text(json.dumps(r,indent=2,allow_nan=False));return (task,seed,method,test['accuracy'],test['nll'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=1600);p.add_argument('--workers',type=int,default=4);p.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS);a=p.parse_args();Path(a.output).mkdir(parents=True,exist_ok=True)
    jobs=[(task,seed,method,a.steps,a.output) for seed in SEEDS for task in a.tasks for method in ('DIVA','FixedMLP') if not (Path(a.output)/f'{task}_{seed}_{method}.json').exists()]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for f in cf.as_completed([pool.submit(run,j) for j in jobs]):
            try:print(f.result(),flush=True)
            except Exception as e:print('ERROR',repr(e),flush=True)

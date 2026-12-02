"""Fixed-width variational baseline, matched DIVA objective excluding structural KL and auxiliary loss."""
import json,time,concurrent.futures as cf, argparse
from pathlib import Path
import torch
from torch.nn import functional as F
from synthetic_data import data, TASKS, SEEDS
from predictive_evaluation import metrics
from diva.multilayer import generator,FLOOR,DualConstraint
from diva.model import normal_kl
from coordinate_identity import Model as StableModel
class Model(StableModel):
 def draws(self,seed,samples):
  g=generator(seed)
  return [a+(F.softplus(b)+FLOOR)*torch.randn((samples,*a.shape),generator=g,dtype=a.dtype) for a,b in zip(self.mu,self.rho)]
@torch.no_grad()
def evaluate(m,xy,seed,samples=128):
 x,y=xy;p=torch.zeros_like(y);c=0.
 for i in range(0,samples,32):
  k=min(32,samples-i);ds=torch.tensor(m.widths).expand(k,-1);z=m.logits(x,ds,m.draws(seed+i,k));p+=z.sigmoid().sum(0)/samples;c+=float(F.binary_cross_entropy_with_logits(z,y.expand_as(z),reduction='sum'))/(samples*len(y))
 return metrics(p,y,c)
def run(job):
 task,seed,steps,out,width=job;torch.set_num_threads(1);tr,va,_,h=data(task,seed);x,y=tr;n=len(y);m=Model(seed,width,width);opt=torch.optim.Adam([dict(params=m.mu,lr=.005),dict(params=m.rho,lr=.003)]);dual=DualConstraint();trace=[];work=0;start=time.process_time();ds=torch.tensor(m.widths).expand(24,-1)
 for t in range(1,steps+1):
  ids=torch.randperm(n,generator=generator(seed+300000+t))[:32];opt.zero_grad(set_to_none=True);z=m.logits(x[ids],ds,m.draws(8000000+seed+t,24));loss=F.binary_cross_entropy_with_logits(z,y[ids].expand_as(z));kl=sum(normal_kl(a,F.softplus(b)+FLOOR).sum() for a,b in zip(m.mu,m.rho));obj=dual.multiplier*n*loss+kl;obj.backward();opt.step();dual.observe_train_nll(float(loss.detach()));work+=32*24*(2*width*width+3*width)
  if t%400==0 or t==steps:trace.append(dict(step=t,validation=evaluate(m,va,919191+seed),work=work))
 r=dict(sampling="torch seeded Gaussian; fixed width",task=task,seed=seed,method='FixedBayesianMLP',steps=steps,hashes=h,trace=trace,train=evaluate(m,tr,555+seed),work=work,width=3*width,layer_width=width,connections=2*width*width+3*width,parameters=sum(p.numel() for p in list(m.mu)+list(m.rho)),cpu=time.process_time()-start,kl=float(kl.detach()));Path(out,f'{task}_{seed}_w{width}.json').write_text(json.dumps(r,indent=2,allow_nan=False));return task,seed,width,trace[-1]['validation']
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--steps',type=int,default=8000);p.add_argument('--workers',type=int,default=4);p.add_argument('--tasks',nargs='+',default=['SpiralHard']);p.add_argument('--seeds',nargs='+',type=int,default=[42,123]);p.add_argument('--widths',nargs='+',type=int,default=[8,16,32,48]);a=p.parse_args();Path(a.out).mkdir(exist_ok=True,parents=True)
 with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
  for f in cf.as_completed([pool.submit(run,(t,s,a.steps,a.out,w)) for t in a.tasks for s in a.seeds for w in a.widths]):print(f.result(),flush=True)

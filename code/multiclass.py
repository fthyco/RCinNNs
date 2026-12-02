import torch, numpy as np
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, f1_score, average_precision_score, roc_auc_score
from diva.data import dataset_fingerprint
from strict_capacity import Model as Base
from diva.model import normal_kl, log_width_mass, _inv_softplus
from diva.multilayer import FLOOR, inclusion
from coordinate_identity import noise

def data(task,seed):
 a=load_digits(); y=a.target if task=='Digits10' else (a.target==9).astype(int)
 ids=np.arange(len(y)); dev,te=train_test_split(ids,test_size=.20,random_state=seed,stratify=y); tr,va=train_test_split(dev,test_size=.10,random_state=seed+1,stratify=y[dev]); x=StandardScaler().fit(a.data[tr]).transform(a.data)
 sets=[(torch.tensor(x[i],dtype=torch.float64),torch.tensor(y[i],dtype=torch.long)) for i in (tr,va,te)]
 return *sets,{k:dataset_fingerprint(*v) for k,v in zip(('train_sha256','validation_sha256','evaluation_sha256'),sets)}

def classes(task):return 10 if task=='Digits10' else 2

def losses(z,y):return -z.log_softmax(-1).gather(-1,y[None,:,None].expand(z.shape[0],-1,1)).squeeze(-1)

class Model(Base):
 def __init__(self,seed,initial=2,budget=96,input_dim=64,output_dim=10):
  self.output_dim=output_dim
  super().__init__(seed,initial,budget,input_dim=input_dim)
  self.mu[-1]=nn.Parameter(torch.full((output_dim,),-.25,dtype=torch.float64));self.rho[-1]=nn.Parameter(torch.full_like(self.mu[-1],_inv_softplus(.1-FLOOR)))
 def shapes(self,w):return [s for a,b in zip((self.input_dim,*w[:-1]),w) for s in ((a,b),(b,))]+[(w[-1],self.output_dim),(self.output_dim,)]
 def logits(self,x,ds,weights):
  h=x[None].expand(len(ds),-1,-1)
  for i,m in enumerate(self.widths):h=(torch.bmm(h,weights[2*i])+weights[2*i+1][:,None,:]).relu()*(torch.arange(m)[None,None,:]<ds[:,i,None,None])
  return torch.bmm(h,weights[-2])+weights[-1][:,None,:]
 def costs(self,weighting='inclusion'):
  q=self.laws();p=[inclusion(v) for v in q];k=[normal_kl(a,F.softplus(b)+FLOOR) for a,b in zip(self.mu,self.rho)];s=0*self.rate_mu.sum()
  for i,m in enumerate(self.widths):
   if m>1:s=s+(q[i]*(q[i].clamp_min(1e-300).log()-log_width_mass(self.cuts(m),-.7,1.))).sum()
  h=sum((k[2*i]*p[i]*(p[i-1][:,None] if i else 1)).sum()+(k[2*i+1]*p[i]).sum() for i in range(self.depth))+(k[-2]*p[-1][:,None]).sum()
  return s,k[-1].sum(),h

def metrics(p,y,cond):
 pred=p.argmax(-1);conf=p.max(-1).values;correct=pred==y;one=F.one_hot(y,p.shape[-1]);ece=0.
 for i in range(10):
  mask=(conf>i/10)&(conf<=(i+1)/10)
  if mask.any():ece+=float(mask.double().mean()*abs(conf[mask].mean()-correct[mask].double().mean()))
 r=dict(accuracy=float(correct.double().mean()),nll=float(-p.gather(1,y[:,None]).clamp_min(1e-300).log().mean()),conditional_nll=cond,brier=float((p-one).square().sum(1).mean()),ece=ece,balanced_accuracy=float(balanced_accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,average='macro',zero_division=0)),n=len(y),counts=torch.bincount(y,minlength=p.shape[-1]).tolist())
 if p.shape[-1]==2:r.update(auroc=float(roc_auc_score(y,p[:,1])),average_precision=float(average_precision_score(y,p[:,1])),positive_recall=float((pred[y==1]==1).double().mean()))
 return r
@torch.no_grad()
def evaluate(m,xy,seed,method,samples=128):
 x,y=xy;q=m.laws();ds=m.sample(q,samples,seed+13859) if method=='DIVA-current' else torch.tensor(m.widths).expand(samples,-1);p=torch.zeros((len(y),m.output_dim),dtype=x.dtype);c=0.
 for i in range(0,samples,32):
  k=min(32,samples-i);w=m.draws(seed+i,k)
  for j in range(0,len(y),256):
   z=m.logits(x[j:j+256],ds[i:i+k],w);p[j:j+256]+=z.softmax(-1).sum(0)/samples;c+=float(losses(z,y[j:j+256]).sum())/(samples*len(y))
 return metrics(p,y,c)

def check():
 m=Model(42,output_dim=10);m.mode='scheduled';o=m.optimizer();x=torch.randn(8,64,dtype=torch.float64);y=torch.arange(8);ds=torch.tensor(m.widths).expand(24,-1);z=m.logits(x,ds,m.draws(7,24));assert z.shape==(24,8,10);torch.testing.assert_close(losses(z,y).mean(),F.cross_entropy(z.reshape(-1,10),y.repeat(24)));sum(m.costs()).backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters());o=m.resize(o,(5,7,6));torch.testing.assert_close(z,m.logits(x,ds,m.draws(7,24)),rtol=0,atol=1e-12);o=m.resize(o,(2,2,2));torch.testing.assert_close(z,m.logits(x,ds,m.draws(7,24)),rtol=0,atol=1e-12);print('PASS: categorical likelihood, gradients, resize invariance and restore')

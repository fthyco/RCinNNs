"""Independent mathematical AWN-inspired diagnostic, not upstream code or reproduction."""
import argparse, hashlib, json, math, time, traceback
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from synthetic_data import data
from diva.multilayer import DualConstraint, generator

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)

def connections(w):
    return sum(a*b for a,b in zip((2,*w),(*w,2)))

class Model(nn.Module):
    def __init__(self, scale):
        super().__init__(); self.scale=scale
        self.raw=nn.Parameter(torch.full((3,),math.log(math.expm1(.01))))
        self.widths=self.requested(); self.weights=nn.ParameterList();self.biases=nn.ParameterList()
        for i,(a,b) in enumerate(zip((2,*self.widths),(*self.widths,2))):
            std=math.sqrt(2/a) if i==0 else math.sqrt(2/float(self.mass(i-1,a).detach().square().sum()))
            self.weights.append(nn.Parameter(torch.randn(b,a)*std))
            self.biases.append(nn.Parameter(torch.empty(b).uniform_(-1/math.sqrt(a),1/math.sqrt(a))))
        self.opt=torch.optim.Adam(self.parameters(),lr=.01)
    def rate(self): return F.softplus(self.raw)
    def requested(self):
        with torch.no_grad():
            self.raw.clamp_(min=math.log(math.expm1(.0005)))
            return tuple(int(-math.log(.1)/r+2) for r in self.rate().tolist())
    def mass(self,i,w):
        r=self.rate()[i]; v=torch.exp(-r*torch.arange(w))*(-torch.expm1(-r))+1e-6
        return v/v.sum()
    @torch.no_grad()
    def resize(self):
        w=self.requested()
        if connections(w)>2_000_000:raise RuntimeError(f'resource_guard widths={w} connections={connections(w)}')
        if w==self.widths:return
        def swap(old,shape):
            if tuple(old.shape)==tuple(shape):return old
            sl=tuple(slice(0,min(a,b)) for a,b in zip(old.shape,shape))
            new=nn.Parameter(torch.randn(shape));new[sl].copy_(old[sl]); st=self.opt.state.pop(old,{})
            for k,v in list(st.items()):
                if torch.is_tensor(v) and v.shape==old.shape:
                    z=torch.zeros_like(new);z[sl].copy_(v[sl]);st[k]=z
            if st:self.opt.state[new]=st
            return new
        for i,(a,b) in enumerate(zip((2,*w),(*w,2))):
            self.weights[i]=swap(self.weights[i],(b,a));self.biases[i]=swap(self.biases[i],(b,))
        self.opt.param_groups[0]['params']=list(self.parameters());self.widths=w
    def forward(self,x):
        for i,(w,b) in enumerate(zip(self.weights,self.biases)):
            x=F.linear(x,w,b)
            if i<3:x=F.relu6(x)*self.mass(i,self.widths[i])
        return x
    def penalty(self):
        return sum(p.square().sum() for p in (*self.weights,*self.biases))/(2*self.scale**2)+((self.rate()-.01)/.01).square().sum()/2
    @torch.no_grad()
    def evaluate(self,xy):
        x,y=xy; z=torch.cat([self(v) for v in x.split(256)])
        return {'nll':float(F.cross_entropy(z,y.long())), 'accuracy':float((z.argmax(1)==y).double().mean())}

def run(a):
    torch.manual_seed(42); tr,va,_,hashes=data('SpiralHard',42);x,y=tr;n=len(y);m=Model(a.scale);dual=DualConstraint(target=.15);trace=[];work=0;bh=hashlib.sha256();start=time.perf_counter();t=0
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    result={'method':'independent_awn_diagnostic','mode':a.mode,'scale':a.scale,'seed':42,'steps_requested':a.steps,'hashes':hashes,'trace':trace,'torch':str(torch.__version__)}
    try:
        for t in range(1,a.steps+1):
            m.resize();ids=torch.randperm(n,generator=generator(42+300000+t))[:32];bh.update(ids.numpy().tobytes());m.opt.zero_grad(set_to_none=True)
            ce=F.cross_entropy(m(x[ids]),y[ids].long()); obj=(dual.multiplier if a.mode=='constraint' else 1.)*ce+m.penalty()/n
            if not torch.isfinite(obj):raise FloatingPointError('nonfinite objective')
            obj.backward();m.opt.step();work+=32*connections(m.widths)
            if a.mode=='constraint':dual.observe_train_nll(float(ce.detach()))
            if t%400==0 or t==a.steps:
                m.resize();row={'step':t,'validation':m.evaluate(va),'widths':m.widths,'connections':connections(m.widths),'rates':m.rate().detach().tolist(),'lambda':dual.multiplier,'forward_proxy':work};trace.append(row);print(row,flush=True)
                result.update(status='running',steps_completed=t);out.write_text(json.dumps(result,indent=2,allow_nan=False))
        train=m.evaluate(tr);result.update(status='completed',steps_completed=t,train=train,feasible=train['nll']<=.15,final=trace[-1])
    except Exception as e:
        result.update(status='failed',step=t,error=str(e),traceback=traceback.format_exc());raise
    finally:
        result.update(wall=time.perf_counter()-start,forward_proxy=work,batch_hash=bh.hexdigest());out.write_text(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['penalty','constraint'],required=True);p.add_argument('--scale',type=float,choices=[1.,100.],required=True);p.add_argument('--steps',type=int,default=8000);p.add_argument('--out',required=True);run(p.parse_args())

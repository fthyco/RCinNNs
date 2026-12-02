"""G6.3: stable coordinate-indexed CPU noise and archive keys."""
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from capacity_planning import Model as Base, step, g3, DualConstraint
from diva.multilayer import FLOOR, DTYPE
from diva.model import _inv_softplus
U=np.uint64

def mix(x):
    with np.errstate(over='ignore'):
        x=x+U(0x9e3779b97f4a7c15);x=(x^(x>>U(30)))*U(0xbf58476d1ce4e5b9);x=(x^(x>>U(27)))*U(0x94d049bb133111eb);return x^(x>>U(31))
def keys(s):
    if not s:return torch.zeros(1,dtype=torch.long)
    if len(s)==1:return torch.arange(s[0])
    return ((torch.arange(s[0],dtype=torch.long)[:,None]<<32)+torch.arange(s[1],dtype=torch.long)[None,:]).flatten()
def noise(seed,j,s,k):
    ids=keys(s).numpy().astype(np.uint64)[None,:];sample=np.arange(k,dtype=np.uint64)[:,None]
    h=mix(U(seed)^mix(U(j)+U(0x1379))^mix(sample+U(0xabc9))^mix(ids+U(0xdeadbeef)))
    a=((mix(h^U(0x32671))>>U(12)).astype(np.float64)+.5)*2.**-52
    b=((mix(h^U(0x89239))>>U(12)).astype(np.float64)+.5)*2.**-52
    return torch.from_numpy((np.sqrt(-2*np.log(a))*np.cos(2*np.pi*b)).reshape((k,*s)))
class Model(Base):
    def __init__(self,seed,initial=8,budget=48,refkl=False,input_dim=2):
        super().__init__(seed,initial,budget,refkl,input_dim)
        with torch.no_grad():
            for j,p in enumerate(self.mu[:-1]):p.copy_(.25*noise(seed+910000,j,tuple(p.shape),1)[0])
    def draws(self,seed,samples):
        return [a+(F.softplus(b)+FLOOR)*noise(seed,j,tuple(a.shape),samples) for j,(a,b) in enumerate(zip(self.mu,self.rho))]
    @torch.no_grad()
    def resize(self,opt,widths):
        widths=tuple(widths)
        if len(widths)!=self.depth or any(not 1<=v<=self.budget for v in widths):
            raise ValueError('invalid widths')
        if widths==self.widths:
            return opt
        old=[list(self.mu),list(self.rho)]; new=[[],[]]; states=[]; archive=[]
        for j,(a,b) in enumerate(zip(self.shapes(self.widths),self.shapes(widths))):
            ok,nk=keys(a),keys(b); rk,rv=self.retired[j]
            vals=torch.stack([p[j].detach().flatten() for p in old],1)
            ak,av=torch.cat((ok,rk)),torch.cat((vals,rv)); order=ak.argsort(); ak,av=ak[order],av[order]
            active=av.new_tensor([0.,_inv_softplus(.1-FLOOR)]).expand(len(nk),2).clone()
            idx=torch.searchsorted(ak,nk).clamp_max(len(ak)-1); found=ak[idx]==nk; active[found]=av[idx[found]]
            keep=~torch.isin(ak,nk); archive.append((ak[keep].clone(),av[keep].clone()) if self.policy=='restore' else (rk[:0].clone(),rv[:0].clone()))
            oi=torch.searchsorted(ok,nk).clamp_max(len(ok)-1); shared=ok[oi]==nk
            for i in range(2):
                p=old[i][j]; r=nn.Parameter(active[:,i].reshape(b).clone()); new[i].append(r); st={}
                for name,v in opt.state.get(p,{}).items():
                    z=torch.zeros(b,dtype=v.dtype); z.flatten()[shared]=v.flatten()[oi[shared]]; st[name]=z
                if st: states.append((r,st))
        self.mu,self.rho=map(nn.ParameterList,new); self.widths=widths; self.retired=archive
        no=self.optimizer()
        for p,st in states: no.state[p]=st
        for p in (self.rate_mu,self.rate_rho):
            if p in opt.state: no.state[p]={k:v.clone() for k,v in opt.state[p].items()}
        return no


def check():
    torch.set_num_threads(1)
    a,b=Model(42,8,48),Model(42,8,96);o=a.optimizer();p=b.optimizer()
    for x,y in zip(a.draws(100,24),b.draws(100,24)):assert torch.equal(x,y)
    xx=torch.randn(32,2,dtype=DTYPE,generator=g3.generator(1));yy=(xx[:,0]>0).double();da,db=DualConstraint(),DualConstraint()
    step(a,o,da,xx,yy,1000,13,1);step(b,p,db,xx,yy,1000,13,1)
    for x,y in zip(a.parameters(),b.parameters()):assert torch.equal(x,y)
    first=a.draws(111,24);mu=[v.detach().clone() for v in a.mu];states=[{k:v.clone() for k,v in o.state[t].items()} for t in a.mu]
    o=a.resize(o,(16,12,10));p=b.resize(p,(16,12,10));larger=a.draws(111,24)
    for j,(x,y) in enumerate(zip(first,larger)):
        sl=(slice(None),*map(slice,x.shape[1:]));torch.testing.assert_close(x,y[sl],rtol=0,atol=1e-14);assert torch.equal(a.mu[j][tuple(map(slice,mu[j].shape))],mu[j])
        for k in states[j]:assert torch.equal(o.state[a.mu[j]][k][tuple(map(slice,mu[j].shape))],states[j][k])
    saved=[v.detach().clone() for v in a.mu];savedrho=[v.detach().clone() for v in a.rho];o=a.resize(o,(3,4,5));o=a.resize(o,(16,12,10))
    for j,(x,y) in enumerate(zip(a.mu,saved)):assert torch.equal(x,y);assert torch.equal(a.rho[j],savedrho[j])
    for x,y in zip(a.draws(999,24),b.draws(999,24)):assert torch.equal(x,y)
    torch.testing.assert_close(noise(1,2,(5,6),3),noise(1,2,(9,12),7)[:3,:5,:6],rtol=0,atol=1e-14)
    c,d=Model(42,2,96),Model(42,8,96)
    for x,y in zip(c.mu,d.mu):torch.testing.assert_close(x,y[tuple(map(slice,x.shape))],rtol=0,atol=1e-14)
    z=noise(123,0,(128,128),32).numpy().ravel();stats=dict(mean=float(z.mean()),std=float(z.std()),lag1=float(np.corrcoef(z[:-1],z[1:])[0,1]));assert abs(stats['mean'])<.01 and abs(stats['std']-1)<.01 and abs(stats['lag1'])<.01
    print('CHECK PASS',stats,flush=True);return stats

if __name__=='__main__':
    import capacity_planning as g6, concurrent.futures as cf, json, argparse
    from pathlib import Path
    arg=argparse.ArgumentParser();arg.add_argument('--steps',type=int,default=4000);a=arg.parse_args()
    g6.Model=Model
    stats=check();root=Path('/mnt/data/diva_g6_identity_runs');root.mkdir(exist_ok=True);(root/'checks.json').write_text(json.dumps(stats))
    jobs=[]
    for mode,seed,initial,cap in [('hysteresis',42,8,48),('hysteresis',42,8,96),('hysteresis',123,2,96),('hold',123,2,96)]:
        out=root/f'cap{cap}';out.mkdir(exist_ok=True);jobs.append(('SpiralHard',mode,seed,a.steps,initial,str(out),cap,cap))
    with cf.ProcessPoolExecutor(max_workers=4) as pool:
        for f in cf.as_completed([pool.submit(g6.run,j) for j in jobs]):print('DONE',f.result(),flush=True)

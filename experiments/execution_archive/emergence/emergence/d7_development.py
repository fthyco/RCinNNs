"""D7 development-only packed convolution prototype; no confirmatory training."""
import os,sys,math,json,time,hashlib,io,zipfile,argparse,subprocess
from pathlib import Path
os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"code"),str(ROOT/"code"/"src"),str(ROOT/"title_defense")]
import numpy as np
import torch
from torch.nn import functional as F
from diva.multilayer import MultilayerDIVA,FLOOR,inclusion
from diva.model import normal_kl,_inv_softplus,log_width_mass
from diva.optimization import DualConstraint
from strict_capacity import Model as Strict
from adaptive_capacity import initialize,allocate
from monte_carlo_gradients import components
from d1_intervention import transform
from predictive_evaluation import metrics
import certified_screening as screening
from sklearn.metrics import average_precision_score
torch.set_num_threads(1)
D=torch.float64
def sha(b):return hashlib.sha256(b).hexdigest()
class Packed(Strict):
    def __init__(self,seed,depth,r,cap=32):
        self.readout=r
        MultilayerDIVA.__init__(self,1,(2,)*depth,seed,cap,"restore")
        self.lr_mu,self.lr_rho,self.structural_lr,self.variant=.005,.003,.007,"birth01"
        self.scales=[1.]*(2*depth+2);self.refkl=False
        self.delta=-math.expm1(math.log1p(-.01)/depth)
        self.z=float(torch.special.ndtri(torch.tensor(self.delta,dtype=D)))
        self.cuts_cache=[_inv_softplus(math.log(10)/w) for w in range(1,cap+1)]
        self.mode="scheduled";self.allocation_cap=cap;self.arm="full";self.seed=seed;self.proposal_context=False
        from coordinate_identity import noise
        with torch.no_grad():
            for j,p in enumerate(self.mu[:-1]):p.copy_(.25*noise(seed+910000,j,tuple(p.shape),1)[0])
    def shapes(self,widths):
        return [s for a,b in zip((1,*widths[:-1]),widths) for s in ((9*a,b),(b,))]+[(widths[-1]*self.readout**2,),()]
    def weighted(self,ks):
        u=[inclusion(q) for q in self.laws()]
        return sum((ks[2*l]*u[l][None,:]*(u[l-1].repeat_interleave(9)[:,None] if l else 1)).sum()+(ks[2*l+1]*u[l]).sum() for l in range(self.depth))+(ks[-1]*u[-1].repeat_interleave(self.readout**2)).sum()
    def costs(self,weighting="inclusion"):
        assert weighting=="inclusion"
        ks=[normal_kl(a,F.softplus(b)+FLOOR) for a,b in zip(self.mu,self.rho)]
        s=normal_kl(self.rate_mu,F.softplus(self.rate_rho)+FLOOR,-.7,1.).sum()
        h=self.weighted(ks[:-1])
        if self.arm=="full" or (not torch.is_grad_enabled() and not self.proposal_context):return s,ks[-1],h
        kd=[k.detach() for k in ks[:-1]]
        alt=self.weighted(transform(kd,self.arm,self.seed))
        if self.proposal_context:return s,ks[-1],alt
        diff=alt-self.weighted(kd)
        return s,ks[-1],h+(diff-diff.detach())
    def logits(self,x,ds,weights):
        S,B=len(ds),len(x);h=x.reshape(B,1,8,8)[None].expand(S,-1,-1,-1,-1)
        for l in range(self.depth):
            w,b=weights[2*l:2*l+2];ci,H,W=h.shape[2:];co=b.shape[-1]
            ker=w.transpose(-1,-2).reshape(S*co,ci,3,3).contiguous()
            h=F.conv2d(h.transpose(0,1).reshape(B,S*ci,H,W),ker,b.reshape(-1),padding=1,groups=S).reshape(B,S,co,H,W).transpose(0,1).relu()
            h=h*(torch.arange(co)[None,None,:,None,None]<ds[:,l,None,None,None,None])
            if l<self.depth-1:h=F.avg_pool2d(h.flatten(0,1),2).reshape(S,B,co,H//2,W//2)
        h=F.adaptive_avg_pool2d(h.flatten(0,1),self.readout).reshape(S,B,-1)
        return (h*weights[-2][:,None]).sum(-1)+weights[-1][:,None]
    def counts(self):
        e=[float(inclusion(q).sum()) for q in self.laws()]
        def n(w):return 9*sum(a*b for a,b in zip((1,*w[:-1]),w))+sum(w)+w[-1]*self.readout**2+1
        return dict(expected_active_parameters=n(e),allocated_parameters=n(self.widths))
def check(m,x,y):
    # Exact original coordinate semantics, shared-state parity and restore.
    opt=m.enforce(m.optimizer())
    initial=tuple(m.widths);ds=torch.tensor([initial]*2)
    with torch.no_grad():
        a=m.logits(x[:4],ds,m.draws(42,2))
        saved=[p.clone() for p in m.parameters()]
        opt=m.resize(opt,tuple(v+1 for v in initial));b=m.logits(x[:4],ds,m.draws(42,2))
        torch.testing.assert_close(a,b,rtol=0,atol=1e-11)
        opt=m.resize(opt,initial)
        for u,v in zip(saved,m.parameters()):torch.testing.assert_close(u,v,rtol=0,atol=0)
    # Actual normal KL, same-state derivatives. Heterogeneous initialization already present.
    params=list(m.mu)+list(m.rho);st=[m.rate_mu,m.rate_rho]
    m.arm="full";native=sum(m.costs());g=torch.autograd.grad(native,params+st,retain_graph=True)
    for arm in ("uniform","shuffled"):
        m.arm=arm;v=sum(m.costs());gv=torch.autograd.grad(v,params+st,retain_graph=True)
        torch.testing.assert_close(v,native)
        for u,z in zip(g[:len(params)],gv[:len(params)]):torch.testing.assert_close(u,z)
        kd=[normal_kl(a,F.softplus(b)+FLOOR).detach() for a,b in zip(m.mu,m.rho)][:-1]
        alt=m.costs()[0]+m.weighted(transform(kd,arm,m.seed))
        for u,z in zip(gv[len(params):],torch.autograd.grad(alt,st)):torch.testing.assert_close(u,z)
        with torch.no_grad():
            torch.testing.assert_close(sum(m.costs()),native)
            m.proposal_context=True
            torch.testing.assert_close(m.costs()[2],m.weighted(transform(kd,arm,m.seed)))
            m.proposal_context=False
    m.arm="full"
    assert m.risk()<=.01+1e-12
    return opt
@torch.no_grad()
def evaluate(m,xy,seed,S=128):
    x,y=xy;ds=m.sample(m.laws(),S,seed+13859);p=torch.zeros_like(y);c=0.
    for i in range(0,S,8):
        w=m.draws(seed+i,min(8,S-i))
        for j in range(0,len(y),64):
            z=m.logits(x[j:j+64],ds[i:i+len(w[-1])],w)
            p[j:j+64]+=z.sigmoid().sum(0)/S
            c+=float(F.binary_cross_entropy_with_logits(z,y[j:j+64].expand_as(z),reduction="sum"))/(len(y)*S)
    r=metrics(p,y,c);r["average_precision"]=float(average_precision_score(y.numpy(),p.numpy()));r["positive_recall"]=float((p[y==1]>=.5).double().mean())
    return r
def data():
    raw=subprocess.check_output(["gh","api","repos/fthyco/RCinNNs/actions/artifacts/16077692026/zip"])
    assert sha(raw)=="c71d561d8fe3be88cbbd4e9c14e0deb7c6cb3dfd8811d9f6237d8a0302535294"
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        b=z.read("Digits9Rare-0.npz");meta=json.loads(z.read("Digits9Rare-0.json"))
    assert sha(b)==meta["npz_sha256"] and meta["block"]==0 and meta["seed"]==61060000
    with np.load(io.BytesIO(b),allow_pickle=False) as a:
        xy=[]
        for k,f in (("train","train_sha256"),("validation","validation_sha256")):
            x,y=a[k+"_x"],a[k+"_y"]
            assert sha(x.tobytes()+y.tobytes())==meta["hashes"][f]
            xy.append((torch.from_numpy(x.copy()),torch.from_numpy(y.copy())))
    return xy,meta
def main():
    p=argparse.ArgumentParser();p.add_argument("--depth",type=int,choices=[2,3],required=True);p.add_argument("--readout",type=int,choices=[1,2],required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);(tr,va),meta=data();x,y=tr;seed=meta["seed"]
    m=Packed(seed,a.depth,a.readout);initialize(m,"scheduled");opt=check(m,x,y);dual=DualConstraint(target=.15);start=time.perf_counter();trace=[];maxrisk=0.;checks=0
    try:
        for t in range(1,801):
            m.risk_step=t;m.risk_seed=seed
            if t%20==0:
                w=tuple(max(u,v) for u,v in zip(allocate(m,dual.ema,t,epsilon=.15),m.required_all()))
                opt=m.resize(opt,m.safe_target(w))
            ids=torch.randperm(len(y),generator=torch.Generator().manual_seed(seed+300000+t))[:32];xx,yy=x[ids],y[ids]
            opt.zero_grad(set_to_none=True)
            loss=lambda z,y:F.binary_cross_entropy_with_logits(z,y.expand_as(z),reduction="none")
            fit,sur=components(m,xx,yy,8000000+seed+t,8,8,loss)
            obj=dual.multiplier*len(y)*(fit+sur-sur.detach())+sum(m.costs())
            if dual.ema is None or dual.ema>dual.target:
                ds=torch.tensor(m.widths).expand(4,-1);aux=loss(m.logits(xx,ds,m.draws(8000000+seed+t+981231,4)),yy).mean()
                obj=obj+dual.multiplier*len(y)*.1*(aux-aux.detach())
            obj.backward()
            assert torch.isfinite(obj) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            opt.step();dual.observe_train_nll(float(fit.detach()));opt=m.enforce(opt)
            risk=m.risk();assert risk<=.01+1e-12;checks+=1;maxrisk=max(maxrisk,risk)
            if t%200==0:
                with torch.no_grad():
                    row=dict(step=t,validation=evaluate(m,va,919191+seed),widths=m.widths,kl=float(sum(m.costs())),**m.counts(),risk=risk)
                trace.append(row);print(json.dumps(row),flush=True)
        # The proposal helper's MLP work counters are not used as CNN costs.
        # Probe exact ranking on a held-out copy of the training state, without application.
        before=[p.detach().clone() for p in m.parameters()]
        screening.AUDIT=True
        probe=screening.pairwise(m,opt,dual,x,y,seed,800,False,"400")
        assert not probe["accepted"] and all(torch.equal(u,v) for u,v in zip(before,m.parameters()))
        assert all(v["regret"]<=1e-10 for v in probe["ranks"])
        result=dict(status="complete",depth=a.depth,readout=a.readout,seed=seed,split=meta["split"],hashes={k:meta["hashes"][k] for k in ("train_sha256","validation_sha256")},test_scored=False,
                    steps=800,trace=trace,train=evaluate(m,tr,555+seed),validation=trace[-1]["validation"],widths=m.widths,**m.counts(),kl=trace[-1]["kl"],
                    max_risk=maxrisk,risk_checks=checks,wall_seconds=time.perf_counter()-start,proposal_probe_ranks=probe["ranks"],
                    notes="Development only: gradient/physical allocation schedule; single no-apply proposal audit at terminal; not D7 confirmation.")
    except Exception as e:
        (a.out/"failure.json").write_text(json.dumps(dict(status="failed",depth=a.depth,readout=a.readout,error=repr(e),trace=trace,test_scored=False),indent=2))
        raise
    (a.out/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,allow_nan=False),flush=True)
if __name__=="__main__":main()

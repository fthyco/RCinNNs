"""D7.B attention-only development, using the audited packed 2D coordinate adapter."""
from d7_development import (Packed,check,evaluate,data,initialize,allocate,components,
    DualConstraint,screening,F,D,torch,np,json,time,argparse,Path)
from diva.multilayer import inclusion

class Attention(Packed):
    # Fixed eight-dimensional token stream; four-dimensional head.
    # Each QKV matrix has head-major columns, each output matrix head-major rows.
    def __init__(self,seed,depth,r,cap=16):
        self.bypass=False
        super().__init__(seed,depth,r,cap)
    def shapes(self,widths):
        return [s for w in widths for s in ((8,12*w),(4*w,8))]+[(8*self.readout**2,),()]
    def weighted(self,ks):
        u=[inclusion(q) for q in self.laws()]
        # Readout is fixed and always active; its coefficient total is unchanged by
        # per-tensor uniformization or permutation, and has zero structural derivative.
        return sum((ks[2*l]*v.repeat_interleave(12)[None,:]).sum()+
                   (ks[2*l+1]*v.repeat_interleave(4)[:,None]).sum()
                   for l,v in enumerate(u))+ks[-1].sum()
    def tokens(self,x):
        # Fixed 2x2 patches in row-major order and four deterministic coordinates.
        B=len(x)
        p=x.reshape(B,4,2,4,2).permute(0,1,3,2,4).reshape(B,16,4)
        row,col=torch.meshgrid(torch.linspace(-1,1,4,dtype=D),torch.linspace(-1,1,4,dtype=D),indexing="ij")
        pos=torch.stack([row,col,row.square(),col.square()],-1).reshape(1,16,4).expand(B,-1,-1)
        return torch.cat([p,pos],-1)
    def logits(self,x,ds,weights):
        S,B=len(ds),len(x)
        h=self.tokens(x)[None].expand(S,-1,-1,-1)
        if not self.bypass:
            for l in range(self.depth):
                w,o=weights[2*l:2*l+2];H=w.shape[-1]//12
                q,k,v=(h@w[:,None]).reshape(S,B,16,H,3,4).permute(4,0,1,3,2,5).unbind(0)
                a=((q@k.transpose(-1,-2))/2).softmax(-1)@v
                a=a*(torch.arange(H)[None,None,:,None,None]<ds[:,l,None,None,None,None])
                h=h+a.transpose(2,3).reshape(S,B,16,H*4)@o[:,None]
        # Global mean or four spatial region means, no learned dense head width.
        h=F.adaptive_avg_pool2d(h.reshape(S*B,4,4,8).permute(0,3,1,2),self.readout).reshape(S,B,-1)
        return (h*weights[-2][:,None]).sum(-1)+weights[-1][:,None]
    def counts(self):
        e=[float(inclusion(q).sum()) for q in self.laws()]
        def n(w):return 128*sum(w)+8*self.readout**2+1
        return dict(expected_active_parameters=n(e),allocated_parameters=n(self.widths))

def main():
    p=argparse.ArgumentParser();p.add_argument("--depth",type=int,choices=[1,2],required=True);p.add_argument("--readout",type=int,choices=[1,2],required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);(tr,va),meta=data();x,y=tr;seed=meta["seed"]
    m=Attention(seed,a.depth,a.readout);initialize(m,"scheduled");opt=check(m,x,y);dual=DualConstraint(target=.15);start=time.perf_counter();trace=[];maxrisk=0.;checks=0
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
        m.bypass=True
        bypass=evaluate(m,va,919191+seed)
        m.bypass=False
        result=dict(attention_bypass_validation=bypass,status="complete",depth=a.depth,readout=a.readout,seed=seed,split=meta["split"],hashes={k:meta["hashes"][k] for k in ("train_sha256","validation_sha256")},test_scored=False,
                    steps=800,trace=trace,train=evaluate(m,tr,555+seed),validation=trace[-1]["validation"],widths=m.widths,**m.counts(),kl=trace[-1]["kl"],
                    max_risk=maxrisk,risk_checks=checks,wall_seconds=time.perf_counter()-start,proposal_probe_ranks=probe["ranks"],
                    notes="Development only: adaptive heads, no FFN, fixed residual stream; allocation-only pilot and no-apply terminal proposal audit; bypass is a frozen-state diagnostic, not retrained baseline.")
    except Exception as e:
        (a.out/"failure.json").write_text(json.dumps(dict(status="failed",depth=a.depth,readout=a.readout,error=repr(e),trace=trace,test_scored=False),indent=2))
        raise
    (a.out/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,allow_nan=False),flush=True)

if __name__=="__main__":main()

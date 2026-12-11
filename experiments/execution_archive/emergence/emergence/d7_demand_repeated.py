"""Locked repeated-block follow-up to D7 adaptive demand development."""
import argparse,inspect,math,json
from pathlib import Path
import numpy as np
import d7_development  # initializes the pinned code/src import paths
import d7_transfer as d7
from d7_demand_frontier import TASKS,fingerprint
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch

BLOCKS=tuple(range(1,11))
def repeated_data(task,block):
    assert block in BLOCKS
    raw=load_digits();x=np.asarray(raw.data,dtype=np.float64);digit=np.asarray(raw.target,dtype=np.int64)
    binary=(digit==9).astype(np.int64)
    raw_hash=fingerprint(x,binary)
    assert raw_hash=="f9d970c0003deaa968a4ff0faec84d5e7c258cdba5bbd7e10b4082f6467b452e"
    split=20262700+block;seed=61070000+block;ids=np.arange(len(digit))
    dev,te=train_test_split(ids,test_size=.20,random_state=split,stratify=binary)
    tr,va=train_test_split(dev,test_size=.20,random_state=split+1,stratify=binary[dev])
    assert np.array_equal(np.sort(np.r_[tr,va,te]),ids)
    scaler=StandardScaler().fit(x[tr]);y=binary if task=="Digits9Strict" else digit%2
    xy=[];hashes={};original={};indices={};counts={}
    for name,ix,key in (("train",tr,"train_sha256"),("validation",va,"validation_sha256"),("test",te,"evaluation_sha256")):
        xx=np.ascontiguousarray(scaler.transform(x[ix]),dtype=np.float64);yy=y[ix].astype(np.float64)
        assert np.isfinite(xx).all() and set(yy)=={0.,1.}
        xy.append((torch.from_numpy(xx),torch.from_numpy(yy)));hashes[key]=fingerprint(xx,yy)
        original[key]=fingerprint(xx,binary[ix].astype(np.float64));indices[name]=ix.tolist();counts[name]=dict(n=len(ix),positive=int(yy.sum()))
    # No NPZ is stored: this digest identifies canonical partition hashes, not archive bytes.
    digest=d7.sha(json.dumps(hashes,sort_keys=True,separators=(",",":")).encode())
    return xy,dict(block=block,seed=seed,split=split,hashes=hashes,original_feature_label_hashes=original,
                   indices=indices,counts=counts,raw_sha256=raw_hash,npz_sha256=digest)


CASES={"A":("CNN","DigitsParity"),"B":("Attention","Digits9Strict")}

def train(job):
    case,block,scale,arm,out=job
    family,task=CASES[case];target=TASKS[task]
    (tr,va,te),md=repeated_data(task,block)
    d7.write(Path(out)/"data_manifest.json",md)
    def demand_data(cache,b):
        assert b==block
        return (tr,va,te),md
    import torch
    from torch.nn import functional as F
    from coordinate_identity import keys
    from diva.model import normal_kl,_inv_softplus
    from diva.multilayer import FLOOR
    from d1_intervention import transform
    from structural_reference import g,monte_carlo_gradients
    import certified_screening as screening
    assert scale in (.1,.5)
    births=[];probes=[];live=None
    def resize_fresh(m,base_resize,opt,widths):
        widths=tuple(widths)
        if widths==m.widths:return base_resize(opt,widths)
        before=m.widths
        old=[torch.cat((keys(s),r[0])) for s,r in zip(m.shapes(before),m.retired)]
        opt=base_resize(opt,widths)
        n=0;k=0.
        with torch.no_grad():
            for j,(s,a,b) in enumerate(zip(m.shapes(widths),m.mu,m.rho)):
                mask=(~torch.isin(keys(s),old[j])).reshape(s)
                n+=int(mask.sum())
                if mask.any():
                    assert torch.all(a[mask]==0)
                    torch.testing.assert_close((F.softplus(b)+FLOOR)[mask],torch.full_like(a[mask],.1))
                    if scale!=.1:b[mask]=_inv_softplus(scale-FLOOR)
                    k+=float(normal_kl(a[mask],F.softplus(b[mask])+FLOOR).sum())
        expected=n*.5*(scale**2-1-2*math.log(scale))
        assert abs(k-expected)<1e-8*max(1,n)
        if live is not None and n:
            births.append(dict(step=getattr(live,"risk_step",0),context="live" if m is live else "proposal_copy",
                              old=list(before),new=list(widths),fresh=n,initial_kl=k))
        return opt

    def probe_step(original):
        def wrapped(m,opt,dual,x,y,n,seed,t):
            if t in (1,20,100,200) or t%400==0:
                ps=(m.rate_mu,m.rate_rho)
                def vec(v):
                    gs=torch.autograd.grad(v,ps,allow_unused=True)
                    return torch.cat([torch.zeros_like(p).flatten() if z is None else z.detach().flatten() for p,z in zip(ps,gs)])
                kd=[normal_kl(a,F.softplus(b)+FLOOR).detach() for a,b in zip(m.mu,m.rho)][:-1]
                gradients={a:vec(m.weighted(transform(kd,a,m.seed))) for a in d7.ARMS}
                latent=vec(m.costs()[0])
                fit,sur=monte_carlo_gradients.components(m,x,y,seed,8,8,
                    lambda z,y:F.binary_cross_entropy_with_logits(z,y.expand_as(z),reduction="none"))
                predictive=vec(dual.multiplier*n*sur)
                expected=latent+gradients[m.arm]+predictive
                def vals(v):return v.tolist()
                with torch.no_grad():
                    q=torch.stack([d7_law(m,i) for i in range(m.depth)])
                    realized=m.laws()
                    row=dict(step=t,widths=list(m.widths),rate_mu=m.rate_mu.tolist(),
                       rate_sigma=(F.softplus(m.rate_rho)+FLOOR).tolist(),
                       law=q.tolist(),entropy=(-torch.special.xlogy(q,q).sum(-1)).tolist(),
                       realized_entropy=[float(-torch.special.xlogy(v,v).sum()) for v in realized],
                       multiplier=dual.multiplier,ema=dual.ema,sampled_nll=float(fit),
                       gradients={a:vals(v) for a,v in gradients.items()},latent_gradient=vals(latent),
                       predictive_gradient=vals(predictive),expected_total_gradient=vals(expected),
                       differences={a:float((gradients["full"]-gradients[a]).norm()) for a in d7.ARMS[1:]})
                ret=original(m,opt,dual,x,y,n,seed,t)
                actual=torch.cat([p.grad.detach().flatten() for p in ps])
                torch.testing.assert_close(actual,expected,rtol=1e-7,atol=1e-8)
                row["actual_total_gradient"]=vals(actual)
                probes.append(row)
                return ret
            return original(m,opt,dual,x,y,n,seed,t)
        return wrapped
    def d7_law(m,i):
        from diva.model import log_width_mass
        return log_width_mass(m.cuts(96),m.rate_mu[i],F.softplus(m.rate_rho[i])+FLOOR).exp()
    # Reuse the exact D7 training/repair/proposal schedule, with narrowly asserted
    # source replacements. The disposable realizations inherit the same resize method.
    src=inspect.getsource(d7.train)
    src=d7.replace(src,"def train(job):","def adapted(job):")
    src=d7.replace(src,"epsilon=.15,hashes=", "epsilon=target,hashes=")
    src=d7.replace(src,'"no_rb",.15))','"no_rb",target))')
    src=d7.replace(src,"    class Chunked(base):","    class Chunked(base):\n        def resize(self,opt,widths):\n            return resize_fresh(self,super().resize,opt,widths)")
    src=d7.replace(src,"    m=Chunked(seed,depth,2,cap);m.arm=arm","    m=Chunked(seed,depth,2,cap);m.arm=arm\n    set_live(m)")
    src=d7.replace(src,"    monte_carlo_gradients.install(g,8,8,True)","    monte_carlo_gradients.install(g,8,8,True)\n    g.ablated_step=probe_step(g.ablated_step)")
    def set_live(m):
        nonlocal live
        live=m
    ns=dict(d7.__dict__,resize_fresh=resize_fresh,set_live=set_live,probe_step=probe_step,
            TASK=task,target=target,get_data=demand_data)
    exec(compile(src,"<D7 birth-scale development adapter>","exec"),ns)
    ns["adapted"]((family,block,arm,8000,".",out))
    folder=Path(out)
    p=folder/"endpoints"/f"{family}-{block}-{arm}.json"
    endpoint=json.loads(p.read_text())
    assert endpoint["block"]==block and endpoint["seed"]==md["seed"] and endpoint["split"]==md["split"]
    assert endpoint["test_scored"]==(endpoint["status"]=="complete")
    assert endpoint["epsilon"]==target and endpoint["task"]==task and endpoint["hashes"]==md["hashes"]
    endpoint.update(birth_scale=scale,diagnostic_protocol="D7-demand-repeated-v1",case=case,
                    original_feature_label_hashes=md["original_feature_label_hashes"],
                    npz_sha256_note="canonical partition-hash manifest digest; not NPZ archive bytes")
    if endpoint["status"]=="complete":
        raw=folder/"raw"/arm/f"{task}_{md['seed']}_no_rb_8000.json"
        record=json.loads(raw.read_text())
        assert record["task"]==task and record["predictive_constraint"]==target
        assert record["hashes"]==md["hashes"] and record["test_scored"] and record["evaluation_partition"]=="reserved_test"
        assert all(v["epsilon"]==target for v in record["constraint_trace"])
        endpoint["train_feasible"]=endpoint["train"]["conditional_nll"]<=target
        endpoint["validation_feasible"]=endpoint["validation"]["nll"]<=target+.015
        endpoint["test_feasible"]=endpoint["test"]["nll"]<=target+.015
        endpoint["joint_feasible"]=endpoint["train_feasible"] and endpoint["test_feasible"]
        endpoint["train_validation_feasible"]=endpoint["train_feasible"] and endpoint["validation_feasible"]
        assert len(probes)==24
        assert endpoint["step_violations"]==0 and endpoint["max_risk"]<=.01+1e-12
        assert len({r["step"] for r in probes})==len(probes)
    d7.write(p,endpoint)
    d7.write(folder/"diagnostics.json",dict(protocol="D7-demand-repeated-v1",case=case,task=task,epsilon=target,hashes=md["hashes"],family=family,scale=scale,
        arm=arm,block=block,test_scored=endpoint["test_scored"],status=endpoint["status"],births=births,gradient_probes=probes))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--case",choices=tuple(CASES),required=True)
    p.add_argument("--block",type=int,choices=BLOCKS,required=True)
    p.add_argument("--scale",type=float,choices=(.1,.5),required=True)
    p.add_argument("--arm",choices=d7.ARMS,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    train((a.case,a.block,a.scale,a.arm,str(a.out.resolve())))
if __name__=="__main__":main()

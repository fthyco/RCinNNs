"""BP1: independent structured spike-and-slab pruning reference."""
import argparse,importlib.util,sys,json,math,copy,time,traceback
from pathlib import Path
from statistics import median,mean
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("bp_p1",ROOT/"experiments/contribution_isolation/run.py")
p1=importlib.util.module_from_spec(spec);sys.modules[spec.name]=p1;spec.loader.exec_module(p1)
import torch
from torch import nn
from torch.nn import functional as F
from diva.model import normal_kl
from diva.multilayer import generator
from diva.optimization import DualConstraint
from predictive_evaluation import metrics
TARGET=.15;TOL=.015
CONFIGS={"w24_p01":(24,.1),"w24_p05":(24,.5),"w48_p01":(48,.1),"w48_p05":(48,.5)}
THRESHOLDS=(.25,.5,.75)
def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
def count(w):return 2*w[0]+w[0]*w[1]+w[1]*w[2]+w[2]
class Net(nn.Module):
    def __init__(self,w,prior,seed):
        super().__init__();self.w=w;self.prior=prior
        g=generator(seed)
        shapes=[(2,w),(w,),(w,w),(w,),(w,w),(w,),(w,),()]
        self.mu=nn.ParameterList([nn.Parameter(.25*torch.randn(s,generator=g,dtype=torch.float64)) for s in shapes])
        self.rho=nn.ParameterList([nn.Parameter(torch.full_like(v,math.log(math.expm1(.1)))) for v in self.mu])
        self.gates=nn.Parameter(torch.full((3,w),math.log(9.),dtype=torch.float64))
    def prob(self):return self.gates.sigmoid()
    def draws(self,seed,S):
        g=generator(seed)
        return [a+F.softplus(b)*torch.randn((S,*a.shape),dtype=a.dtype,generator=g) for a,b in zip(self.mu,self.rho)]
    def mask(self,seed,S):
        return (torch.rand((S,3,self.w),generator=generator(seed),dtype=self.gates.dtype)<self.prob().detach()).double()
    def kl(self):
        q=self.prob()
        kg=(q*(F.logsigmoid(self.gates)-math.log(self.prior))+(1-q)*(F.logsigmoid(-self.gates)-math.log1p(-self.prior))).sum()
        k=[normal_kl(a,F.softplus(b)) for a,b in zip(self.mu,self.rho)]
        kw=sum((k[2*i]*q[i]*(q[i-1][:,None] if i else 1)).sum()+(k[2*i+1]*q[i]).sum() for i in range(3))+(k[-2]*q[-1]).sum()+k[-1]
        return kg,kw
    def forward(self,x,m,w):
        h=x[None].expand(len(m),-1,-1)
        for i in range(3):h=(torch.bmm(h,w[2*i])+w[2*i+1][:,None,:]).relu()*m[:,i,None,:]
        return (h*w[-2][:,None,:]).sum(-1)+w[-1][:,None]
    def hard(self,threshold):return (self.prob()>=threshold).double()
@torch.no_grad()
def evaluate(m,xy,seed,threshold=None,S=128):
    x,y=xy;pr=torch.zeros_like(y);conditional=0.
    for i in range(0,S,8):
        k=min(8,S-i);mask=m.mask(seed+800000+i,k) if threshold is None else m.hard(threshold).expand(k,-1,-1)
        z=m(x,mask,m.draws(seed+i,k));pr+=z.sigmoid().sum(0)/S
        conditional+=float(F.binary_cross_entropy_with_logits(z,y.expand_as(z),reduction="sum"))/(S*len(y))
    return metrics(pr,y,conditional)
def preflight():
    m=Net(3,.5,42);q=m.prob();a,b=m.kl()
    exact=torch.distributions.kl_divergence(torch.distributions.Bernoulli(probs=q),torch.distributions.Bernoulli(probs=torch.full_like(q,.5))).sum()
    torch.testing.assert_close(a,exact)
    # Analytic inclusion weights agree with enumerated product probabilities.
    k=[normal_kl(x,F.softplus(y)) for x,y in zip(m.mu,m.rho)]
    expected=0.
    for i in range(1<<9):
        z=torch.tensor([(i>>j)&1 for j in range(9)],dtype=q.dtype).reshape_as(q)
        mass=torch.where(z.bool(),q,1-q).prod()
        kw=sum((k[2*l]*z[l]*(z[l-1][:,None] if l else 1)).sum()+(k[2*l+1]*z[l]).sum() for l in range(3))+(k[-2]*z[-1]).sum()+k[-1]
        expected=expected+mass*kw
    torch.testing.assert_close(b,expected)
    assert all(torch.isfinite(v).all() for v in torch.autograd.grad(a+b,list(m.parameters())))
def train_prune(splits,seed,steps,config,keep):
    w,p=CONFIGS[config];m=Net(w,p,seed);x,y=splits[0];n=len(y)
    opt=torch.optim.Adam([dict(params=m.mu,lr=.005),dict(params=m.rho,lr=.003),dict(params=[m.gates],lr=.007)])
    dual=DualConstraint(target=TARGET);rows=[];models=[];S=8;work=0
    for t in range(1,steps+1):
        ids=torch.randperm(n,generator=generator(seed+300000+t))[:32];xx,yy=x[ids],y[ids];s=8000000+seed+t
        opt.zero_grad(set_to_none=True);z=m.mask(s+13859,S)
        loss=F.binary_cross_entropy_with_logits(m(xx,z,m.draws(s,S)),yy.expand(S,-1),reduction="none").mean(1)
        d=loss.detach();baseline=(d.sum()-d)/(S-1)
        logp=(z*F.logsigmoid(m.gates)+(1-z)*F.logsigmoid(-m.gates)).sum((1,2))
        score=((d-baseline)*logp).mean();fit=loss.mean()
        obj=dual.multiplier*n*(fit+score-score.detach())+sum(m.kl())
        aux=0
        if dual.ema is None or dual.ema>dual.target:
            a=F.binary_cross_entropy_with_logits(m(xx,torch.ones((4,3,w),dtype=xx.dtype),m.draws(s+981231,4)),yy.expand(4,-1))
            obj=obj+.1*dual.multiplier*n*(a-a.detach());aux=4
        obj.backward()
        if not torch.isfinite(obj) or any(v.grad is None or not torch.isfinite(v.grad).all() for v in m.parameters()):raise FloatingPointError("nonfinite")
        opt.step();dual.observe_train_nll(float(fit.detach()));work+=len(ids)*(S+aux)*count([w]*3)
        if t%400==0:
            with torch.no_grad():
                post=evaluate(m,splits[1],919191+seed)
                prob=m.prob();kg,kw=m.kl();expected=count(prob.sum(1).tolist())
                for threshold in THRESHOLDS:
                    widths=m.hard(threshold).sum(1).int().tolist();v=evaluate(m,splits[1],919191+seed,threshold)
                    rows.append(dict(step=t,threshold=threshold,connections=count(widths),widths=widths,nll=v["nll"],accuracy=v["accuracy"],posterior_validation=post,expected_connections=expected,training_dense_connections=count([w]*3),gate_kl=float(kg),weight_kl=float(kw),work_proxy=work,lambda_next=dual.multiplier))
            if keep:models.append(copy.deepcopy(m))
    return rows,models,dict(train=evaluate(m,splits[0],555+seed),dense_training_connections=count([w]*3),forward_proxy=work)
def select(rows):
    eligible=[r for r in rows if r["nll"]<=TARGET]
    return min(eligible,key=lambda r:(r["connections"],r["nll"],r["step"],r.get("threshold",0))) if eligible else None
def run(a):
    if a.phase=="smoke":assert a.block==1;data_seed,seed,steps=14007999,9599,800
    elif a.phase=="development":assert 1<=a.block<=2;data_seed,seed,steps=14008000+a.block,9600+a.block,32000
    else:assert 1<=a.block<=5;data_seed,seed,steps=14009000+a.block,9700+a.block,32000
    cfg=a.config
    if a.phase=="confirmation":
        assert a.lock and cfg is None
        lock=json.loads(a.lock.read_text());assert lock["protocol"]=="BP1-v1" and lock["test_scored"] is False
        cfg=lock["config"] if a.arm=="prune" else None
    assert (cfg in CONFIGS) if a.arm=="prune" else (cfg is None)
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(seed)
    meta=dict(protocol="BP1-v1",phase=a.phase,arm=a.arm,config=cfg,block=a.block,data_seed=data_seed,model_seed=seed,steps=steps,test_scored=False)
    start=time.perf_counter()
    try:
        preflight();splits=p1.p.spiral_block(data_seed)
        hashes={k:p1.p.dataset_fingerprint(*v) for k,v in zip(("train_sha256","validation_sha256","evaluation_sha256"),splits)}
        keep=a.phase=="confirmation";p1.TARGET=TARGET
        if a.arm=="rcl":rows,models,details=p1.train_rcl(splits,hashes,seed,steps,out/"native",False,keep)
        else:rows,models,details=train_prune(splits,seed,steps,cfg,keep)
        choice=select(rows);record=dict(meta,status="completed",hashes=hashes,rows=rows,selected=choice,details=details,wall_seconds=time.perf_counter()-start)
        write(out/"selection.json",record)
        if keep:
            def score(r):
                if r is None:return None
                m=models[r["step"]//400-1]
                if a.arm=="rcl":return p1.tss.score("rcl",m,splits[2],seed)
                return evaluate(m,splits[2],970000+seed,r["threshold"],256)
            record.update(test_scored=True,selected_test=score(choice),terminal_test=score(rows[-1]))
            if a.arm=="prune":
                record["selected_unpruned_posterior_test"]=None if choice is None else evaluate(models[choice["step"]//400-1],splits[2],970000+seed,None,256)
        write(out/"record.json",record)
        print("BP1_RECORD",json.dumps({**meta,"selected":choice,"status":"completed"}),flush=True)
    except Exception as e:
        write(out/"failure.json",dict(meta,status="failed",error=repr(e),traceback=traceback.format_exc()));raise
def load_records(root,phase):
    records={}
    for f in root.rglob("record.json"):
        r=json.loads(f.read_text())
        if r["phase"]!=phase:continue
        assert r["protocol"]=="BP1-v1"
        k=(r["block"],r["arm"],r["config"]);assert k not in records;records[k]=r
    return records
def lock(a):
    rec=load_records(a.records,"development")
    assert set(rec)=={(b,"prune",c) for b in (1,2) for c in CONFIGS}|{(b,"rcl",None) for b in (1,2)}
    assert all(not r["test_scored"] for r in rec.values())
    for b in (1,2):assert all(r["hashes"]==rec[b,"rcl",None]["hashes"] for k,r in rec.items() if k[0]==b)
    def rank(c):
        v=[rec[b,"prune",c]["selected"] for b in (1,2)];v=[x for x in v if x]
        return (-len(v),median(x["connections"] for x in v) if v else float("inf"),mean(x["nll"] for x in v) if v else float("inf"),c)
    cfg=min(CONFIGS,key=rank)
    write(a.out,dict(protocol="BP1-v1",config=cfg,test_scored=False,eligible_development_blocks=-rank(cfg)[0],development_records=len(rec),ranking=[dict(config=c,eligible=-rank(c)[0]) for c in sorted(CONFIGS,key=rank)]))
def summarize(a):
    rec=load_records(a.records,"confirmation");rows=[]
    cfg=json.loads(a.lock.read_text())["config"]
    for b in range(1,6):
        l,r=rec.get((b,"rcl",None)),rec.get((b,"prune",cfg))
        row=dict(block=b,success=False,arms={k:None if z is None else {i:z[i] for i in ("selected","selected_test","terminal_test","details","wall_seconds")} for k,z in (("rcl",l),("prune",r))})
        if l and r:
            assert l["hashes"]==r["hashes"] and l["test_scored"] and r["test_scored"]
            if l["selected"] and r["selected"]:
                x,y=l["selected"],r["selected"];tx,ty=l["selected_test"],r["selected_test"]
                row.update(reduction=1-x["connections"]/max(1,y["connections"]),nll_gap=tx["nll"]-ty["nll"],success=max(tx["nll"],ty["nll"])<=TARGET+TOL and tx["nll"]-ty["nll"]<=TOL and x["connections"]<y["connections"])
            row["prune_unpruned_posterior_test"]=r["selected_unpruned_posterior_test"]
        rows.append(row)
    eligible=[r for r in rows if "reduction" in r]
    write(a.out,dict(protocol="BP1-v1",config=cfg,expected=10,completed=len(rec),successes=sum(r["success"] for r in rows),denominator=5,jointly_eligible=len(eligible),median_reduction=median(r["reduction"] for r in eligible) if eligible else None,mean_nll_gap=mean(r["nll_gap"] for r in eligible) if eligible else None,blocks=rows,failures=[json.loads(f.read_text()) for f in a.records.rglob("failure.json")]))
    if len(rec)!=10:raise SystemExit("incomplete matrix")
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="cmd",required=True)
    a=sub.add_parser("run");a.add_argument("--phase",choices=("smoke","development","confirmation"),required=True);a.add_argument("--arm",choices=("rcl","prune"),required=True);a.add_argument("--config",choices=CONFIGS);a.add_argument("--block",type=int,default=1);a.add_argument("--lock",type=Path);a.add_argument("--out",type=Path,required=True);a.set_defaults(fn=run)
    a=sub.add_parser("lock");a.add_argument("--records",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a.set_defaults(fn=lock)
    a=sub.add_parser("summarize");a.add_argument("--records",type=Path,required=True);a.add_argument("--lock",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a.set_defaults(fn=summarize)
    a=p.parse_args();a.fn(a)

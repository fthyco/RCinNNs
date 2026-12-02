"""Independent fixed Bayesian reference, not a comparable augmented structural KL."""
import sys, time, math, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import corrective as c
import torch
from torch.nn import functional as F
from coordinate_identity import Model
from diva.multilayer import CoordinateAdam, FLOOR, DualConstraint, generator
from diva.model import normal_kl

def run(a):
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);c.c.o.install('fused');data,p,clean,_,meta=c.make(a);x,y=data[0];w=tuple(map(int,a.initial.split(',')));w=w*3 if len(w)==1 else w;model=Model(a.seed,w[0],96)
    if w!=model.widths:
        model.resize(model.optimizer(),w)
        import coordinate_identity as identity
        with torch.no_grad():
            for j,v in enumerate(model.mu[:-1]):v.copy_(.25*identity.noise(a.seed+910000,j,tuple(v.shape),1)[0])
    def laws():
        q=[torch.zeros(k,dtype=torch.float64) for k in w]
        for v in q:v[-1]=1.
        return q
    model.laws=laws;opt=CoordinateAdam([dict(params=model.mu,lr=.005),dict(params=model.rho,lr=.003)]);dual=DualConstraint(target=a.epsilon);ds=torch.tensor(w).expand(8,-1);unit=2*w[0]+sum(i*j for i,j in zip(w,w[1:]))+w[-1];trace=[];start=time.perf_counter()
    def kl():return sum(normal_kl(i,F.softplus(j)+FLOOR).sum() for i,j in zip(model.mu,model.rho))
    for t in range(1,a.steps+1):
        ids=torch.randperm(len(y),generator=generator(a.seed+300000+t))[:32];opt.zero_grad(set_to_none=True);z=model.logits(x[ids],ds,model.draws(8000000+a.seed+t,8));loss=F.binary_cross_entropy_with_logits(z,y[ids].expand_as(z));obj=dual.multiplier*len(y)*loss+kl();obj.backward();opt.step();dual.observe_train_nll(float(loss.detach()))
        if t%400==0 or t==a.steps:
            val,_=c.evaluate(model,data[1],data[1][1],data[1][1],128,a.eval_seed+700000);trace.append(dict(step=t,validation=val,parameter_kl=float(kl().detach()),multiplier=dual.multiplier,ema=dual.ema,work=t*32*8*unit));print(t,val['conditional_nll'],flush=True)
    pop,_=c.evaluate(model,data[2],p,clean,a.mc,a.eval_seed);train,_=c.evaluate(model,data[0],y,y,a.mc,a.eval_seed+500000);result=dict(method='fixed_bayesian_diagnostic',widths=w,physical_connections=unit,parameter_kl=float(kl().detach()),population=pop,train_independent=train,epsilon=a.epsilon,steps=a.steps,work=a.steps*32*8*unit,wall_seconds=time.perf_counter()-start,hashes=data[3],trace=trace,status='completed_feasible' if max(pop['conditional_nll'],train['conditional_nll'])<=a.epsilon else 'predictively_infeasible');c.atomic_json(out/'summary.json',result);torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),widths=w,dual=vars(dual),hashes=data[3]),out/'checkpoint.pt')
if __name__=='__main__':run(c.parser().parse_args())

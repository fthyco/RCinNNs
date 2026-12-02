"""Fixed Bayesian warm-start diagnostic using constructive same-family witness means."""
import sys,math,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'representational_complexity'))
import corrective as c
from reference_solver import load_model
import torch
from torch.nn import functional as F
from diva.multilayer import CoordinateAdam, FLOOR, DualConstraint, generator
from diva.model import normal_kl

def main():
    p=c.parser();p.add_argument('--start',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);data,prob,clean,_,_=c.make(a);ck=torch.load(a.start,weights_only=False);assert ck['hashes']==data[3];c.c.o.install('fused');c.c.RefModel.formulation='latent';m=load_model(ck,a);w=m.widths
    def laws():
        q=[torch.zeros(k,dtype=torch.float64) for k in w]
        for v in q:v[-1]=1.
        return q
    m.laws=laws;opt=CoordinateAdam([dict(params=m.mu,lr=.005),dict(params=m.rho,lr=.003)]);dual=DualConstraint(target=a.epsilon);ds=torch.tensor(w).expand(8,-1);x,y=data[0];trace=[];start=time.perf_counter()
    def kl():return sum(normal_kl(v,F.softplus(r)+FLOOR).sum() for v,r in zip(m.mu,m.rho))
    for t in range(1,a.steps+1):
        ids=torch.randperm(len(y),generator=generator(a.seed+300000+t))[:32];opt.zero_grad(set_to_none=True);z=m.logits(x[ids],ds,m.draws(8000000+a.seed+t,8));loss=F.binary_cross_entropy_with_logits(z,y[ids].expand_as(z));obj=dual.multiplier*len(y)*loss+kl();obj.backward();opt.step();dual.observe_train_nll(float(loss.detach()))
        if t%400==0 or t==a.steps:
            val,_=c.evaluate(m,data[1],data[1][1],data[1][1],128,a.eval_seed+700000);trace.append(dict(step=t,validation=val,parameter_kl=float(kl().detach()),multiplier=dual.multiplier,ema=dual.ema));print(t,val['conditional_nll'],flush=True)
    pop,pred=c.evaluate(m,data[2],prob,clean,a.mc,a.eval_seed);train,_=c.evaluate(m,data[0],y,y,a.mc,a.eval_seed+500000);r=dict(method='fixed_bayesian_warm_constructive',config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},widths=w,train=train,population=pop,parameter_kl=float(kl().detach()),trace=trace,hashes=data[3],wall_seconds=time.perf_counter()-start,work=a.steps*32*8*(2*w[0]+w[0]*w[1]+w[1]*w[2]+w[2]),status='completed_feasible' if max(train['conditional_nll'],pop['conditional_nll'])<=a.epsilon else 'predictively_infeasible');c.atomic_json(out/'summary.json',r);torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),dual=vars(dual),widths=w,hashes=data[3]),out/'checkpoint.pt')
if __name__=='__main__':main()

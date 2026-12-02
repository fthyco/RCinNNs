"""Independent same-family projected-dual solver with explicit forward-work cap.
Identical structural/weight prior, width map, risk, likelihood; not Stable.
"""
import sys,time,math,hashlib,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'representational_complexity'))
import corrective as c
from quality import validate_pin
import torch
from torch.nn import functional as F
from diva.multilayer import generator,inclusion

def main():
    p=c.parser();p.add_argument('--work-cap',type=int,required=True);p.add_argument('--dual-lr',type=float,default=.07);p.add_argument('--initial-dual',type=float,default=1.);a=p.parse_args();validate_pin();assert a.scale is None and a.initial=='2' and a.posterior=='reference';torch.set_num_threads(1);c.c.o.install('fused');c.c.RefModel.formulation='latent';a.out.mkdir(parents=True,exist_ok=False);data,prob,clean,_,meta=c.make(a);cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()};c.atomic_json(a.out/'config.json',cfg);m=c.c.RefModel(a.seed,2,96);m.mode='scheduled';c.c.g.initialize(m,'scheduled');opt=m.optimizer();m.risk_seed=a.seed;opt=m.enforce(opt);x,y=data[0];n=len(y);lam=a.initial_dual;ema=None;work=0;trace=[];maxrisk=m.risk();t=0;start=time.perf_counter();cpu_start=time.process_time();evaluation_cpu=0.;risk_checks=1;reason='update_cap'
    def cost():
        w=m.widths;return 32*8*(2*w[0]+w[0]*w[1]+w[1]*w[2]+w[2])
    def snapshot():
        nonlocal evaluation_cpu
        s=time.process_time();val,_=c.evaluate(m,data[1],data[1][1],data[1][1],128,a.eval_seed+700000);evaluation_cpu+=time.process_time()-s;q=m.laws();e=[float(inclusion(v).sum()) for v in q];w=m.widths;return dict(step=t,validation=val,joint_kl=float(sum(m.costs()).detach()),expected_connections=2*e[0]+e[0]*e[1]+e[1]*e[2]+e[2],physical_connections=2*w[0]+w[0]*w[1]+w[1]*w[2]+w[2],widths=w,risk=m.risk(),multiplier=lam,ema=ema,work=work)
    trace.append(snapshot())
    try:
        for tnext in range(1,a.steps+1):
            unit=cost()
            if work+unit>a.work_cap:reason='work_cap';break
            t=tnext;ids=torch.randperm(n,generator=generator(a.seed+300000+t))[:32];opt.zero_grad(set_to_none=True);fit,score=c.c.monte_carlo_gradients.components(m,x[ids],y[ids],8000000+a.seed+t,8,8,lambda z,y:F.binary_cross_entropy_with_logits(z,y.expand_as(z),reduction='none'));obj=lam*n*(fit+score-score.detach())+sum(m.costs());obj.backward();assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters());opt.step();v=float(fit.detach());ema=v if ema is None else .9*ema+.1*v;lam=min(100.,max(0.,lam+a.dual_lr*(ema-a.epsilon)));m.risk_step=t;opt=m.enforce(opt);maxrisk=max(maxrisk,m.risk());risk_checks+=1;work+=unit
            if t%400==0:
                trace.append(snapshot());print(t,trace[-1]['joint_kl'],trace[-1]['validation']['conditional_nll'],work,flush=True)
        final=snapshot();trace.append(final);s=time.process_time();pop,_=c.evaluate(m,data[2],prob,clean,a.mc,a.eval_seed);tr,_=c.evaluate(m,data[0],y,y,a.mc,a.eval_seed+500000);val,_=c.evaluate(m,data[1],data[1][1],data[1][1],a.mc,a.eval_seed+700000);evaluation_cpu+=time.process_time()-s;final['validation']=val
        status='completed_feasible' if max(tr['conditional_nll'],pop['conditional_nll'])<=a.epsilon and maxrisk<=.01+1e-12 else 'predictively_infeasible';r=dict(method='fresh_same_family_projected_dual_budget',config=cfg,final=final,train=tr,population=pop,trace=trace,hashes=data[3],status=status,actual_updates=t,work_cap=a.work_cap,work=work,proposal_work=0,aux_work=0,stop_reason=reason,work_utilization=work/a.work_cap,max_risk=maxrisk,risk_checks=risk_checks,wall_seconds=time.perf_counter()-start,total_cpu_seconds=time.process_time()-cpu_start,evaluation_cpu_seconds=evaluation_cpu);c.atomic_json(a.out/'summary.json',r);torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),archive=m.retired,widths=m.widths,dual={'multiplier':lam,'ema':ema},hashes=data[3],base=c.BASE,config=cfg,step=t),a.out/'checkpoint.pt')
    except Exception as e:
        c.atomic_json(a.out/'status.json',dict(status='representation_infeasible' if isinstance(e,c.c.RepresentationInfeasible) else 'implementation_failure',step=t,reason=str(e),work=work));raise
if __name__=='__main__':main()

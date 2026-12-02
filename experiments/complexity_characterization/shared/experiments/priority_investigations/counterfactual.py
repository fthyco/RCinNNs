"""Matched terminal-state diagnostic: paired continuation kernel, not native extended horizon."""
import sys,math,json,time,copy
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'representational_complexity'))
import corrective as c
from reference_solver import load_model
import torch
from torch.nn import functional as F

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('checkpoint',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--mc',type=int,default=128);a=p.parse_args();a.out.mkdir(exist_ok=False,parents=True);torch.set_num_threads(1);ck=torch.load(a.checkpoint,weights_only=False);cfg=SimpleNamespace(**ck['config']);data,prob,clean,_,_=c.make(cfg);assert ck['hashes']==data[3];c.c.o.install('fused');c.c.RefModel.formulation='latent';counters=c.c.monte_carlo_gradients.install(c.c.g,8,8,True);pr=ck['loop']['proposals'][-1];assert pr['step']==ck['step'] and not pr['accepted'];candidates=sorted(pr['candidates'],key=lambda r:-r['gain']);assert len(candidates)>=2;lam=math.exp(ck['dual']['log_lambda']);n=len(data[0][1]);x,y=data[0];rows=[]
    for arm in ['continue','threshold_winner','rejected','fixed_posterior','allocate_only']:
        start=time.perf_counter();m=load_model(ck,cfg);opt=m.optimizer();opt.load_state_dict(ck['optimizer']);dual=c.c.g.DualConstraint(target=cfg.epsilon);vars(dual).update(ck['dual']);m.risk_seed=cfg.seed;m.risk_step=ck['step'];
        for group,saved in zip(opt.param_groups,ck['optimizer']['param_groups']):
            for param,key in zip(group['params'],saved['params']):
                if key in ck['optimizer']['state']:opt.state[param]={k:v.clone() if torch.is_tensor(v) else v for k,v in ck['optimizer']['state'][key].items()}
        candidate=candidates[0 if arm=='threshold_winner' else 1] if arm in ('threshold_winner','rejected') else None
        if candidate:
            assert candidate['evaluation_risk']<=.01+1e-12
            with torch.no_grad():m.rate_mu.copy_(torch.tensor(candidate['mu'],dtype=torch.float64));m.rate_rho.copy_(torch.tensor(candidate['rho'],dtype=torch.float64))
            opt.state.pop(m.rate_mu,None);opt.state.pop(m.rate_rho,None);opt=m.resize(opt,tuple(pr['evaluated_widths']))
        elif arm=='allocate_only':opt=m.resize(opt,tuple(pr['evaluated_widths']))
        opt=m.enforce(opt);fixed=[m.rate_mu.detach().clone(),m.rate_rho.detach().clone()];work=0;maxrisk=m.risk()
        for h in range(1,1001):
            t=ck['step']+h;m.risk_step=t;ids=torch.randperm(n,generator=c.c.g.g3.generator(cfg.seed+300000+t))[:32];work+=c.c.g.ablated_step(m,opt,dual,x[ids],y[ids],n,8000000+cfg.seed+t,t)
            if arm=='fixed_posterior':
                with torch.no_grad():m.rate_mu.copy_(fixed[0]);m.rate_rho.copy_(fixed[1]);opt.state.pop(m.rate_mu,None);opt.state.pop(m.rate_rho,None)
            opt=m.enforce(opt);maxrisk=max(maxrisk,m.risk())
            if h in [20,100,400,1000]:
                val,_=c.evaluate(m,data[1],data[1][1],data[1][1],a.mc,4910001);pop,_=c.evaluate(m,data[2],prob,clean,a.mc,4910002);k=float(sum(m.costs()).detach());rows.append(dict(arm=arm,h=h,candidate=candidate['name'] if candidate else None,gain=candidate['gain'] if candidate else None,validation=val['conditional_nll'],population=pop['conditional_nll'],joint_kl=k,objective=lam*n*val['conditional_nll']+k,native_multiplier=dual.multiplier,common_multiplier=lam,work=work,max_risk=maxrisk,widths=m.widths,wall=time.perf_counter()-start));print(arm,h,rows[-1]['objective'],flush=True)
    for r in rows:r['value']=next(v['objective'] for v in rows if v['arm']=='continue' and v['h']==r['h'])-r['objective']
    c.atomic_json(a.out/'counterfactual.json',rows)
if __name__=='__main__':main()

"""P21.C fixed planned horizon budget-stop diagnostic; don't relabel short run as native full run."""
import sys,inspect,hashlib,math,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'representational_complexity'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import corrective as c
from reference_solver import load_model
from quality import validate_pin
import torch

def main():
    p=c.parser();p.add_argument('--work-target',type=int,default=0);a=p.parse_args();validate_pin();assert a.steps==8000 and a.scale==2048 and (a.stop_after>0 or a.work_target>0)
    if a.work_target:
        src=inspect.getsource(c.run);expr='(a.work_target>0 and L["work"]+L["pw"]>=a.work_target)';src=c.replace(src,'if t==a.steps or t==a.stop_after or t%1000==0:',f'if t==a.steps or t==a.stop_after or t%1000==0 or {expr}:');src=c.replace(src,'if t==a.stop_after:raise InterruptedError',f'if t==a.stop_after or {expr}:raise InterruptedError');exec(compile(src,'<budget stop adapter>','exec'),c.__dict__)
    c.run(a)
    ck=torch.load(a.out/'checkpoint.pt',weights_only=False);m=load_model(ck,a);data,prob,clean,_,_=c.make(a);assert ck['hashes']==data[3];pop,_=c.evaluate(m,data[2],prob,clean,a.mc,a.eval_seed);tr,_=c.evaluate(m,data[0],data[0][1],data[0][1],a.mc,a.eval_seed+500000);w=ck['loop']['work'];pw=ck['loop']['pw'];risk=m.risk();r=dict(method='planned_8000_budget_stop',config=ck['config'],steps=ck['step'],train=tr,population=pop,joint_kl=float(sum(m.costs()).detach()),work=w,proposal_work=pw,total_work_proxy=w+pw,work_target=a.work_target,overshoot=w+pw-a.work_target if a.work_target else None,expected_passes=ck['step']*32/a.n,risk=risk,step_risk_checks=ck['loop']['step_checks'],step_violations=ck['loop']['step_viol'],status='completed_feasible' if max(tr['conditional_nll'],pop['conditional_nll'])<=a.epsilon and risk<=.01+1e-12 else 'predictively_infeasible');c.atomic_json(a.out/'budget_summary.json',r)
if __name__=='__main__':main()

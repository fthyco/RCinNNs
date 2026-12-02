"""Validation-selected, common-pool empirical frontier. No global-optimality claim."""
import sys,json,csv,argparse,math
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'representational_complexity'))
import corrective as c
from reference_solver import load_model
import torch

def main():
    p=argparse.ArgumentParser();p.add_argument('--registry',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--mc',type=int,default=1024);a=p.parse_args();a.out.mkdir(exist_ok=False,parents=True);torch.set_num_threads(1);c.c.o.install('fused');c.c.RefModel.formulation='latent';registry=json.loads(a.registry.read_text());rows=[];states={}
    for item in registry:
        path=Path(item['checkpoint']);ck=torch.load(path,weights_only=False);cfg=SimpleNamespace(**ck['config']);data,prob,clean,_,_=c.make(cfg);assert ck['hashes']==data[3];m=load_model(ck,cfg);v,_=c.evaluate(m,data[1],data[1][1],data[1][1],a.mc,2910001);tr,_=c.evaluate(m,data[0],data[0][1],data[0][1],a.mc,2910002);cost=float(sum(m.costs()).detach());row=dict(id=item['id'],group=item['group'],task=f'{cfg.family}_m{cfg.m}_noise{cfg.noise}',validation=v['conditional_nll'],train=tr['conditional_nll'],joint_kl=cost,risk=m.risk(),checkpoint=str(path));rows.append(row);states[item['id']]=(path,cfg)
    def write(name,rs):
        with (a.out/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
    write('P02_CANDIDATE_POOL.csv',rows);selected=[]
    for task in sorted(set(r['task'] for r in rows)):
        for group in ['stable','reference','combined']:
            prev=math.inf
            for eps in [.05,.1,.15,.2,.3,.5]:
                feasible=[r for r in rows if r['task']==task and (group=='combined' or r['group']==group) and max(r['train'],r['validation'])<=eps and r['risk']<=.01+1e-12];winner=min(feasible,key=lambda r:(r['joint_kl'],r['id'])) if feasible else None
                if winner:assert winner['joint_kl']<=prev+1e-10;prev=winner['joint_kl']
                selected.append(dict(task=task,group=group,epsilon=eps,candidate=winner['id'] if winner else '',joint_kl=winner['joint_kl'] if winner else '',validation=winner['validation'] if winner else '',train=winner['train'] if winner else '',risk=winner['risk'] if winner else ''))
    # Lock the candidate list before any population scoring with the new evaluation seed.
    write('P02_SELECTION_LOCK.csv',selected);confirm={}
    for name in sorted({r['candidate'] for r in selected if r['candidate']}):
        path,cfg=states[name];ck=torch.load(path,weights_only=False);m=load_model(ck,cfg);data,prob,clean,_,_=c.make(cfg);pop,_=c.evaluate(m,data[2],prob,clean,a.mc,3910001);confirm[name]=pop
    for r in selected:
        pop=confirm.get(r['candidate']);r['population']=pop['conditional_nll'] if pop else '';r['population_mc_se']=pop['conditional_mc_se'] if pop else '';r['status']=('confirmed_point_estimate' if pop['conditional_nll']<=r['epsilon'] else 'population_infeasible') if pop else 'no_candidate'
    write('P02_FEASIBLE_FRONTIER.csv',selected)
    gaps=[]
    for r in selected:
        if r['group']!='stable':continue
        ref=next(x for x in selected if x['task']==r['task'] and x['epsilon']==r['epsilon'] and x['group']=='reference');ok=r['status']==ref['status']=='confirmed_point_estimate';gap=r['joint_kl']-ref['joint_kl'] if ok else None;gaps.append(dict(task=r['task'],epsilon=r['epsilon'],stable=r['candidate'],reference=ref['candidate'],gap=gap,relative_gap=gap/ref['joint_kl'] if ok and ref['joint_kl']>0 else None,status='jointly_feasible' if ok else 'insufficient_feasible_comparison'))
    write('P02_REFERENCE_GAPS.csv',gaps)
if __name__=='__main__':main()

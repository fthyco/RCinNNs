"""Summarize G1 frontier without test leakage or dropping unsuccessful cells.
Usage: python generalization/analyze_frontier.py --artifacts downloaded_artifacts --out report_dir
Download/extract all frontier Actions artifacts below the given directory first.
"""
import argparse, csv, json, math
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def key(r):return (r['task'],r['method'],float(r['epsilon']),r['width'])
def write(p,o):p.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
def pareto(rows,x,y):
    return [r for r in rows if not any(s[x]<=r[x] and s[y]<=r[y] and (s[x]<r[x] or s[y]<r[y]) for s in rows)]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--artifacts',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    reg=read(HERE/'frontier_registry.json');planned={key(c):c for c in reg['cells']}
    pilot=read(HERE/'results/g1_v1.json')['records']+read(HERE/'results/g1_spambase_retry.json')['records']
    assert len(pilot)==12
    hashes={r['task']:r['hashes'] for r in pilot}
    found={}
    def add(r,origin):
        k=key(r)
        if k not in planned:raise ValueError(('unregistered cell',k))
        if k in found:raise ValueError(('duplicate cell',k))
        if r['status']=='completed':
            assert r['hashes']==hashes[r['task']] and r['stable_pin']==reg['stable_pin']
            assert r['seed']==reg['seed'] and r['split']==reg['split'] and r['steps']==reg['steps']
            assert not r['test_scored'] and not r['smoke']
            assert bool(r['train_target_met'])==(r['train']['conditional_nll']<=r['epsilon'])
        found[k]=dict(r,source=origin)
    for r in pilot:add(r,'adopted pilot')
    for f in sorted(a.artifacts.rglob('summary.json')):
        s=read(f)
        if s.get('protocol')!=reg['protocol']:continue
        for r in s['records']:add(r,str(f))
    allrows=[]
    for k,c in planned.items():
        r=found.get(k,dict(c,status='missing'))
        row={k:r.get(k) for k in ('task','method','epsilon','width','status','source','joint_kl','structural_kl','parameter_kl','expected_connections','physical_connections','work_proxy','proposal_work','wall_seconds','boundary_violations','boundary_checks','max_risk','accepted_proposals')}
        if r['status']=='completed':
            row.update(train_conditional=r['train']['conditional_nll'],val_conditional=r['validation']['conditional_nll'],val_nll=r['validation']['nll'],val_accuracy=r['validation']['accuracy'],val_balanced_accuracy=r['validation']['balanced_accuracy'],feasible=r['train_target_met'])
        allrows.append(row)
    targets=[];frontiers={}
    for task in sorted(hashes):
        rr=[r for r in allrows if r['task']==task and r['status']=='completed']
        frontiers[task]={'validation_nll_vs_physical_connections':pareto(rr,'physical_connections','val_nll'),'validation_nll_vs_information_kl':pareto([r for r in rr if r['joint_kl'] is not None],'joint_kl','val_nll')}
        for e in (.15,.30,.50):
            arm=[r for r in allrows if r['task']==task and r['method']=='bayes' and r['epsilon']==e]
            d=next(r for r in allrows if r['task']==task and r['method']=='diva' and r['epsilon']==e)
            feasible=[r for r in arm if r['status']=='completed' and r['feasible']]
            best=min(feasible,key=lambda r:(r['joint_kl'],r['width'])) if feasible else None
            row=dict(task=task,epsilon=e,adaptive=d,best_observed_feasible_fixed=best,fixed_candidates_completed=sum(r['status']=='completed' for r in arm),fixed_candidates_feasible=len(feasible),fixed_grid_complete=all(r['status']=='completed' for r in arm))
            if best is not None and d['status']=='completed' and d['feasible']:
                row.update(relative_kl_reduction=1-d['joint_kl']/best['joint_kl'] if best['joint_kl'] else None,physical_connection_reduction=1-d['physical_connections']/best['physical_connections'],val_nll_difference=d['val_nll']-best['val_nll'],val_accuracy_difference=d['val_accuracy']-best['val_accuracy'])
            targets.append(row)
    a.out.mkdir(parents=True,exist_ok=False)
    counts={s:sum(r['status']==s for r in allrows) for s in ('completed','failed','missing')}
    write(a.out/'frontier_report.json',dict(protocol=reg['protocol'],counts=counts,complete=counts['completed']==len(planned),targets=targets,pareto=frontiers,interpretation='Development only. Best observed feasible fixed KL is selected on training constraint and KL, not validation. Incomplete grids are provisional. Work proxies have different accounting; no runtime or predictive equivalence claim.'))
    fields=list(dict.fromkeys(k for r in allrows for k in r))
    with (a.out/'cells.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(allrows)
    print(counts)
if __name__=='__main__':main()

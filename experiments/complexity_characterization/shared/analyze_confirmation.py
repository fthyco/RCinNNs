"""Frozen T3 analysis. Never treats incomplete blocks as a complete 10-block campaign."""
import csv,json,math
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest
import torch
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'reports'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def csvout(path,rows):
    if not rows:return
    cols=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,cols);w.writeheader();w.writerows(rows)
def main():
    manifest=read(ROOT/'confirm_t3_manifest.json');rows=[];stages=[];by=defaultdict(dict);checks=[]
    for job in manifest:
        id=job['id'];d=ROOT/'runs'/id;lg=read(ROOT/'logs'/f'{id}.json');seq=read(d/'sequential_summary.json');s=read(d/'summary.json');r=dict(id=id,block=job['block'],m=job['config']['m'],arm=job['arm'],data_seed=job['config']['data_seed'],model_seed=job['config']['seed'],terminal=lg.get('execution_status','not_completed'),feasible=False)
        if seq and len(seq['stages'])==4:
            st=seq['stages'][-1];risk=s.get('risk_violations') if s else None
            r.update(train_nll=st['train']['conditional_nll'],nll=st['population']['conditional_nll'],marginal_nll=st['population']['marginal_nll'],joint_kl=st.get('joint_kl'),parameter_kl=st.get('parameter_kl'),work=st['work']+st.get('proposal_work',0),training_work=st['work'],proposal_work=st.get('proposal_work',0),risk_checks=s.get('risk_checks'),risk_violations=risk,wall_seconds=lg.get('wall_seconds'),all_stages_feasible=all(x['status']=='completed_feasible' for x in seq['stages']))
            r['feasible']=r['terminal']=='completed' and st['status']=='completed_feasible' and (risk==0 if job['arm']!='fixed_warm' else True)
            for st in seq['stages']:stages.append(dict(block=r['block'],arm=r['arm'],m=r['m'],step=st['step'],N=st['N'],nll=st['population']['conditional_nll'],train_nll=st['train']['conditional_nll'],joint_kl=st.get('joint_kl'),parameter_kl=st.get('parameter_kl'),work=st['work']+st.get('proposal_work',0),risk=st.get('risk'),status=st['status'],hashes=json.dumps(st['hashes'],sort_keys=True)))
            if job['arm']=='frozen':
                ck=[torch.load(d/f'stage_{t}_checkpoint.pt',weights_only=False) for t in (2000,4000,6000,8000)];same=all(torch.equal(ck[0]['model'][k],x['model'][k]) for x in ck[1:] for k in ('rate_mu','rate_rho'));checks.append(dict(block=r['block'],test='frozen_posterior_exact',passed=same))
        rows.append(r);by[r['block']][r['arm']]=r
    for block,arms in by.items():
        diva=['retain','restart','frozen'];files=[ROOT/'runs'/arms[a]['id']/'stage_2000_checkpoint.pt' for a in diva if a in arms]
        if len(files)==3 and all(p.exists() for p in files):
            ck=[torch.load(p,weights_only=False) for p in files];same=all(torch.equal(ck[0]['model'][k],x['model'][k]) for x in ck[1:] for k in ck[0]['model']);checks.append(dict(block=block,test='initial_DIVA_state_exact',passed=same))
        ss=[x for x in stages if x['block']==block]
        if len(ss)==16:checks.append(dict(block=block,test='paired_stage_hashes',passed=all(len({x['hashes'] for x in ss if x['step']==t})==1 for t in (2000,4000,6000,8000))))
    csvout(OUT/'T3_confirm_runs.csv',rows);csvout(OUT/'T3_confirm_stages.csv',stages);csvout(OUT/'T3_confirm_audits.csv',checks)
    done=bool(rows) and all(r['terminal'] in ('completed','failed','timeout','interrupted') for r in rows);audits=all(x['passed'] for x in checks);pairs=[];summary=[]
    rng=np.random.default_rng(65211)
    def stats(v,m):
        v=np.asarray(v,float);m=np.asarray(m);o=dict(n=len(v),mean=float(v.mean()),median=float(np.median(v)),sd=float(v.std(ddof=1)) if len(v)>1 else None)
        if len(v)>1:
            # Resample independent blocks within the two fixed strata, preserving their sizes.
            a=[v[m==k] for k in sorted(set(m))];bs=np.concatenate([x[rng.integers(0,len(x),(10000,len(x)))] for x in a],axis=1).mean(1);o['bootstrap_ci95']=[float(x) for x in np.quantile(bs,[.025,.975])]
        return o
    for comparator in ['restart','frozen','fixed_warm']:
        pp=[]
        for block,arms in sorted(by.items()):
            a,b=arms['retain'],arms[comparator];ev='nll' in a and 'nll' in b;feas=a['feasible'] and b['feasible'];p=dict(block=block,m=a['m'],contrast=f'retain_vs_{comparator}',retain_status=a['terminal'],comparison_status=b['terminal'],both_evaluated=ev,both_feasible=feas,retain_feasible=a['feasible'],comparator_feasible=b['feasible'])
            if ev:
                p.update(nll_difference=a['nll']-b['nll'],work_ratio=a['work']/b['work'],log_work_ratio=math.log(a['work']/b['work']))
                if feas and a.get('joint_kl') is not None and b.get('joint_kl') is not None:p['joint_kl_difference']=a['joint_kl']-b['joint_kl']
            p['composite_success']=feas and ev and p['nll_difference']<=.01 and p['work_ratio']<=.90;pp.append(p);pairs.append(p)
        n=len(pp);k=sum(x['composite_success'] for x in pp);ev=[x for x in pp if x['both_evaluated']];kl=[x for x in ev if 'joint_kl_difference' in x];o=dict(contrast=comparator,planned_blocks=n,evaluated_pairs=len(ev),jointly_feasible=sum(x['both_feasible'] for x in pp),retain_feasible=sum(x['retain_feasible'] for x in pp),comparator_feasible=sum(x['comparator_feasible'] for x in pp),composite_success=k,confirmatory_complete=done and audits)
        if done and audits:
            test=binomtest(k,n,.5,alternative='greater');ci=binomtest(k,n).proportion_ci(confidence_level=.95,method='exact');o.update(p_value=float(test.pvalue),success_ci95=[float(ci.low),float(ci.high)])
        for field,group in [('nll_difference',ev),('log_work_ratio',ev),('joint_kl_difference',kl)]:
            if group:o[field]=stats([x[field] for x in group],[x['m'] for x in group])
        summary.append(o)
    if done and audits:
        prev=0.
        for i,row in enumerate(sorted(summary,key=lambda x:x['p_value'])):
            prev=max(prev,min(1.,row['p_value']*(len(summary)-i)));row['holm_p_value']=prev
    csvout(OUT/'T3_confirm_pairs.csv',pairs)
    result=dict(planned=len(rows),terminal=sum(r['terminal'] in ('completed','failed','timeout','interrupted') for r in rows),complete=done,all_audits_pass=audits,contrasts=summary);(OUT/'T3_confirm_statistics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()

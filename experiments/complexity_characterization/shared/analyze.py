"""Build results exclusively from actual artifacts, preserving every planned terminal status."""
import json,csv,hashlib,math,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
R=ROOT/'reports';R.mkdir(exist_ok=True);P=ROOT/'figures';P.mkdir(exist_ok=True)
def load(p):return json.loads(p.read_text()) if p.exists() else {}
def writecsv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
def read():
    manifests=[]
    for name in ['development_manifest.json','extension_manifest.json']:
        if (ROOT/name).exists():manifests.extend(load(ROOT/name))
    rows=[];stages=[]
    for job in manifests:
        id=job['id'];d=ROOT/'runs'/id;lg=load(ROOT/'logs'/f'{id}.json');s=load(d/'summary.json');seq=load(d/'sequential_summary.json');status=load(d/'status.json');cfg=load(d/'config.json') or job['config'];arm=seq.get('arm','');r=dict(id=id,method=arm or 'DIVA',data_seed=cfg['data_seed'],model_seed=cfg['seed'],family=cfg.get('family','oscillatory'),m=cfg.get('m',1),N=cfg.get('n'),epsilon=cfg.get('epsilon'),scale=cfg.get('scale'),execution_status=lg.get('execution_status','not_completed'),status=s.get('status',status.get('status','not_evaluated')),wall_seconds=lg.get('wall_seconds'))
        if s:
            f=s['final'];pop=s['population'];tr=s['train_independent'];r.update(steps=f['step'],joint_kl=sum(f['kl']),structural_kl=f['kl'][0],weight_kl=sum(f['kl'][1:]),population_conditional_nll=pop['conditional_nll'],population_marginal_nll=pop['marginal_nll'],train_conditional_nll=tr['conditional_nll'],excess_nll=pop['conditional_excess'],entropy=pop['entropy_floor'],clean_accuracy=pop['clean_accuracy'],physical_connections=f['physical_connections'],expected_connections=f['expected_connections'],physical_widths=f['widths'],expected_widths=f['expected_widths'],work=f['work'],proposal_work=f['proposal_work'],total_work=f['work']+f['proposal_work'],risk_checks=s['risk_checks'],risk_violations=s['risk_violations'],final_risk=f['structural_audit']['risk'],peak_rss_kib=s.get('peak_rss_kib'))
            if s['risk_violations']:r['status']='risk_violation'
            raw=load(d/f"corrective_{cfg['seed']}_no_rb_{cfg['steps']}.json");r['max_risk']=raw.get('max_risk');r['accepted_proposals']=sum(bool(p.get('accepted')) for p in raw.get('proposals',[]));r['rejected_proposals']=sum(not p.get('accepted') for p in raw.get('proposals',[]))
        if seq:
            for st in seq['stages']:
                stages.append(dict(id=id,arm=arm,step=st['step'],N=st['N'],joint_kl=st.get('joint_kl'),parameter_kl=st.get('parameter_kl'),conditional_nll=st['population']['conditional_nll'],train_nll=st['train']['conditional_nll'],marginal_nll=st['population']['marginal_nll'],risk=st.get('risk'),status=st['status'],work=st['work'],proposal_work=st.get('proposal_work',0),total_work=st['work']+st.get('proposal_work',0),widths=st['widths'],multiplier=st['multiplier'],effective_scale=st['multiplier']*st['scale']))
            st=seq['stages'][-1]
            if not s:r.update(steps=st['step'],parameter_kl=st.get('parameter_kl'),population_conditional_nll=st['population']['conditional_nll'],population_marginal_nll=st['population']['marginal_nll'],train_conditional_nll=st['train']['conditional_nll'],status=st['status'],work=st['work'],proposal_work=st.get('proposal_work',0),total_work=st['work']+st.get('proposal_work',0),physical_widths=st['widths'])
        meta=load(d/'data.json');r['estimated_entropy']=meta.get('estimated_entropy');r['theoretical_entropy']=meta.get('theoretical_entropy');r['profile']=meta.get('profile');r['unique_observations']=meta.get('unique_observations');rows.append(r)
    return rows,stages

def figures(rows,stages):
    def save(fig,name):fig.tight_layout();fig.savefig(P/f'{name}.png',dpi=180);fig.savefig(P/f'{name}.pdf');plt.close(fig)
    def groupplot(groups,field,ylabel,name,log=False):
        fig,ax=plt.subplots(figsize=(8,4.5));found=False
        for label,rs in groups:
            rs=[r for r in rs if r.get(field) is not None and r['status']=='completed_feasible'];rs=sorted(rs,key=lambda r:r['m'])
            if rs:ax.plot([r['m'] for r in rs],[r[field] for r in rs],marker='o',label=label);found=True
        if not found:plt.close(fig);return
        ax.set_xlabel('Functional complexity level');ax.set_ylabel(ylabel);ax.set_xticks([1,2,4]);ax.legend();ax.grid(alpha=.2);ax.set_title('Feasible runs only; one block per family');save(fig,name)
    for field,label in [('joint_kl','Joint KL'),('structural_kl','Structural KL'),('weight_kl','Weight KL'),('physical_connections','Physical connections')]:
        groupplot([(f,[r for r in rows if r['id'].startswith('T1') and r['family']==f]) for f in ('oscillatory','checkerboard','teacher')],field,label,'T1_'+field)
    for field,label in [('joint_kl','Joint KL'),('conditional_nll','Population conditional NLL'),('total_work','Cumulative forward-work proxy')]:
        fig,ax=plt.subplots(figsize=(8,5));found=False
        for id in sorted({s['id'] for s in stages}):
            ss=[s for s in stages if s['id']==id and s[field] is not None]
            if ss:ax.plot([s['N'] for s in ss],[s[field] for s in ss],marker='o',label=id.replace('T3_seq_','').replace('T3_',''));found=True
        if found:ax.set_xscale('log',base=2);ax.set_xticks([128,512,2048,8192],labels=['128','512','2048','8192']);ax.set_xlabel('Cumulative evidence N');ax.set_ylabel(label);ax.legend(fontsize=8);ax.grid(alpha=.2);ax.set_title('Sequential development block');save(fig,'T3_sequential_'+field)
        else:plt.close(fig)
    for prefix,name in [('T2_entropy_','T2_matched_entropy'),('T2_ext_','T2_estimated_uncertainty'),('T3_quality_','T3_evidence_quality')]:
        rs=[r for r in rows if r['id'].startswith(prefix) and r.get('joint_kl') is not None]
        if prefix=='T3_quality_':rs=[r for r in rows if r['id']=='T1_osc_m1' and r.get('joint_kl') is not None]+rs
        if rs:
            fig,ax=plt.subplots(figsize=(8,4.5));labels=[r['id'].replace(prefix,'').replace('T1_osc_m1','representative') for r in rs];ax.bar(labels,[r['joint_kl'] for r in rs]);ax.set_ylabel('Joint KL');ax.set_title('Development results; lower is not automatically better');ax.tick_params(axis='x',rotation=18);save(fig,name)

def main():
    rows,stages=read();writecsv(R/'per_run.csv',rows);writecsv(R/'per_stage.csv',stages);figures(rows,stages)
    completed=[r for r in rows if r['execution_status']=='completed' and r.get('steps')==8000];failed=[r for r in rows if r['execution_status']=='failed'];pending=[r for r in rows if r not in completed and r not in failed];status=dict(planned=len(rows),full_budget=len(completed),execution_failed=len(failed),other_or_pending=len(pending),updates=sum(r['steps'] for r in completed),feasible=sum(r['status']=='completed_feasible' for r in completed),risk_checks=sum(r.get('risk_checks',0) for r in completed),risk_violations=sum(r.get('risk_violations',0) for r in completed));(R/'execution_summary.json').write_text(json.dumps(status,indent=2));print(status)
    def fmt(x):return '—' if x is None else f'{x:.6g}' if isinstance(x,float) else str(x)
    table='| Run | Status | Joint KL | Parameter KL | Population conditional NLL | Work proxy |\n|---|---|---:|---:|---:|---:|\n'+'\n'.join('| '+' | '.join(fmt(r.get(k)) for k in ('id','status','joint_kl','parameter_kl','population_conditional_nll','total_work'))+' |' for r in rows)
    (R/'OBSERVED_RESULTS.md').write_text('# Observed new development evidence\n\nNot an independently replicated confirmatory campaign. No hypothesis tests or confidence intervals across data seeds.\n\n'+str(status)+'\n\n'+table+'\n')
    for t in ['T1','T2','T3']:
        (R/f'{t}_FINAL_REPORT_PARTIAL.md').write_text('# '+t+' — partial development outcomes\n\n'+table.split('\n')[0]+'\n'+table.split('\n')[1]+'\n'+'\n'.join(l for l in table.split('\n')[2:] if l.startswith('| '+t))+'\n')
if __name__=='__main__':main()

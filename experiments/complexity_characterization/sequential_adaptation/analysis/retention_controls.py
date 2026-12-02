"""Exploratory paired sequential-control comparison from audited endpoint records."""
import csv,json,statistics,itertools
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import friedmanchisquare,binomtest,spearmanr,wilcoxon
import argparse

def read(p):
    with p.open() as f: return list(csv.DictReader(f))
def write(p,rows):
    if not rows: return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True,help='Directory containing audited CSV inputs')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();R=a.input;O=a.out
    O.mkdir(parents=True,exist_ok=False)
    rows=read(R/'new_and_matched_final.csv')
    for r in rows:
        for k in ('block','m'):r[k]=int(r[k])
        for k in ('conditional_nll','total_work','joint_kl','parameter_kl'):r[k]=float(r[k]) if r[k] not in ('',None) else None
    by={(r['block'],r['arm']):r for r in rows};pairs=[];summ=[]
    for a,c in [('fixed_warm','fixed_restart'),('retain','optimizer_reset'),('retain','restart'),('retain','fixed_warm'),('retain','frozen')]:
     pp=[]
     for b in range(1,11):
      if (b,a) not in by or (b,c) not in by:continue
      x,y=by[b,a],by[b,c];p=dict(block=b,m=x['m'],contrast=f'{a}_vs_{c}',nll_difference=x['conditional_nll']-y['conditional_nll'],work_ratio=x['total_work']/y['total_work'],joint_kl_difference=x['joint_kl']-y['joint_kl'] if x['joint_kl'] is not None and y['joint_kl'] is not None else None,parameter_kl_difference=x['parameter_kl']-y['parameter_kl'] if x['parameter_kl'] is not None and y['parameter_kl'] is not None else None,both_feasible=x['status']==y['status']=='completed_feasible');pp.append(p);pairs.append(p)
     if pp:summ.append(dict(contrast=f'{a}_vs_{c}',n=len(pp),both_feasible=sum(x['both_feasible'] for x in pp),mean_nll_diff=float(np.mean([x['nll_difference'] for x in pp])),a_lower_nll=sum(x['nll_difference']<0 for x in pp),geo_work_ratio=float(np.exp(np.mean(np.log([x['work_ratio'] for x in pp])))),mean_joint_kl_diff=float(np.mean([x['joint_kl_difference'] for x in pp])) if pp[0]['joint_kl_difference'] is not None else None,mean_parameter_kl_diff=float(np.mean([x['parameter_kl_difference'] for x in pp])) if pp[0]['parameter_kl_difference'] is not None else None))
    write(O/'targeted_paired_differences.csv',pairs);write(O/'targeted_contrast_summary.csv',summ)
    # Exploratory paired inference (analysis chosen after observing partial outcomes, not confirmatory).
    from scipy.stats import binomtest
    rng=np.random.default_rng(20261201);ex=[]
    for contrast in ('fixed_warm_vs_fixed_restart','retain_vs_optimizer_reset'):
     q=[p for p in pairs if p['contrast']==contrast];v=np.array([p['nll_difference'] for p in q]);n=len(v)
     if n:
      ci=np.quantile(rng.choice(v,(20000,n),replace=True).mean(1),[.025,.975]);nz=v[v!=0];pval=float(binomtest(int((nz<0).sum()),len(nz),.5).pvalue) if len(nz) else 1.
      ex.append(dict(contrast=contrast,n=n,mean_nll_difference=float(v.mean()),paired_bootstrap_ci95_lower=float(ci[0]),paired_bootstrap_ci95_upper=float(ci[1]),two_sided_sign_p=pval,analysis='exploratory; chosen after initial observations'))
    if ex:
     order=sorted(range(len(ex)),key=lambda i:ex[i]['two_sided_sign_p']);running=0.
     for j,i in enumerate(order):
      running=max(running,min(1.,(len(ex)-j)*ex[i]['two_sided_sign_p']));ex[i]['holm_p']=running
     write(O/'targeted_exploratory_inference.csv',ex)

if __name__=='__main__':main()

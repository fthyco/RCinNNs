"""T1.B teacher-network paired trends, sign tests and descriptive bootstrap contrasts."""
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
    allrows=list(csv.DictReader(open(R/'t1b_audit.csv'))) if (R/'t1b_audit.csv').exists() else [];rows=[r for r in allrows if r['audit']=='pass'];valid={r['id'] for r in rows};by=defaultdict(dict)
    for r in rows:by[int(r['block'])][int(r['m'])]=r
    blocks=[]
    for b,d in by.items():
     if set(d)!={1,2,4}:continue
     j=[float(d[m]['joint_kl']) for m in (1,2,4)];feasible=all(d[m]['status']=='completed_feasible' for m in (1,2,4));order=j[0]<j[1]<j[2]
     blocks.append(dict(block=b,all_feasible=feasible,strictly_increasing=order,composite_success=feasible and order,kl_m1=j[0],kl_m2=j[1],kl_m4=j[2],delta_21=j[1]-j[0],delta_42=j[2]-j[1],spearman=float(spearmanr([1,2,4],j).statistic)))
    blocks.sort(key=lambda b:b['block']);summary=dict(verified_runs=len(rows),completed_blocks=len(blocks),assigned_blocks=10,all_composite_success=sum(b['composite_success'] for b in blocks),risk_checks=sum(int(r['risk_checks']) for r in rows),risk_violations=sum(int(r['risk_violations']) for r in rows),levels=[])
    for m in (1,2,4):
     a=[r for r in rows if int(r['m'])==m];p=[r for r in a if r['status']=='completed_feasible'];avg=lambda z,k:float(np.mean([float(r[k]) for r in z])) if z else None
     summary['levels'].append(dict(m=m,n=len(a),feasible=len(p),mean_joint_kl=avg(a,'joint_kl'),mean_feasible_joint_kl=avg(p,'joint_kl'),mean_nll=avg(a,'nll'),mean_marginal_nll=avg(a,'marginal_nll'),mean_feasible_nll=avg(p,'nll'),mean_work=avg(a,'total_work')))
    if len(blocks)==10:
     bt=binomtest(summary['all_composite_success'],10,p=.5,alternative='greater');ci=binomtest(summary['all_composite_success'],10).proportion_ci();summary['primary_directional_p']=bt.pvalue;summary['composite_success_exact_ci95']=[ci.low,ci.high];rng=np.random.default_rng(20261201);contrast=[]
     for k in ('delta_21','delta_42'):
      for group,bs in [('all',blocks),('feasible_only',[b for b in blocks if b['all_feasible']])]:
       if not bs:continue
       x=np.array([b[k] for b in bs]);nz=x[x!=0];pv=binomtest(int((nz>0).sum()),len(nz),p=.5,alternative='greater').pvalue if len(nz) else 1.;ci=np.quantile(rng.choice(x,(10000,len(x)),replace=True).mean(axis=1),[.025,.975]);contrast.append(dict(contrast=k,group=group,n=len(x),mean=float(x.mean()),median=float(np.median(x)),ci95=ci.tolist(),p=pv))
     for group in ('all','feasible_only'):
      pp=sorted([x for x in contrast if x['group']==group],key=lambda x:x['p']);mx=0
      for i,p in enumerate(pp):mx=max(mx,min(1,p['p']*(len(pp)-i)));p['holm_p']=mx
     summary['contrasts']=contrast
    write(O/'t1b_detailed.csv',rows);write(O/'t1b_paired_blocks.csv',blocks);(O/'t1b_summary.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':main()

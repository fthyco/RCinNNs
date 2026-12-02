"""T2.C paired oracle, estimated and raw constraint analysis."""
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
    aud=[x for x in read(R/'t23_audit.csv') if x['audit']=='pass']
    r=[x for x in aud if x['group']=='T2C'];groups={b:{x['arm']:x for x in r if int(x['block'])==b} for b in range(1,11)};complete={b:v for b,v in groups.items() if len(v)==3};pair=[]
    for b,v in complete.items():
     o,e,raw=v['oracle'],v['estimated'],v['raw'];pair.append(dict(block=b,estimated_flip=float(e['estimated_flip']),flip_error=float(e['estimation_error']),oracle_nll=float(o['nll']),estimated_nll=float(e['nll']),nll_difference=float(e['nll'])-float(o['nll']),oracle_kl=float(o['joint_kl']),estimated_kl=float(e['joint_kl']),kl_difference=float(e['joint_kl'])-float(o['joint_kl']),raw_nll=float(raw['nll']),raw_kl=float(raw['joint_kl']),oracle_feasible=o['status']=='completed_feasible',estimated_feasible=e['status']=='completed_feasible',raw_feasible=raw['status']=='completed_feasible'))
    write(O/'t2c_paired_blocks.csv',pair)
    pre=read(R/'t2c_estimator_preflight.csv');summary={'complete_blocks':len(pair),'executed_runs':len(r),'preflight_flip_mae':float(np.mean([abs(float(x['flip_error'])) for x in pre])),'preflight_entropy_mae':float(np.mean([abs(float(x['entropy_error'])) for x in pre])),'mean_absolute_nll_difference':float(np.mean([abs(x['nll_difference']) for x in pair])),'mean_absolute_kl_difference':float(np.mean([abs(x['kl_difference']) for x in pair])),'estimator_feasible':sum(x['estimated_feasible'] for x in pair),'oracle_feasible':sum(x['oracle_feasible'] for x in pair),'raw_feasible':sum(x['raw_feasible'] for x in pair)}
    if len(pair)==10:
     for key in ('nll_difference','kl_difference'):
      d=np.array([x[key] for x in pair]);summary[key+'_wilcoxon_two_sided_p']=float(wilcoxon(d,method='exact').pvalue) if np.any(d) else 1.0
      summary[key+'_mean']=float(d.mean());summary[key+'_median']=float(np.median(d));rng=np.random.default_rng(123456);b=d[rng.integers(0,len(d),(20000,len(d)))].mean(axis=1);summary[key+'_descriptive_bootstrap_ci95']=np.quantile(b,[.025,.975]).tolist()
     summary['statistical_status']='Frozen paired Wilcoxon differences; bootstrap CIs descriptive and method specified after first outcomes; not equivalence tests.'
    else:summary['statistical_status']='Descriptive only: frozen 10-block confirmation not complete.'
    (O/'t2c_continuation_summary.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':main()

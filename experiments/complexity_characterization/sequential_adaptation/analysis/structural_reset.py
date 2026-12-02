"""T3 structural-reset exploratory paired bootstrap and strict-replay sensitivity."""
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
    s=[r for r in read(R/'t3_reset_audit.csv') if r['audit']=='pass']
    reset_summary={}
    if s:
     rng=np.random.default_rng(615222);idx=rng.integers(0,len(s),(10000,len(s)))
     for k,base in [('nll','retain_nll'),('joint_kl','retain_joint_kl'),('work','retain_work')]:
      x=np.array([float(r[k])-float(r[base]) for r in s]);reset_summary[k]=dict(mean_difference=float(x.mean()),reset_better=int((x<0).sum()),n=len(x),bootstrap_ci95=np.quantile(x[idx].mean(1),[.025,.975]).tolist() if len(s)==10 else None)
     reset_summary['strict_initial_replay_passes']=sum(r['initial_stage_strict_1e_12']=='True' for r in s)
     reset_summary['strict_replay_sensitivity']={k:float(np.mean([float(r[k])-float(r[base]) for r in s if r['initial_stage_strict_1e_12']=='True'])) for k,base in [('nll','retain_nll'),('joint_kl','retain_joint_kl'),('work','retain_work')]}
     reset_summary.update(transition_audits=sum(int(r['transition_audits']) for r in s),stage_audits=sum(int(r['stage_audits']) for r in s),resizes=sum(int(r['resizes']) for r in s),mean_reset_nll=float(np.mean([float(r['nll']) for r in s])),mean_retain_nll=float(np.mean([float(r['retain_nll']) for r in s])),mean_reset_kl=float(np.mean([float(r['joint_kl']) for r in s])),mean_retain_kl=float(np.mean([float(r['retain_joint_kl']) for r in s])),mean_reset_work=float(np.mean([float(r['work']) for r in s])),mean_retain_work=float(np.mean([float(r['retain_work']) for r in s])))
     (O/'t3_reset_summary.json').write_text(json.dumps(reset_summary,indent=2))

if __name__=='__main__':main()

"""T2.A matched entropy and T2.B validation matching; original Friedman/Holm and paired bootstrap."""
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
    audit=read(R/'t23_audit.csv')
    a=[r for r in audit if r['group']=='T2A' and r['audit']=='pass'];arms=['homogeneous','heterogeneous','localized','boundary','away'];summ=[];match=[];blocks={};stats=[];pair=[]
    metrics=('joint_kl','structural_kl','weight_kl','nll','marginal_nll','entropy','excess','validation_excess','entropy_mismatch','work','physical_connections','expected_connections','clean_accuracy')
    for m in (1,2):
     full=[b for b in range(1,11) if {r['arm'] for r in a if int(r['m'])==m and int(r['block'])==b}==set(arms)];blocks[str(m)]=full
     for arm in arms:
      sub=[r for r in a if int(r['m'])==m and int(r['block']) in full and r['arm']==arm]
      if not sub:continue
      summ.append(dict(m=m,arm=arm,complete_blocks=len(sub),feasible=sum(r['status']=='completed_feasible' for r in sub),**{f'mean_{k}':statistics.mean(float(r[k]) for r in sub) for k in metrics}))
     for b in range(1,11):
      sub=[r for r in a if int(r['m'])==m and int(r['block'])==b]
      for x,y in itertools.combinations(sub,2):
       gap=abs(float(x['validation_excess'])-float(y['validation_excess']));match.append(dict(block=b,m=m,first=x['arm'],second=y['arm'],validation_excess_gap=gap,matched=gap<=.01,population_excess_difference=float(x['excess'])-float(y['excess']),joint_kl_difference=float(x['joint_kl'])-float(y['joint_kl']),both_feasible=x['status']==y['status']=='completed_feasible',complete_profile_block=b in full))
     if len(full)==10:
      d={(int(r['block']),r['arm']):r for r in a if int(r['m'])==m};arr=np.array([[float(d[b,arm]['joint_kl']) for arm in arms] for b in full]);q,p=friedmanchisquare(*arr.T);stats.append(dict(m=m,n_blocks=10,statistic=float(q),p=float(p),kendall_w=float(q/(10*(len(arms)-1)))))
      rng=np.random.default_rng(20261201);ix=rng.integers(0,10,(10000,10))
      for j,k in itertools.combinations(range(len(arms)),2):
       delta=arr[:,k]-arr[:,j];lo,hi=np.quantile(delta[ix].mean(1),[.025,.975]);pair.append(dict(m=m,first=arms[j],second=arms[k],mean_kl_difference=float(delta.mean()),bootstrap_ci_low=float(lo),bootstrap_ci_high=float(hi),label='descriptive post hoc paired bootstrap; not simultaneous'))
    if len(stats)==2:
     adj=0
     for i,r in enumerate(sorted(stats,key=lambda x:x['p'])):adj=max(adj,min(1,(2-i)*r['p']));r['holm_p']=adj
    else:stats=[];pair=[]
    write(O/'t2a_complete_block_summary.csv',summ);write(O/'t2_validation_matches.csv',match)
    write(O/'t2a_friedman_holm.csv',stats);write(O/'t2a_paired_effects.csv',pair)
    info=dict(total_t2a_runs=len(a),complete_blocks=blocks,validation_matches=sum(r['matched'] for r in match),eligible_pairs=len(match),matched_both_feasible=sum(r['matched'] and r['both_feasible'] for r in match),total_feasible=sum(r['status']=='completed_feasible' for r in a),primary_statistics=stats)
    (O/'t2a_summary.json').write_text(json.dumps(info,indent=2)+'\n')

if __name__=='__main__':main()

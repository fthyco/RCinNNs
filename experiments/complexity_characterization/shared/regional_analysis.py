"""Read-only evaluation of completed matched-entropy checkpoints; no training/selection."""
import sys,json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'experiments'/'representational_complexity'),str(ROOT/'experiments'/'priority_investigations')]
import t123_extended as x
import corrective as c
from reference_solver import load_model
from types import SimpleNamespace
import torch

def main():
    torch.set_num_threads(1);c.c.o.install('fused');c.c.RefModel.formulation='latent';rows=[]
    for folder in sorted((ROOT/'runs').glob('T2_entropy_*')):
        if not (folder/'summary.json').exists():continue
        ck=torch.load(folder/'checkpoint.pt',weights_only=False);a=SimpleNamespace(**ck['config']);d,p,clean,rho,meta=x.data(a);assert ck['hashes']==d[3];m=load_model(ck,a);xy=d[2]
        for label,mask in [('noisy',rho>0),('clean',rho==0),('near_boundary',torch.minimum(torch.remainder(2*a.m*xy[0][:,0],1),1-torch.remainder(2*a.m*xy[0][:,0],1))<.25),('away_boundary',torch.minimum(torch.remainder(2*a.m*xy[0][:,0],1),1-torch.remainder(2*a.m*xy[0][:,0],1))>=.25)]:
            if not mask.any():continue
            sub=(xy[0][mask],xy[1][mask]);metrics,pred=c.evaluate(m,sub,p[mask],clean[mask],a.mc,a.eval_seed);cleanmetrics,_=c.evaluate(m,sub,clean[mask],clean[mask],a.mc,a.eval_seed)
            rows.append(dict(id=folder.name,region=label,n=int(mask.sum()),mean_noise=float(rho[mask].mean()),clean_function_conditional_nll=cleanmetrics['conditional_nll'],**metrics))
    if rows:
        with (ROOT/'reports'/'regional_results.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('regional rows',len(rows))
if __name__=='__main__':main()

"""Re-evaluate trusted local checkpoints independently without retraining."""
import sys, argparse, json, math, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import corrective as c
import torch
from torch.nn import functional as F
from diva.model import normal_kl,log_width_mass
from diva.multilayer import FLOOR,inclusion

def main():
    p=argparse.ArgumentParser();p.add_argument('checkpoint',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--mc',type=int,default=4096);p.add_argument('--eval-seed',type=int,default=1910001);args=p.parse_args();torch.set_num_threads(1);ck=torch.load(args.checkpoint,weights_only=False);a=argparse.Namespace(**ck['config']);data,prob,clean,_,_=c.make(a);assert ck['hashes']==data[3] and ck['base']==c.BASE;c.c.o.install('fused');c.c.RefModel.formulation='latent';m=c.c.RefModel(a.seed,2,96);m.mode="scheduled";m.resize(m.optimizer(),ck['widths']);m.load_state_dict(ck['model']);m.retired=ck['archive'];start=time.perf_counter();pop,pred=c.evaluate(m,data[2],prob,clean,args.mc,args.eval_seed)
    with torch.no_grad():
        q=m.laws();inc=[inclusion(v) for v in q];sig=F.softplus(m.rate_rho)+FLOOR;k=[normal_kl(x,F.softplus(y)+FLOOR) for x,y in zip(m.mu,m.rho)];layer=[]
        for i,w in enumerate(m.widths):
            latent=float(normal_kl(m.rate_mu[i],sig[i],-.7,1.));induced=0. if w==1 else float((q[i]*(q[i].clamp_min(1e-300).log()-log_width_mass(m.cuts(w),-.7,1.))).sum());param=float((k[2*i]*inc[i]*(inc[i-1][:,None] if i else 1)).sum()+(k[2*i+1]*inc[i]).sum());layer.append(dict(layer=i+1,latent_kl=latent,induced_kl=induced,parametric_kl=param,expected_width=float(inc[i].sum()),width_variance=float((q[i]*(torch.arange(1,w+1,dtype=q[i].dtype)-inc[i].sum())**2).sum())))
        output=float((k[-2]*inc[-1]).sum()+k[-1]);joint=sum(v['latent_kl']+v['parametric_kl'] for v in layer)+output;assert math.isclose(joint,float(sum(m.costs())),rel_tol=1e-10,abs_tol=1e-10)
    result=dict(population=pop,mc=args.mc,seed=args.eval_seed,layerwise=layer,output_kl=output,joint_kl=joint,kl_per_observation=joint/a.n,risk=m.risk(),wall_seconds=time.perf_counter()-start);c.atomic_json(args.out,result)
if __name__=='__main__':main()

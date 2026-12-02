"""P22.C region-specific expected conditional loss and entropy with same MC draws."""
import sys,argparse,json
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'representational_complexity'));sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import corrective as c
from reference_solver import load_model
from quality import validate_pin
import torch

def main():
 p=argparse.ArgumentParser();p.add_argument('checkpoint',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();validate_pin();torch.set_num_threads(1);ck=torch.load(a.checkpoint,weights_only=False);cfg=SimpleNamespace(**ck['config']);c.c.o.install('fused');c.c.RefModel.formulation='latent';data,prob,clean,rho,_=c.make(cfg);assert ck['hashes']==data[3];m=load_model(ck,cfg);x,y=data[2];rows=[]
 for name,mask in [('left',x[:,0]<.5),('right',x[:,0]>=.5)]:
  v,_=c.evaluate(m,(x[mask],y[mask]),prob[mask],clean[mask],1024,cfg.eval_seed);rows.append(dict(region=name,n=int(mask.sum()),mean_noise=float(rho[mask].mean()),**v))
 c.atomic_json(a.out,rows)
if __name__=='__main__':main()

"""Conventional deterministic MLP warm start and restart with explicit cumulative evidence."""
import sys,time,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'representational_complexity'))
import corrective as c
import torch
from torch import nn
from torch.nn import functional as F
from diva.multilayer import generator

def main():
    p=c.parser();p.add_argument('--baseline-arm',choices=['retain','restart'],required=True);a=p.parse_args();assert a.steps==8000 and a.n==8192;torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=False);data,prob,clean,_,_=c.make(a);w=int(a.initial)
    def initialize():
        torch.manual_seed(a.seed);m=nn.Sequential(nn.Linear(2,w),nn.ReLU(),nn.Linear(w,w),nn.ReLU(),nn.Linear(w,w),nn.ReLU(),nn.Linear(w,1)).double();return m,torch.optim.Adam(m.parameters(),lr=.005)
    m,opt=initialize();stages=[];start=time.perf_counter();unit=2*w+2*w*w+w
    @torch.no_grad()
    def metrics(x,p):
        z=m(x).flatten();loss=float(F.binary_cross_entropy_with_logits(z,p));return dict(conditional_nll=loss,marginal_nll=loss,accuracy=float(((z>=0)==(p>=.5)).double().mean()))
    for j,n in enumerate((128,512,2048,8192)):
        b=copy.copy(a);b.n=n;d=c.make(b)[0];x,y=d[0];assert all(torch.equal(v,z[:n]) for v,z in zip(d[0],data[0]));
        if j and a.baseline_arm=='restart':m,opt=initialize()
        for t in range(j*2000+1,(j+1)*2000+1):
            ids=torch.randperm(n,generator=generator(a.seed+300000+t))[:32];opt.zero_grad();loss=F.binary_cross_entropy_with_logits(m(x[ids]).flatten(),y[ids]);loss.backward();opt.step()
        tr=metrics(x,y);pop=metrics(data[2][0],prob);r=dict(step=t,N=n,scale=1,train=tr,population=pop,hashes=d[3],work=t*32*unit,multiplier=1.,widths=[w]*3,status='completed_feasible' if max(pop['conditional_nll'],tr['conditional_nll'])<=a.epsilon else 'predictively_infeasible');stages.append(r);c.atomic_json(a.out/f'stage_{t}.json',r);torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),hashes=d[3],step=t),a.out/f'stage_{t}_checkpoint.pt')
    c.atomic_json(a.out/'sequential_summary.json',dict(arm='deterministic_'+a.baseline_arm,stages=stages,wall_seconds=time.perf_counter()-start,warning='no KL or latent representation risk; forward-work proxy, not FLOPs'))
if __name__=='__main__':main()

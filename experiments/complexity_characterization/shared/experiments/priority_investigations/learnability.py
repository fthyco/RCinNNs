"""P1.1 isolated deterministic diagnostic and constructive ReLU witness."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'representational_complexity'))
import corrective as c
import torch
from torch import nn
from torch.nn import functional as F
from diva.multilayer import generator

def main():
    p=c.parser();p.add_argument('--method',choices=['deterministic','constructive'],required=True);p.add_argument('--lr',type=float,default=.005);p.add_argument('--amplitude',type=float,default=20.);a=p.parse_args();torch.set_num_threads(1);out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);data,prob,clean,_,meta=c.make(a);w=tuple(map(int,a.initial.split(',')));w=w*3 if len(w)==1 else w
    torch.manual_seed(a.seed);model=nn.Sequential(nn.Linear(2,w[0]),nn.ReLU(),nn.Linear(w[0],w[1]),nn.ReLU(),nn.Linear(w[1],w[2]),nn.ReLU(),nn.Linear(w[2],1)).double();x,y=data[0];opt=torch.optim.Adam(model.parameters(),lr=a.lr);trace=[];start=time.perf_counter()
    @torch.no_grad()
    def metrics(x,p):
        z=model(x).flatten();return dict(conditional_nll=float(F.binary_cross_entropy_with_logits(z,p)),accuracy=float(((z>=0)==p.bool()).double().mean()))
    if a.method=='constructive':
        assert a.family=='oscillatory' and a.noise==0 and min(w)>=2*a.m+1
        with torch.no_grad():
            for v in model.parameters():v.zero_()
            l0,l1,l2,l3=model[0],model[2],model[4],model[6];k=2*a.m+1
            l0.weight[:k,0]=1.;l0.bias[1:k]=-torch.arange(1,4*a.m,2,dtype=torch.float64)/(4*a.m)
            l1.weight[:k,:k]=torch.eye(k,dtype=torch.float64);l2.weight[:k,:k]=torch.eye(k,dtype=torch.float64)
            l3.weight[0,0]=4*a.m*a.amplitude;l3.weight[0,1:k]=torch.tensor([(-1)**(j+1)*8*a.m*a.amplitude for j in range(2*a.m)],dtype=torch.float64)
    else:
        for t in range(1,a.steps+1):
            ids=torch.randperm(len(y),generator=generator(a.seed+300000+t))[:32];opt.zero_grad();loss=F.binary_cross_entropy_with_logits(model(x[ids]).flatten(),y[ids]);loss.backward();opt.step()
            if t%400==0 or t==a.steps:trace.append(dict(step=t,validation=metrics(*data[1])));print(t,trace[-1]['validation'],flush=True)
    with torch.no_grad():pred=model(data[2][0]).flatten().sigmoid();regions=(data[2][0][:,0]*2*a.m).long().clamp_max(2*a.m-1)
    errors=[dict(region=i,n=int((regions==i).sum()),accuracy=float(((pred[regions==i]>=.5)==clean[regions==i].bool()).double().mean())) for i in range(2*a.m) if (regions==i).any()]
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()};r=dict(method=a.method,config=cfg,widths=w,train=metrics(*data[0]),validation=metrics(*data[1]),population=metrics(data[2][0],prob),region_errors=errors,hashes=data[3],trace=trace,wall_seconds=time.perf_counter()-start,work=0 if a.method=='constructive' else a.steps*32*(2*w[0]+w[0]*w[1]+w[1]*w[2]+w[2]));r['status']='completed_feasible' if max(r['train']['conditional_nll'],r['population']['conditional_nll'])<=a.epsilon else 'predictively_infeasible';torch.save(dict(model=model.state_dict(),widths=w,hashes=data[3],config=cfg),out/'checkpoint.pt');c.atomic_json(out/'summary.json',r)
if __name__=='__main__':main()

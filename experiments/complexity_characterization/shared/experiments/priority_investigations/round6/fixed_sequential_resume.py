"""Fixed Bayesian reference for P21.D: 8k cumulative steps, same growing data."""
import sys,time,copy,json,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'representational_complexity'))
import corrective as c
from quality import validate_pin
import torch
from torch.nn import functional as F
from coordinate_identity import Model
from diva.multilayer import CoordinateAdam,FLOOR,DualConstraint,generator
from diva.model import normal_kl
from diva.data import dataset_fingerprint

def main():
    p=c.parser();p.add_argument("--baseline-arm",choices=["retain","restart"],default="retain");a=p.parse_args();validate_pin();assert a.n==8192 and a.steps==8000 and a.initial in ('8','16') and a.scale in (None,2048);torch.set_num_threads(1);c.c.o.install('fused');data,p,clean,_,_=c.make(a);a.out.mkdir(parents=True,exist_ok=False);w=(int(a.initial),)*3;m=Model(a.seed,w[0],96)
    def laws():
        q=[torch.zeros(k,dtype=torch.float64) for k in w]
        for v in q:v[-1]=1.
        return q
    m.laws=laws;opt=CoordinateAdam([dict(params=m.mu,lr=.005),dict(params=m.rho,lr=.003)]);dual=DualConstraint(target=a.epsilon);ds=torch.tensor(w).expand(8,-1);unit=2*w[0]+w[0]*w[1]+w[1]*w[2]+w[2];stages=[];start=time.perf_counter();cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()};c.atomic_json(a.out/'config.json',cfg)
    def kl():return sum(normal_kl(v,F.softplus(r)+FLOOR).sum() for v,r in zip(m.mu,m.rho))
    resume_step=0
    if a.resume:
        assert a.baseline_arm=='restart'
        ck=torch.load(a.resume,weights_only=False);resume_step=ck['step'];assert resume_step in (2000,4000,6000)
        for k,v in cfg.items():
            if k not in ('out','resume'):assert ck['config'][k]==v,(k,ck['config'][k],v)
        for t in range(2000,resume_step+1,2000):
            for suffix in ('.json','_checkpoint.pt'):
                name=f'stage_{t}{suffix}';shutil.copy2(a.resume.parent/name,a.out/name)
            stages.append(json.loads((a.out/f'stage_{t}.json').read_text()))
    for j,n in enumerate((128,512,2048,8192)):
        if (j+1)*2000<=resume_step:continue
        b=copy.copy(a);b.n=n;d=c.make(b)[0];x,y=d[0];assert all(torch.equal(v,z[:n]) for v,z in zip(d[0],data[0]));s=n if a.scale is None else a.scale
        if j and a.baseline_arm=='restart':
            m=Model(a.seed,w[0],96);m.laws=laws;opt=CoordinateAdam([dict(params=m.mu,lr=.005),dict(params=m.rho,lr=.003)]);dual=DualConstraint(target=a.epsilon)
        for t in range(j*2000+1,(j+1)*2000+1):
            ids=torch.randperm(n,generator=generator(a.seed+300000+t))[:32];opt.zero_grad(set_to_none=True);z=m.logits(x[ids],ds,m.draws(8000000+a.seed+t,8));loss=F.binary_cross_entropy_with_logits(z,y[ids].expand_as(z));(dual.multiplier*s*loss+kl()).backward();opt.step();dual.observe_train_nll(float(loss.detach()))
        pop,_=c.evaluate(m,data[2],p,clean,a.mc,a.eval_seed);train,_=c.evaluate(m,d[0],y,y,a.mc,a.eval_seed+500000);r=dict(step=t,N=n,scale=s,parameter_kl=float(kl().detach()),population=pop,train=train,hashes=d[3],work=t*32*8*unit,multiplier=dual.multiplier,widths=w,status='completed_feasible' if max(pop['conditional_nll'],train['conditional_nll'])<=a.epsilon else 'predictively_infeasible');stages.append(r);c.atomic_json(a.out/f'stage_{t}.json',r);torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),dual=vars(dual),widths=w,hashes=d[3],config=cfg,step=t),a.out/f'stage_{t}_checkpoint.pt');print(r['step'],r['parameter_kl'],r['population']['conditional_nll'],flush=True)
    c.atomic_json(a.out/'sequential_summary.json',dict(arm='fixed_bayesian_'+a.baseline_arm,stages=stages,wall_seconds=time.perf_counter()-start,warning='parametric KL only; not same-family joint KL'))
if __name__=='__main__':main()

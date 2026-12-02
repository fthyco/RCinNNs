"""4000-step matched benchmark; pin separate main and current implementations."""
import argparse,json,time,resource,hashlib,math,traceback
from pathlib import Path
import concurrent.futures as cf
import torch
from torch import nn
from torch.nn import functional as F
from diva.multilayer import MultilayerDIVA,DualConstraint,generator,inclusion,update
from synthetic_data import data,TASKS,SEEDS

def metrics(p,y,cond):
    p=p.clamp(1e-12,1-1e-12);correct=(p>=.5)==y.bool();conf=torch.maximum(p,1-p);ece=0.
    for j in range(10):
        mask=(conf>=j/10)&((conf<(j+1)/10) if j<9 else (conf<=1))
        if mask.any():ece+=float(mask.double().mean()*abs(correct[mask].double().mean()-conf[mask].mean()))
    return dict(nll=float(F.binary_cross_entropy(p,y)),accuracy=float(correct.double().mean()),conditional_nll=cond,brier=float((p-y).square().mean()),ece10=ece,balanced_accuracy=float((correct[y==0].double().mean()+correct[y==1].double().mean())/2))
@torch.no_grad()
def evaluate(m,xy,seed,method,samples=256):
    x,y=xy
    if method=='FixedMLP':
        z=m(x).squeeze(-1);return metrics(z.sigmoid(),y,float(F.binary_cross_entropy_with_logits(z,y)))
    pred=torch.zeros_like(y);conditional=0.
    if method=='DIVA-main':
        q=m.q_width();w,bias=m._posterior_samples(samples=samples,seed=seed);dim=x.shape[1]
        for i in range(0,len(y),256):
            xx,yy=x[i:i+256],y[i:i+256];h=(torch.einsum('ni,ski->snk',xx,w[:,:,:dim])+w[:,None,:,dim]).relu();z=m._prefix_logits(h*w[:,None,:,dim+1],bias[:,None]);pred[i:i+len(yy)]=z.sigmoid().mean(0)@q
            conditional+=float(F.binary_cross_entropy_with_logits(z,yy[None,:,None].expand_as(z),reduction='none').sum(1).mean(0)@q)/len(y)
    else:
        q=m.laws();ds=m.sample(q,samples,seed+13859)
        for i in range(0,samples,32):
            k=min(32,samples-i);z=m.logits(x,ds[i:i+k],m.draws(seed+i,k));pred+=z.sigmoid().sum(0)/samples;conditional+=float(F.binary_cross_entropy_with_logits(z,y.expand_as(z),reduction='sum'))/(samples*len(y))
    return metrics(pred,y,conditional)
def bytes_(t):return t.numel()*t.element_size()
@torch.no_grad()
def snap(m,opt,method,alloc=None,s=None):
    if method=='DIVA-current':
        w=list(m.widths);qs=m.laws();e=[float(inclusion(q).sum()) for q in qs];tail=[m.tail(i,a) for i,a in enumerate(w)];kl=[float(v) for v in m.costs()];mem=m.memory(opt)
    elif method=='DIVA-main':
        q=m.q_width();qs=[q];w=[len(m.slot_ids)];e=[float(inclusion(q)[:w[0]].sum())];cut=-math.log1p(-m.config.quantile)/w[0];tail=[float(torch.special.ndtr((m.rate_mu.new_tensor(math.log(math.expm1(cut)))-m.rate_mu)/(F.softplus(m.rate_raw_std)+m.scale_floor)))];kl=[float(v) for v in m.parameter_kl_components()];mem=dict(parameters=sum(bytes_(p) for p in m.parameters()),optimizer=sum(bytes_(v) for st in opt.state.values() for v in st.values() if torch.is_tensor(v)),archive=sum(bytes_(v) for pair in list(s.session.archive.values())+list(alloc.retired.values()) for v in pair))
    else:
        w=[24]*3;e=w;qs=tail=kl=None;mem=dict(parameters=sum(bytes_(p) for p in m.parameters()),optimizer=sum(bytes_(v) for st in opt.state.values() for v in st.values() if torch.is_tensor(v)),archive=0)
    conn=lambda a:2*a[0]+sum(x*y for x,y in zip(a,a[1:]))+a[-1]
    return dict(widths=w,expected_widths=e,tail=tail,kl=kl,width_entropy=[float(-(q*q.clamp_min(1e-300).log()).sum()) for q in qs] if qs is not None else None,parameter_count=sum(p.numel() for p in m.parameters()),physical_connections=conn(w),expected_connections=conn(e),memory=mem)
def run(job):
    task,seed,method,steps,out=job;torch.set_num_threads(1);torch.manual_seed(seed);tr,va,te,h=data(task,seed);x,y=tr;n=len(y);trace=[];events=[];peak=0;peakmem=0;work=0;bh=hashlib.sha256();t0=time.process_time();wall=time.perf_counter();traincpu=0.;evalcpu=0.;alloc=s=None
    if method=='DIVA-current':m=MultilayerDIVA(2,(8,)*3,seed,24,'restore');opt=m.optimizer();dual=DualConstraint()
    elif method=='DIVA-main':
        from reference_models.model import make,DirectAllocator
        from reference_models.optimization import update as old_update,DualConstraint as OldDual
        s=make(2,seed,64);m=s.model;opt=s.optimizer;dual=OldDual();alloc=DirectAllocator()
    else:m=nn.Sequential(nn.Linear(2,24),nn.ReLU(),nn.Linear(24,24),nn.ReLU(),nn.Linear(24,24),nn.ReLU(),nn.Linear(24,1)).double();opt=torch.optim.Adam(m.parameters(),lr=.01);dual=None
    for t in range(1,steps+1):
        tt=time.process_time();ids=torch.randperm(n,generator=generator(seed+300000+t))[:32];bh.update(ids.numpy().tobytes())
        if method=='DIVA-current':
            if t%20==0:
                old=m.widths;opt=m.resize(opt,tuple(m.required(i) for i in range(3)))
                if old!=m.widths:events.append(dict(step=t,old=old,new=m.widths))
            fit=update(m,opt,x[ids],y[ids],n,8000000+seed+t,dual,24,'inclusion');w=m.widths;work+=len(ids)*24*(2*w[0]+sum(a*b for a,b in zip(w,w[1:]))+w[-1]);peak=max(peak,sum(w))
        elif method=='DIVA-main':
            if t%20==0:
                ev=alloc.allocate(s);m=s.model;opt=s.optimizer
                if ev['kind']!='unchanged':events.append(dict(step=t,**ev))
            fit,_=old_update(s,x[ids],y[ids],n,8000000+seed+t,dual);peak=max(peak,len(m.slot_ids));work+=len(ids)*3*s.session.k
        else:
            opt.zero_grad(set_to_none=True);loss=F.binary_cross_entropy_with_logits(m(x[ids]).squeeze(-1),y[ids]);loss.backward();opt.step();fit=float(loss.detach());work+=len(ids)*1224;peak=72
        traincpu+=time.process_time()-tt
        if t%200==0 or t==steps:
            tt=time.process_time();ss=snap(m,opt,method,alloc,s);peakmem=max(peakmem,sum(ss['memory'].values()));v=evaluate(m,va,919191+seed,method);trace.append(dict(step=t,validation=v,train_batch_nll=fit,dual=dual.multiplier if dual else None,**ss));evalcpu+=time.process_time()-tt
    train=evaluate(m,tr,555+seed,method,512);validation_final=trace[-1]['validation'];r=dict(task=task,seed=seed,method=method,steps=steps,counts=[len(z[1]) for z in (tr,va,te)],hashes=h,batch_hash=bh.hexdigest(),trace=trace,events=events,train=train,validation_final=validation_final,constraint_met_estimate=train['conditional_nll']<=.15 if dual else None,work_proxy=work,work_unit='prefix_particle_example_cells' if method=='DIVA-main' else 'forward_mac_proxy',peak_width=peak,recorded_peak_tensor_bytes=peakmem,train_cpu_seconds=traincpu,validation_cpu_seconds=evalcpu,total_cpu_seconds=time.process_time()-t0,wall_seconds=time.perf_counter()-wall,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,torch_version=str(torch.__version__))
    p=Path(out)/f'{task}_{seed}_{method}.json';p.write_text(json.dumps(r,indent=2,allow_nan=False));return task,seed,method,round(validation_final['accuracy'],4),round(validation_final['nll'],4)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--steps',type=int,default=4000);p.add_argument('--workers',type=int,default=4);p.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS);p.add_argument('--seeds',nargs='+',type=int,default=SEEDS);p.add_argument('--methods',nargs='+',choices=['DIVA-current','DIVA-main','FixedMLP'],default=['DIVA-current','DIVA-main','FixedMLP']);a=p.parse_args();Path(a.output).mkdir(parents=True,exist_ok=True)
    jobs=[(task,seed,method,a.steps,a.output) for seed in a.seeds for task in a.tasks for method in a.methods if not (Path(a.output)/f'{task}_{seed}_{method}.json').exists()]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for f in cf.as_completed([pool.submit(run,j) for j in jobs]):
            try:print(f.result(),flush=True)
            except Exception:traceback.print_exc()

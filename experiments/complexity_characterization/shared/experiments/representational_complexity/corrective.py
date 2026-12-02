"""Corrective adapter for pinned stable. Runtime instrumentation only; no frozen edits."""
import argparse, hashlib, inspect, json, math, os, sys, time, traceback, resource
from pathlib import Path
import preflight as p
import torch
from torch.nn import functional as F
from diva.model import _inv_softplus
from diva.multilayer import FLOOR
from generators.controlled import make
c=p.c
BASE='c42ca65d3586e04faf03a45e808c56c40e09fa56'
LOOP=('trace','constraint_trace','proposals','work','front','prev','trial','release','trials','events','deferred','pw','peak','viol','checks','step_viol','step_checks','mandatory_events','max_risk')
def atomic_json(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path)
def verified_source(module):
    path=Path(module.__file__);b=path.read_bytes();manifest=json.loads((p.ROOT/'source_manifest.json').read_text());key=str(path.relative_to(p.ROOT/'code'));assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==manifest[key];return b.decode()
def replace(src,old,new):
    if src.count(old)!=1:raise RuntimeError('source anchor mismatch: '+old)
    return src.replace(old,new)
@torch.no_grad()
def evaluate(m,xy,prob,clean,mc,seed):
    x,y=xy;ds=m.sample(m.laws(),mc,seed+13859);pred=torch.zeros_like(prob);loss=torch.zeros(mc,dtype=torch.float64);emp=torch.zeros_like(loss)
    for i in range(0,mc,16):
        k=min(16,mc-i);w=m.draws(seed+100000+i,k)
        for j in range(0,len(x),256):
            z=m.logits(x[j:j+256],ds[i:i+k],w);pp=prob[j:j+256];yy=y[j:j+256];pred[j:j+256]+=z.sigmoid().sum(0)/mc
            loss[i:i+k]+=F.binary_cross_entropy_with_logits(z,pp.expand_as(z),reduction='none').sum(1)/len(x)
            emp[i:i+k]+=F.binary_cross_entropy_with_logits(z,yy.expand_as(z),reduction='none').sum(1)/len(x)
    h=float(-(torch.xlogy(prob,prob)+torch.xlogy(1-prob,1-prob)).mean());cond=float(loss.mean());mar=float(F.binary_cross_entropy(pred.clamp(1e-12,1-1e-12),prob));se=float(loss.std(unbiased=True)/math.sqrt(mc));ece=0.
    for j in range(10):
        mask=(pred>=j/10)&(pred< (j+1)/10 if j<9 else pred<=1)
        if mask.any():ece+=float(mask.double().mean()*(pred[mask].mean()-prob[mask].mean()).abs())
    return dict(conditional_nll=cond,marginal_nll=mar,conditional_mc_se=se,conditional_mc_ci95=[cond-1.96*se,cond+1.96*se],entropy_floor=h,conditional_excess=cond-h,marginal_excess=mar-h,clean_accuracy=float(((pred>=.5)==clean.bool()).double().mean()),noisy_accuracy=float(((pred>=.5)==y.bool()).double().mean()),empirical_conditional_nll=float(emp.mean()),brier=float(((pred-prob)**2+prob*(1-prob)).mean()),ece10=ece),pred

def run(a):
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k not in ('out','resume','stop_after')};atomic_json(out/'config.json',config)
    if not 0<a.epsilon<math.log(2):atomic_json(out/'status.json',{'status':'blocked','reason':'stable dual domain'});return
    torch.set_num_threads(1);c.AUDIT=True;c.o.install('fused');c.RefModel.formulation='latent';c.g.ROOT=out
    verified_source(c.g);verified_source(c)
    counters=c.monte_carlo_gradients.install(c.g,8,8,True);scale=a.n if a.scale is None else a.scale
    data,prob,clean,rho,meta=make(a);atomic_json(out/'data.json',meta);init=c.g.initialize;native_snap=c.g.g3.snap;captured={};instrument=[];resize_events=[];prior_step=c.g.ablated_step
    widths=tuple(map(int,a.initial.split(',')));widths=widths*3 if len(widths)==1 else widths
    assert len(widths)==3 and all(1<=v<=96 for v in widths)
    class Capture(c.RefModel):
        def __init__(self,seed,initial,budget):
            super().__init__(seed,initial,budget);old=self.widths
            if widths!=old:
                # Rebuild coordinate-consistent *initial* draws, not birth weights.
                self.resize(self.optimizer(),widths)
                import coordinate_identity as identity
                with torch.no_grad():
                    for j,w in enumerate(self.mu[:-1]):w.copy_(.25*identity.noise(seed+910000,j,tuple(w.shape),1)[0])
                self.retired=[(torch.empty(0,dtype=torch.long),torch.empty((0,2),dtype=torch.float64)) for _ in self.mu]
                for j,w in enumerate(self.mu[:-1]):
                    sl=tuple(slice(0,min(x,y)) for x,y in zip(w.shape,self.shapes(old)[j]));assert torch.equal(w[sl],(.25*identity.noise(seed+910000,j,self.shapes(old)[j],1)[0])[sl])
            captured['model']=self
        def resize(self,opt,w):
            old=self.widths;res=super().resize(opt,w)
            if old!=self.widths and captured.get("model") is self:resize_events.append(dict(step=getattr(self,'risk_step',0),old=old,new=self.widths))
            return res
    def initialize(m,mode):
        ref=c.RefModel(a.seed,2,96);init(ref,mode)
        with torch.no_grad():
            m.rate_mu.copy_(ref.rate_mu);m.rate_rho.copy_(ref.rate_rho)
            if a.posterior!='reference':
                # Calibrate target expected clipped widths by bisection at sigma=.3.
                target={'low':2.,'medium':8.,'high':24.}[a.posterior]
                from diva.model import log_width_mass
                lo,hi=-10.,10.;cuts=m.cuts(96)
                for _ in range(80):
                    mid=(lo+hi)/2;q=log_width_mass(cuts,mid,.3).exp();mean=float(q@torch.arange(1,97,dtype=q.dtype));lo,hi=(mid,hi) if mean>target else (lo,mid)
                m.rate_mu.fill_((lo+hi)/2);m.rate_rho.fill_(_inv_softplus(.3-FLOOR))
        captured['pre_risk']=p.structural(m)
    def snapshot(m,opt,method):
        d=native_snap(m,opt,method);d['structural_audit']=p.structural(m);return d
    def train_step(m,opt,dual,x,y,n,seed,t):return prior_step(m,opt,dual,x,y,scale,seed,t)
    c.g.ablated_step=train_step
    if a.scale is not None:
        src=inspect.getsource(c.pairwise);src=replace(src,'scale=dual.multiplier*n;','scale=dual.multiplier*EXPERIMENT_SCALE;');c.__dict__['EXPERIMENT_SCALE']=scale;exec(compile(src,'<verified proposal intervention>','exec'),c.__dict__)
    c.g.proposal=c.pairwise;c.g.AblationModel=Capture;c.g.initialize=initialize;c.g.g3.snap=snapshot;c.g.g3.data=lambda *args:data
    def boundary(L):
        t=L['t'];m=L['m'];opt=L['opt'];dual=L['dual'];captured.setdefault('post_risk',None)
        if t==1 or t==20 or t%100==0 or t==a.steps:
            d=snapshot(m,opt,'DIVA-current');d.update(step=t,ema=dual.ema,multiplier=dual.multiplier,likelihood_scale=scale,effective_scale=dual.multiplier*scale,work=L['work'],proposal_work=L['pw'],risk=m.risk());instrument.append(d)
        if t==a.steps or t==a.stop_after or t%1000==0:
            obj=dict(step=t,config=config,base=BASE,hashes=data[3],widths=m.widths,model=m.state_dict(),optimizer=opt.state_dict(),archive=m.retired,dual=vars(dual),loop={k:L[k] for k in LOOP},risk_repairs=getattr(m,'risk_repairs',[]),counters=dict(counters),instrument=instrument,resize_events=resize_events,rng=torch.get_rng_state(),captured={k:v for k,v in captured.items() if k!='model'})
            tmp=out/'checkpoint.tmp';torch.save(obj,tmp);tmp.replace(out/'checkpoint.pt')
        if t==a.stop_after:raise InterruptedError('registered pause')
    def restore(m,opt,dual):
        captured['post_risk']=p.structural(m)
        if not a.resume:return 0,opt,{}
        ck=torch.load(a.resume,weights_only=False);assert ck['config']==config and ck['hashes']==data[3] and ck['base']==BASE
        opt=m.resize(opt,ck['widths']);m.load_state_dict(ck['model']);m.retired=ck['archive'];m.risk_repairs=ck['risk_repairs'];vars(dual).update(ck['dual']);opt.load_state_dict(ck['optimizer'])
        # Optimizer.load_state_dict can cast coordinate ages; restore their original dtype.
        for group,saved in zip(opt.param_groups,ck['optimizer']['param_groups']):
            for param,key in zip(group['params'],saved['params']):
                if key in ck['optimizer']['state']:opt.state[param]={k:v.clone() if torch.is_tensor(v) else v for k,v in ck['optimizer']['state'][key].items()}
        counters.update(ck['counters']);instrument[:]=ck['instrument'];resize_events[:]=ck['resize_events'];captured.update(ck['captured']);torch.set_rng_state(ck['rng']);return ck['step'],opt,ck['loop']
    src=inspect.getsource(c.g.run);src=replace(src,' for t in range(1,steps+1):',' resume_step,opt,restored=RESTORE(m,opt,dual)\n if resume_step:\n  '+','.join(LOOP)+'=('+','.join('restored[%r]'%k for k in LOOP)+')\n for t in range(resume_step+1,steps+1):');src=replace(src,' train=g3.evaluate(m,tr,555+seed,\'DIVA-current\',128);saved=m.laws','  BOUNDARY(locals())\n train=g3.evaluate(m,tr,555+seed,\'DIVA-current\',128);saved=m.laws');c.g.__dict__.update(BOUNDARY=boundary,RESTORE=restore);exec(compile(src,'<verified stable loop instrumentation>','exec'),c.g.__dict__)
    start=time.perf_counter()
    try:
        c.g.run(('corrective',a.seed,'400',a.steps,'after','no_rb',a.epsilon));raw=json.loads((out/f'corrective_{a.seed}_no_rb_{a.steps}.json').read_text());m=captured['model'];pop,pred=evaluate(m,data[2],prob,clean,a.mc,a.eval_seed);train,_=evaluate(m,data[0],data[0][1],data[0][1],a.mc,a.eval_seed+500000)
        status='smoke_only' if a.steps<8000 else ('completed_feasible' if train['conditional_nll']<=a.epsilon and pop['conditional_nll']<=a.epsilon else 'predictively_infeasible');summary=dict(status=status,config=config,data=meta,initialization={k:v for k,v in captured.items() if k!='model'},population=pop,train_independent=train,final=raw['trace'][-1],risk_violations=raw['step_violations'],risk_checks=raw['step_checks'],mc_counters=counters,wall_seconds=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);atomic_json(out/'summary.json',summary);torch.save(pred,out/'predictions.pt')
    except InterruptedError:atomic_json(out/'status.json',{'status':'paused'})
    except Exception as e:atomic_json(out/'status.json',{'status':'representation_infeasible' if isinstance(e,c.RepresentationInfeasible) else 'implementation_failure','error':traceback.format_exc()});raise
    finally:atomic_json(out/'instrumentation.json',instrument);atomic_json(out/'resize_events.json',resize_events)
def parser():
    q=argparse.ArgumentParser();q.add_argument('--out',type=Path,required=True);q.add_argument('--family',choices=['oscillatory','checkerboard','teacher'],default='oscillatory');q.add_argument('--m',type=int,default=1);q.add_argument('--n',type=int,default=2048);q.add_argument('--noise',type=float,default=0.);q.add_argument('--hetero',action='store_true');q.add_argument('--teacher-depth',type=int,default=1);q.add_argument('--teacher-id',type=int,default=0);q.add_argument('--seed',type=int,default=42);q.add_argument('--data-seed',type=int,default=314159);q.add_argument('--eval-seed',type=int,default=910001);q.add_argument('--initial',default='2');q.add_argument('--posterior',choices=['reference','low','medium','high'],default='reference');q.add_argument('--scale',type=int);q.add_argument('--epsilon',type=float,default=.15);q.add_argument('--steps',type=int,default=8000);q.add_argument('--mc',type=int,default=1024);q.add_argument('--stop-after',type=int,default=-1);q.add_argument('--resume',type=Path);return q
if __name__=='__main__':run(parser().parse_args())

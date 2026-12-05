import torch, math, json, time, concurrent.futures as cf
from pathlib import Path
from torch.nn import functional as F
from adaptive_capacity import Model, initialize, allocate, train_step, g3, DualConstraint
from diva.model import _inv_softplus
from diva.multilayer import FLOOR
from strict_capacity import Model
from conditional_gradients import conditional
from coordinate_identity import keys
class AblationModel(Model):
 @torch.no_grad()
 def resize(self,opt,widths):
  if getattr(self,'ablation','')!='prior_birth' or tuple(widths)==self.widths:return super().resize(opt,widths)
  seen=[torch.cat((keys(a),r[0])) for a,r in zip(self.shapes(self.widths),self.retired)]
  opt=super().resize(opt,widths)
  for r,b,old in zip(self.rho,self.shapes(self.widths),seen):r.flatten()[~torch.isin(keys(b),old)]=_inv_softplus(1-FLOOR)
  return opt

def ablated_step(m,opt,dual,x,y,n,seed,t):
 variant=m.ablation
 if variant not in ('no_aux','no_rb','minimal'):return train_step(m,opt,dual,x,y,n,seed,t)
 q=m.laws();ds=m.sample(q,24,seed+13859);w=m.draws(seed,24);opt.zero_grad(set_to_none=True)
 z=m.logits(x,ds,w);loss=F.binary_cross_entropy_with_logits(z,y.expand_as(z),reduction='none').mean(1);d=loss.detach();b=(d.sum()-d)/23;fit=loss.mean()
 parts=[((d-b)*v.clamp_min(1e-300).log()[ds[:,j]-1]).mean() for j,v in enumerate(q)];i=(t-1)%m.depth
 if variant not in ('no_rb','minimal'):parts[i]=conditional(m,x,y,seed,q,i)
 sur=sum(parts);obj=dual.multiplier*n*(fit+sur-sur.detach())+sum(m.costs());count=24+(2*m.widths[i] if variant not in ('no_rb','minimal') else 0)
 if variant!='no_aux' and (dual.ema is None or dual.ema>dual.target):
  d2=torch.tensor(m.widths,dtype=torch.long).expand(4,-1);z2=m.logits(x,d2,m.draws(seed+981231,4));aux=F.binary_cross_entropy_with_logits(z2,y.expand_as(z2));obj=obj+dual.multiplier*n*.1*(aux-aux.detach());count+=4
 obj.backward()
 if not torch.isfinite(obj) or any(p.grad is None or not torch.isfinite(p.grad).all() for p in m.parameters()):raise FloatingPointError('nonfinite')
 opt.step();dual.observe_train_nll(float(fit.detach()));w=m.widths;return len(x)*count*(2*w[0]+sum(a*b for a,b in zip(w,w[1:]))+w[-1])

ROOT=Path('runs/unused_base')
@torch.no_grad()
def proposal(m,opt,dual,x,y,seed,t,apply,mode):
 n=len(y);bm=m.rate_mu.clone();br=m.rate_rho.clone();L=m.depth;scale=dual.multiplier*n
 def ctx(s,B,S):
  ids=torch.randperm(n,generator=g3.generator(s))[:B];return x[ids],y[ids],m.draws(s+1,S),torch.rand((S,L),generator=g3.generator(s+2),dtype=bm.dtype)
 def ev(mu,rho,c):
  m.rate_mu.copy_(mu);m.rate_rho.copy_(rho);q=m.laws();xx,yy,w,u=c;ds=torch.stack([torch.searchsorted(a.cumsum(0),u[:,i].contiguous()).clamp_max(len(a)-1)+1 for i,a in enumerate(q)],1);z=m.logits(xx,ds,w);loss=F.binary_cross_entropy_with_logits(z,yy.expand_as(z),reduction='none').mean(1);return loss,float(sum(m.costs())),[float((a*torch.arange(1,len(a)+1)).sum()) for a in q]
 pool=[]
 for f in ([.5,1.] if mode=="compact" else [.25,.5,.75,1.]):
  ds=[max(1,round(w*f)) for w in m.widths]
  for name,ix,broad in [('joint',range(L),False),('joint_broad',range(L),True)]+[(f'single_{i}',[i],False) for i in range(L)]:
   mu=bm.clone();rho=br.clone()
   for i in ix:
    d=ds[i];lo=_inv_softplus(-math.log1p(-.9)/d);hi=_inv_softplus(-math.log1p(-.9)/max(1,d-1));a=hi+.5 if d==1 else (lo+hi)/2;b=.15 if d==1 else max(.015,min(.3,(hi-lo)/3));mu[i]=a;rho[i]=_inv_softplus((max(b,.25) if broad else b)-FLOOR)
   pool.append((f'{name}_{f}',mu,rho))
 c=ctx(seed+9110000+t,128,24);vals=[]
 for name,mu,rho in pool:
  a,k,_=ev(mu,rho,c);vals.append((float(a.mean())+k/scale,name,mu,rho))
 c=ctx(seed+9220000+t,512,64);b,bk,bew=ev(bm,br,c);rs=[]
 for kind in ['single','joint']:
  _,name,mu,rho=min((v for v in vals if v[1].startswith(kind)),key=lambda v:v[0]);a,k,ew=ev(mu,rho,c);d=b-a+(bk-k)/scale;rs.append(dict(name=name,loss=float(a.mean()),kl=k,expected_widths=ew,gain=float(d.mean()),se=float(d.std()/math.sqrt(len(d))),mu=mu.tolist(),rho=rho.tolist()))
 win=rs[0] if mode=='single' else max(rs,key=lambda r:r['gain']);accepted=apply and win['gain']>max(.001,2*win['se']);m.rate_mu.copy_(torch.tensor(win['mu'],dtype=bm.dtype) if accepted else bm);m.rate_rho.copy_(torch.tensor(win['rho'],dtype=br.dtype) if accepted else br)
 if accepted:opt.state.pop(m.rate_mu,None);opt.state.pop(m.rate_rho,None)
 return dict(step=t,widths=m.widths,dual=dual.multiplier,baseline_loss=float(b.mean()),baseline_kl=bk,baseline_expected_widths=bew,candidates=rs,accepted=accepted,winner=win['name'],screen_candidates=len(pool))
def run(job):
 task,seed,mode,steps,order,variant,*targets=job;target_nll=targets[0] if targets else .15;torch.set_num_threads(1);tr,va,_,hashes=g3.data(task,seed);x,y=tr;n=len(y);m=AblationModel(seed,2,96);m.ablation=variant;
 if variant=="no_archive":m.policy="discard"
 m.mode='scheduled';m.allocation_cap=96;initialize(m,'scheduled');opt=m.optimizer();dual=DualConstraint(target=target_nll);trace=[];constraint_trace=[];proposals=[];work=0;start=time.process_time();front=[2]*3;prev=None;trial=None;release=None;trials=[];events=[];deferred=[];pw=0;peak=6;viol=0;checks=0;step_viol=0;step_checks=0;mandatory_events=0;max_risk=0.;initial_width=m.widths;m.risk_seed=seed;opt=m.enforce(opt);mandatory_events+=int(m.widths!=initial_width)
 for t in range(1,steps+1):
  m.risk_step=t
  ids=torch.randperm(n,generator=g3.generator(seed+300000+t))[:32]
  if t%20==0:
   if mode=='scheduled':target=allocate(m,dual.ema,t,epsilon=dual.target)
   else:
    infeasible=dual.ema is None or dual.ema>dual.target
    if trial is not None and (t>=trial['end'] or not infeasible) and not (order=='after' and t%400==0 and t>=800):
     required=[m.required(i) for i in range(3)];release=[max(b,min(w,r+(2 if infeasible else 0))) for b,w,r in zip(trial['base'],m.widths,required)]
     trials.append(dict(**trial,closed=t,widths=m.widths,required=required,release=release.copy()));trial=None
    if t%200==0:
     gap=max(0.,(dual.target if dual.ema is None else dual.ema)-dual.target);progress=None if prev is None else (prev-gap)/max(prev,1e-12);trigger=gap>0 and progress is not None and progress<.10
     if trigger and trial is None and release is None and variant not in ("no_frontier","minimal"):
      base=tuple(m.widths);f=tuple(min(24,w+max(2,math.ceil(.25*w))) if w<24 else w for w in base)
      if f!=base:trial=dict(opened=t,end=t+int(mode),base=base,front=f)
     prev=gap;events.append(dict(step=t,ema=dual.ema,progress=progress,trigger=trigger,trial=trial,release=release))
    target=[]
    for i,w in enumerate(m.widths):
     need=min(m.budget,m.required(i)+(2 if infeasible else 0))
     if trial is not None:need=max(need,trial['front'][i])
     target.append(min(need,w+max(2,math.ceil(.25*w))) if need>w else min(w,max(need,release[i],w-2)) if release is not None else w if infeasible else max(need,w-2))
    if release is not None and all(w<=max(r,min(96,m.required(i)+(2 if infeasible else 0))) for i,(w,r) in enumerate(zip(target,release))):release=None
   target=tuple(max(a,b) for a,b in zip(target,m.required_all()));opt=m.resize(opt,m.safe_target(target));checks+=1;viol+=int(1-math.prod(1-m.tail(i,w) for i,w in enumerate(m.widths))>.01);peak=max(peak,sum(m.widths))
  work+=ablated_step(m,opt,dual,x[ids],y[ids],n,8000000+seed+t,t)
  old=m.widths;opt=m.enforce(opt);mandatory_events+=int(old!=m.widths);peak=max(peak,sum(m.widths));risk=m.risk();step_checks+=1;step_viol+=int(risk>.01+1e-12);max_risk=max(max_risk,risk)
  if t%400==0 and t>=800 and variant!="no_search":
   p=proposal(m,opt,dual,x,y,seed,t,(t<steps or steps==4000),mode);proposals.append(p);w=m.widths;pw+=p.get("proposal_work",(p["screen_candidates"]*128*24+3*512*64)*(2*w[0]+w[0]*w[1]+w[1]*w[2]+w[2]));print(task,seed,mode,t,'proposal',[(r['name'],round(r['gain'],5)) for r in p['candidates']],p['accepted'],flush=True)
   old=m.widths;opt=m.resize(opt,tuple(p["evaluated_widths"])) if p["accepted"] and "evaluated_widths" in p else opt;opt=m.enforce(opt);mandatory_events+=int(old!=m.widths);peak=max(peak,sum(m.widths));risk=m.risk();step_checks+=1;step_viol+=int(risk>.01+1e-12);max_risk=max(max_risk,risk)
  if order=='after' and t%400==0 and t>=800 and trial is not None and (t>=trial['end'] or (dual.ema is not None and dual.ema<=dual.target)):
   infeasible=dual.ema is None or dual.ema>dual.target
   required=[m.required(i) for i in range(3)];release=[max(b,min(w,r+(2 if infeasible else 0))) for b,w,r in zip(trial['base'],m.widths,required)]
   rec=dict(**trial,closed=t,widths=m.widths,required=required,release=release.copy(),after_proposal=True,accepted=bool(proposals and proposals[-1]['step']==t and proposals[-1]['accepted']));trials.append(rec);deferred.append(rec);trial=None
  if t%400==0 or t==steps:
   constraint_trace.append(dict(step=t,epsilon=dual.target,ema=dual.ema,multiplier=dual.multiplier))
   v=g3.evaluate(m,va,919191+seed,'DIVA-current',128);trace.append(dict(step=t,validation=v,work=work,proposal_work=pw,**g3.snap(m,opt,'DIVA-current')));print(task,seed,mode,t,v['accuracy'],v['nll'],m.widths,flush=True)
   if t%4000==0:trace[-1]['train_checkpoint']=g3.evaluate(m,tr,555+seed,'DIVA-current',128)
   (ROOT/f'{task}_{seed}_{variant}_{steps}_partial.json').write_text(json.dumps(dict(trace=trace,proposals=proposals)))
 train=g3.evaluate(m,tr,555+seed,'DIVA-current',128);saved=m.laws
 def full():
  q=[torch.zeros(w,dtype=torch.float64) for w in m.widths]
  for v in q:v[-1]=1
  return q
 m.laws=full;fv=g3.evaluate(m,va,919191+seed,'DIVA-current',128);m.laws=saved
 import hashlib
 def digest(items):
  h=hashlib.sha256()
  for v in items:
   h.update(str(tuple(v.shape)).encode());h.update(str(v.dtype).encode());h.update(v.detach().contiguous().numpy().tobytes())
  return h.hexdigest()
 state_hash=digest(m.parameters());optimizer_hash=digest(v for p in m.parameters() for k,v in sorted(opt.state.get(p,{}).items()) if torch.is_tensor(v));archive_hash=digest(v for pair in m.retired for v in pair)
 r=dict(predictive_constraint=dual.target,constraint_trace=constraint_trace,risk_repairs=getattr(m,"risk_repairs",[]),state_hash=state_hash,optimizer_hash=optimizer_hash,archive_hash=archive_hash,task=task,seed=seed,variant=variant,mode=mode,order=order,steps=steps,deferred=deferred,trace=trace,proposals=proposals,hashes=hashes,train=train,full_width_validation=fv,work=work,proposal_work=pw,events=events,trials=trials,open_trial=trial,peak=peak,checks=checks,violations=viol,overflow=1-math.prod(1-m.tail(i,w) for i,w in enumerate(m.widths)),total_cpu=time.process_time()-start,step_violations=step_viol,step_checks=step_checks,mandatory_events=mandatory_events,max_risk=max_risk);(ROOT/f'{task}_{seed}_{variant}_{steps}.json').write_text(json.dumps(r,indent=2,allow_nan=False));(ROOT/f'{task}_{seed}_{variant}_{steps}_partial.json').unlink(missing_ok=True);return task,seed,mode,trace[-1]['validation']
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=4000);p.add_argument('--seeds',nargs='+',type=int,default=[42]);p.add_argument('--variants',nargs='+',default=['baseline','no_aux','no_rb','no_search','no_frontier','prior_birth','no_archive']);p.add_argument('--workers',type=int,default=4);p.add_argument('--task',default='SpiralHard');a=p.parse_args();torch.set_num_threads(1)
 jobs=[(a.task,s,'400',a.steps,'after',v) for s in a.seeds for v in a.variants]
 with cf.ProcessPoolExecutor(max_workers=a.workers) as p:
  for f in cf.as_completed([p.submit(run,j) for j in jobs]):print('DONE',f.result(),flush=True)

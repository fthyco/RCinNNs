"""S4.11 native discovery, paired refinement. No test evaluation."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import argparse,importlib.util,json,math,sys,subprocess,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch
from s410_long import Model,optimizer,Alloc,cut,cost
from s42_opt import audit,natural,trust,snapshot,inclusion
from s43_grad import boundary_pairs,tail
from s44_controller import multiplier,update
from solution_transfer_s1 import generator,prefix
from torch.nn.functional import binary_cross_entropy_with_logits as bce
PIN='01db76599613b381e9433ce0512b87634edb9237'; ARMS=['log_adam','pi_adam','pi_natural']; TARGET=.15

def dump(p,r):
 p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def save(p,r):
 p=Path(p);tmp=p.with_suffix('.tmp');torch.save(r,tmp);os.replace(tmp,p)
def select(best,met,t,s):
 if met['feasible'] and (best is None or met['joint_kl']<best[0]):return (met['joint_kl'],t,s)
 return best
def state(m):return dict(widths=list(m.widths),mu=[p.detach().clone() for p in m.mu],rho=[p.detach().clone() for p in m.rho],rate_mu=m.rate_mu.detach().clone(),rate_rho=m.rate_rho.detach().clone())
def native(repo,b,out,steps,switch):
 torch.set_num_threads(1);dest=out/f'b{b}';dest.mkdir(parents=True,exist_ok=True)
 if (dest/'native.json').exists():
  r=json.loads((dest/'native.json').read_text());assert r['steps']==steps and r['switch']==switch;return
 assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==PIN
 assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--untracked-files=no'],text=True).strip()
 spec=importlib.util.spec_from_file_location('s411_native_p1',repo/'experiments/contribution_isolation/run.py');m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
 seed=9700+b;torch.manual_seed(seed);splits=m.p.spiral_block(14009000+b);tr,va,_=splits;hashes={k:m.p.dataset_fingerprint(*v) for k,v in zip(('train_sha256','validation_sha256','evaluation_sha256'),splits)};m.TARGET=TARGET
 # Preserve any failed original output without mistaking it for a complete run.
 raw=dest/'native_raw'
 if raw.exists():raw.rename(dest/f'native_raw_interrupted_{time.time_ns()}')
 rows,models,details=m.train_rcl(splits,hashes,seed,steps,raw,False,True)
 assert len(rows)==len(models)==steps//400
 assert details['step_violations']==0
 start=next(i for i,r in enumerate(rows) if r['step']==switch);anchor=state(models[start]);save(dest/'anchor.pt',dict(state=anchor,train=tr,val=va,hashes=hashes,switch=switch))
 best=None;trace=[];ev=191100000+b;maxerr=0.
 for row,model in zip(rows[start:],models[start:]):
  s=state(model);met=audit(s,tr,va,ev,128);err=abs(float(sum(model.costs()))-met['joint_kl']);maxerr=max(maxerr,err);assert err<1e-7 and abs(float(model.risk())-met['risk'])<1e-10 and list(row['widths'])==s['widths'];trace.append(dict(step=row['step'],**met));best=select(best,met,row['step'],s)
 end=state(models[-1]);chosen=best[2] if best else None;save(dest/'native.pt',dict(terminal=end,selected=chosen));dump(dest/'native.json',dict(block=b,arm='native',steps=steps,switch=switch,hashes=hashes,max_risk=details['max_risk'],transfer_max_kl_error=maxerr,trace=trace,selected_step=best[1] if best else None,terminal=audit(end,tr,va,ev+900000,2048),selected=audit(chosen,tr,va,ev+900000,2048) if best else None,details=details,test_scored=False))
 print('NATIVE COMPLETE',b,flush=True)

def refine(job):
 b,arm,out,steps,switch=job;torch.set_num_threads(1);dest=out/f'b{b}';f=dest/(arm+'.json');ck=dest/(arm+'.progress.pt');config=dict(block=b,arm=arm,steps=steps,switch=switch)
 if f.exists():assert all(json.loads(f.read_text())[k]==v for k,v in config.items());return
 a=torch.load(dest/'anchor.pt',weights_only=True);assert a['switch']==switch;s=a['state'];tr,va=a['train'],a['val'];x,y=tr;n=len(y);ev=191100000+b;v0=audit(s,tr,va,ev,128);m=Model(s);opt=optimizer(m);alloc=Alloc(True);ctrl='log' if arm=='log_adam' else 'pi';v=0. if ctrl=='log' else 1.;ema=v0['train']['conditional_nll'];best=select(None,v0,switch,s);trace=[dict(step=switch,**v0)];safe=v0['train']['upper95']<=.145;ng=0;fwd=back=0;maxrisk=m.risk();first=switch+1;elapsed=0.;ts=time.monotonic()
 if ck.exists():
  r=torch.load(ck,weights_only=False);assert r['config']==config;m=Model(r['state']);opt=optimizer(m);opt.load_state_dict(r['optimizer']);alloc.archive=r['archive'];alloc.events=r['events'];alloc.cap_repairs=r['cap_repairs'];first=r['step']+1
  ema,v,best,trace,safe,ng,fwd,back,maxrisk,elapsed=[r[k] for k in ('ema','v','best','trace','safe','ng','fwd','back','maxrisk','elapsed')]
 for t in range(first,steps+1):
  ids=torch.randperm(n,generator=generator(192000000+b+t))[:32];xx,yy=x[ids],y[ids];seed=193000000+b+t;S=8;i=(t-1)%3;K=min(m.widths[i],16);q=m.laws();opt.zero_grad(set_to_none=True);ds=m.sample(q,seed+13859,S);loss=bce(prefix(xx,ds,m.draws(seed,S)),yy.expand(S,-1),reduction='none').mean(1);d=loss.detach();bl=(d.sum()-d)/(S-1);parts=[((d-bl)*p.clamp_min(1e-300).log()[ds[:,j]-1]).mean() for j,p in enumerate(q)]
  if arm=='log_adam':
   with torch.no_grad():
    dd=m.sample(q,seed+222222,2*K);el=bce(prefix(xx,dd,m.draws(seed+333333,2*K)),yy.expand(2*K,-1),reduction='none').mean(1);dd=torch.cat((ds,dd));ed=torch.cat((d,el));eb=(ed.sum()-ed)/(len(ed)-1)
   parts=[((ed-eb)*p.clamp_min(1e-300).log()[dd[:,j]-1]).mean() for j,p in enumerate(q)];nf=S+2*K
  else:
   j,dl,p=boundary_pairs(m,xx,yy,q,i,seed,K,True);parts[i]=(tail(m,i)[j]*dl/p).mean() if len(j) else 0*m.rate_mu[i];nf=S+2*K if len(j) else S
  sc=sum(parts);fit=loss.mean();lam=multiplier(ctrl,v,ema-TARGET);obj=sum(m.costs(q))+lam*n*(fit+sc-sc.detach());nb=8
  if ema>TARGET:
   zz=prefix(xx,torch.tensor(m.widths).expand(4,-1),m.draws(seed+981231,4));aux=bce(zz,yy.expand(4,-1));obj=obj+.1*lam*n*(aux-aux.detach());nf+=4;nb+=4
  obj.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters());fwd+=nf*32*cost(m.widths);back+=nb*32*cost(m.widths)
  if arm=='pi_natural' and safe:
   old=snapshot(m);ps=[z.detach() for z in inclusion(m)];natural(m,True);trust(m,old,ps);ng+=1
  else:opt.step()
  ema=.9*ema+.1*float(fit.detach());v=update(ctrl,v,ema-TARGET,t);m,opt=alloc.enforce(m,opt,t,ema,t%100==0);maxrisk=max(maxrisk,m.risk());assert maxrisk<=.010000000001
  if t%400==0 or t==steps:
   met=audit(m.state(),tr,va,ev,128);trace.append(dict(step=t,ema=ema,lambda_effective=lam,widths=list(m.widths),**met));best=select(best,met,t,m.state());safe=met['train']['upper95']<=.145
   save(ck,dict(config=config,step=t,state=m.state(),optimizer=opt.state_dict(),archive=alloc.archive,events=alloc.events,cap_repairs=alloc.cap_repairs,ema=ema,v=v,best=best,trace=trace,safe=safe,ng=ng,fwd=fwd,back=back,maxrisk=maxrisk,elapsed=elapsed+time.monotonic()-ts))
   print('REFINE',b,arm,t,round(met['train']['upper95'],5),round(met['joint_kl'],3),flush=True)
 end=m.state();chosen=best[2] if best else None;save(dest/(arm+'.pt'),dict(terminal=end,selected=chosen));dump(f,dict(**config,hashes=a['hashes'],initial=v0,trace=trace,selected_step=best[1] if best else None,terminal=audit(end,tr,va,ev+900000,2048),selected=audit(chosen,tr,va,ev+900000,2048) if best else None,max_risk=maxrisk,forward_mac=fwd,backward_mac_proxy=back,natural_steps=ng,allocation_events=alloc.events,cap_repairs=alloc.cap_repairs,seconds=elapsed+time.monotonic()-ts,test_scored=False))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['native','refine']);p.add_argument('--repo',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=32000);p.add_argument('--switch',type=int,default=16000);p.add_argument('--blocks',type=int,nargs='+',default=list(range(1,6)));p.add_argument('--workers',type=int,default=4);a=p.parse_args();assert a.steps>a.switch>0 and a.steps%400==a.switch%400==0
 if a.phase=='native':
  for b in a.blocks:native(a.repo.resolve(),b,a.out.resolve(),a.steps,a.switch)
 else:
  jobs=[(b,arm,a.out.resolve(),a.steps,a.switch) for b in a.blocks for arm in ARMS]
  with ProcessPoolExecutor(max_workers=a.workers) as pool:list(pool.map(refine,jobs))

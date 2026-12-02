"""P22.D/P02: common same-family candidate pool, validation selection then fresh population.
Preserves reference categories, no theoretical-optimality or equal-work claim.
"""
import sys,csv,json,math,hashlib,zipfile,time,argparse
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'representational_complexity'));sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import corrective as c
from reference_solver import load_model
from quality import validate_pin
import torch
from diva.multilayer import inclusion
ROOT=Path(__file__).resolve().parents[3]
H=lambda r:0. if r==0 else -r*math.log(r)-(1-r)*math.log1p(-r)
KAPPAS=(.01,.025,.05,.1,.15)
GROUPS=('stable_native','independent_solver','diagnostic','combined')
EVAL_INPUT_SEED=6720184;EVAL_MC_SEED=6920002

def write(path,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with path.open('w') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def fresh_population(cfg):
 g=lambda s:torch.Generator().manual_seed(s);x=torch.rand(4096,generator=g(EVAL_INPUT_SEED),dtype=torch.float64);clean=(torch.sin(2*math.pi*cfg.m*x)>0).double();prob=clean*(1-cfg.noise)+(1-clean)*cfg.noise;y=(torch.rand(4096,generator=g(EVAL_INPUT_SEED+100000),dtype=torch.float64)<prob).double();return (torch.stack((x,torch.zeros_like(x)),1),y),prob,clean

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(exist_ok=False,parents=True);validate_pin();torch.set_num_threads(1);c.c.o.install('fused');c.c.RefModel.formulation='latent';z=zipfile.ZipFile(a.archive);manifest={n.strip():h for h,n in (l.split(None,1) for l in z.read('SHA256SUMS').decode().splitlines())};cache=a.out/'checkpoint_cache';cache.mkdir();rows=[];states={};seen=set();fail=[];records=[]
 def read(n):
  b=z.read(n);assert hashlib.sha256(b).hexdigest()==manifest[n],n;return b
 def add(name,source,kind,ck,sha,cached=None):
  if sha in seen:return
  seen.add(sha);cfg=SimpleNamespace(**ck['config']);
  if cfg.family!='oscillatory' or cfg.m not in (1,4) or cfg.n!=2048 or cfg.hetero or cfg.seed!=42 or cfg.data_seed!=314159 or cfg.scale is not None:return
  assert ck['base']==c.BASE;data,_,_,_,_=c.make(cfg);assert ck['hashes']==data[3],name
  path=cache/(sha+'.pt');torch.save(ck,path);states[name]=path;records.append(dict(id=name,source=source,kind=kind,sha256=sha,m=cfg.m,noise=cfg.noise,epsilon_training=cfg.epsilon));m=load_model(ck,cfg);kl=float(sum(m.costs()).detach());risk=m.risk();t=time.process_time()
  if cached:
   assert math.isclose(float(cached['joint_kl']),kl,rel_tol=1e-10,abs_tol=1e-10) and math.isclose(float(cached['risk']),risk,abs_tol=1e-10);val=float(cached['validation']);tr=float(cached['train']);origin='archived verified selection scores'
  else:
   val=c.evaluate(m,data[1],data[1][1],data[1][1],1024,2910001)[0]['conditional_nll'];tr=c.evaluate(m,data[0],data[0][1],data[0][1],1024,2910002)[0]['conditional_nll'];origin='new common train/validation MC'
  w=m.widths;e=[float(inclusion(v).sum()) for v in m.laws()];loop=ck.get('loop',{});row=dict(id=name,source=source,sha256=sha,kind=kind,m=cfg.m,noise=cfg.noise,epsilon_training=cfg.epsilon,joint_kl=kl,risk=risk,train=tr,validation=val,entropy=H(cfg.noise),expected_connections=2*e[0]+e[0]*e[1]+e[1]*e[2]+e[2],physical_connections=2*w[0]+w[0]*w[1]+w[1]*w[2]+w[2],train_work_proxy=loop.get('work',cached.get('train_work_proxy') if cached else None),proposal_work_proxy=loop.get('pw',cached.get('proposal_work_proxy') if cached else None),selection_eval_cpu=time.process_time()-t,selection_score_origin=origin);rows.append(row);print('candidate',len(rows),name,kl,val,flush=True)
 # Reuse all matching V5 pool members with exact prior selection seeds and state hashes.
 for r in csv.DictReader(read('11_priority_round4/frontier_v5/P02_CANDIDATE_POOL.csv').decode().splitlines()):
  if not r['task'].startswith(('oscillatory_m1_noise','oscillatory_m4_noise')):continue
  raw=read(r['checkpoint']);assert hashlib.sha256(raw).hexdigest()==r['sha256'];path=cache/'temp.pt';path.write_bytes(raw);ck=torch.load(path,weights_only=False);path.unlink();kind='stable_native' if r['kind']=='stable_native' else 'independent_solver' if r['kind']=='independent_solver' else 'diagnostic';add(r['id'],r['checkpoint'],kind,ck,r['sha256'],r)
 # Include all verified P22 stable candidates, dedup aliases, even training-target failures.
 for r in csv.DictReader((ROOT/'results/P22_CROSSED_RESULTS_VERIFIED.csv').open()):
  if not r.get('checkpoint_sha256'):continue
  sha=r['checkpoint_sha256'];source=r['source']+'/checkpoint.pt'
  if source.startswith('13_round6/'):
   path=ROOT/source.removeprefix('13_round6/');assert hashlib.sha256(path.read_bytes()).hexdigest()==sha;ck=torch.load(path,weights_only=False)
  else:
   raw=read(source);assert hashlib.sha256(raw).hexdigest()==sha;path=cache/'temp.pt';path.write_bytes(raw);ck=torch.load(path,weights_only=False);path.unlink()
  add(r['name'],source,'stable_native',ck,sha)
 # New reference attempts with complete states. Reference failures also enter common pool.
 for path in sorted((ROOT/'runs').glob('P02_*/checkpoint.pt')):
  ck=torch.load(path,weights_only=False);sha=hashlib.sha256(path.read_bytes()).hexdigest();add(path.parent.name,'13_round6/'+str(path.relative_to(ROOT)),'independent_solver',ck,sha)
 c.atomic_json(a.out/'P22_REFERENCE_REGISTRY.json',records);write(a.out/'P22_CANDIDATE_POOL.csv',rows);selected=[]
 for m in (1,4):
  for noise in (0.,.02,.05,.1,.2,.3):
   h=H(noise)
   for group in GROUPS:
    prev=math.inf
    for k in (KAPPAS+(.2,.3,.5) if noise==0. else KAPPAS):
     eps=h+k;eligible=[r for r in rows if r['m']==m and r['noise']==noise and (group=='combined' or r['kind']==group) and max(r['train'],r['validation'])<=eps and r['risk']<=.01+1e-12] if eps<math.log(2) else [];win=min(eligible,key=lambda r:(r['joint_kl'],r['id'])) if eligible else None
     if win:assert win['joint_kl']<=prev+1e-10;prev=win['joint_kl']
     selected.append(dict(m=m,noise=noise,group=group,kappa=k,epsilon=eps,eligible_count=len(eligible),candidate=win['id'] if win else '',joint_kl=win['joint_kl'] if win else '',train=win['train'] if win else '',validation=win['validation'] if win else '',risk=win['risk'] if win else '',status='blocked_controller_domain' if eps>=math.log(2) else 'selected' if win else 'no_candidate'))
 write(a.out/'P22_SELECTION_LOCK.csv',selected);lock=hashlib.sha256((a.out/'P22_SELECTION_LOCK.csv').read_bytes()).hexdigest();c.atomic_json(a.out/'selection_manifest.json',dict(selection_sha256=lock,selection_seeds=[2910001,2910002],eval_input_seed=EVAL_INPUT_SEED,eval_mc_seed=EVAL_MC_SEED,mc=1024,warning='development pool, no re-selection after population scoring'))
 confirm={}
 for name in sorted({r['candidate'] for r in selected if r['candidate']}):
  ck=torch.load(states[name],weights_only=False);cfg=SimpleNamespace(**ck['config']);m=load_model(ck,cfg);xy,prob,clean=fresh_population(cfg);pop,_=c.evaluate(m,xy,prob,clean,1024,EVAL_MC_SEED);confirm[name]=pop;print('confirmed',name,pop['conditional_excess'],flush=True)
 c.atomic_json(a.out/'P22_POPULATION_CONFIRMATION.json',confirm)
 for r in selected:
  if not r['candidate']:continue
  pop=confirm[r['candidate']];r.update(population=pop['conditional_nll'],population_excess=pop['conditional_excess'],mc_se=pop['conditional_mc_se'],status='confirmed_point_estimate' if pop['conditional_nll']<=r['epsilon'] else 'population_infeasible',mc_ci_crosses=pop['conditional_mc_ci95'][0]<=r['epsilon']<=pop['conditional_mc_ci95'][1])
 write(a.out/'P22_EXCESS_MATCHED_FRONTIER.csv',selected);gaps=[]
 for r in selected:
  if r['group']!='stable_native':continue
  for group in ('independent_solver','diagnostic'):
   ref=next(v for v in selected if (v['m'],v['noise'],v['kappa'],v['group'])==(r['m'],r['noise'],r['kappa'],group));ok=r['status']==ref['status']=='confirmed_point_estimate';g=r['joint_kl']-ref['joint_kl'] if ok else None;gaps.append(dict(m=r['m'],noise=r['noise'],kappa=r['kappa'],comparison=group,stable=r['candidate'],reference=ref['candidate'],stable_kl=r['joint_kl'],reference_kl=ref['joint_kl'],relative_gap=g/ref['joint_kl'] if ok and ref['joint_kl']>0 else None,status='jointly_feasible' if ok else 'insufficient_feasible_reference'))
 write(a.out/'P22_REFERENCE_GAPS.csv',gaps);assert hashlib.sha256((a.out/'P22_SELECTION_LOCK.csv').read_bytes()).hexdigest()==lock
 for p in cache.iterdir():p.unlink()
 cache.rmdir()
if __name__=='__main__':main()

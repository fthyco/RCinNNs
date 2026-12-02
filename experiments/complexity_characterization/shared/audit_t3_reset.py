import json,csv,math,sys,hashlib
from pathlib import Path
from types import SimpleNamespace
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'experiments/representational_complexity'),str(R/'experiments/priority_investigations')]
import corrective as c
from reference_solver import load_model
import torch
torch.set_num_threads(1);c.c.o.install('fused');c.c.RefModel.formulation='latent'
rows=[]; stages=[]
for r in json.loads((R/'t3_reset_manifest.json').read_text()):
 d=R/'t23_runs'/r['id'];ref=R/'runs'/r['paired_id'];s=d/'summary.json'
 if not s.exists():continue
 row=dict(id=r['id'],block=r['block'],m=r['m']);v=json.loads(s.read_text());rv=json.loads((ref/'summary.json').read_text())
 try:
  assert all(v['config'][k]==val for k,val in r['config'].items());assert all(v['config'][k]==val for k,val in rv['config'].items() if k!='sequential_arm')
  a=SimpleNamespace(**v['config']);data=c.make(a)[0];check=0
  for t in (2000,4000,6000,8000):
   p=d/f'stage_{t}_checkpoint.pt';ck=torch.load(p,weights_only=False);stage=json.loads((d/f'stage_{t}.json').read_text());old=json.loads((ref/f'stage_{t}.json').read_text());assert ck['step']==t and ck['base']==c.BASE and ck['stage_hashes']==stage['hashes']==old['hashes'];m=load_model(ck,a);kl=[float(z.detach()) for z in m.costs()];assert math.isclose(sum(kl),stage['joint_kl'],rel_tol=1e-7,abs_tol=1e-7);assert m.risk()<=.01+1e-12
   if t==2000:
    oc=torch.load(ref/f'stage_{t}_checkpoint.pt',weights_only=False);assert ck['widths']==oc['widths']; initial_max_abs_diff=max(float((x-oc['model'][n]).abs().max()) for n,x in ck['model'].items()); row['initial_stage_strict_1e_12']=initial_max_abs_diff<=1e-12; row['initial_stage_max_abs_diff']=initial_max_abs_diff; assert math.isclose(stage['population']['conditional_nll'],old['population']['conditional_nll'],abs_tol=1e-12,rel_tol=0) and stage['work']==old['work'] and stage['proposal_work']==old['proposal_work']
   stages.append(dict(id=r['id'],block=r['block'],m=r['m'],step=t,n=stage['N'],status=stage['status'],conditional_nll=stage['population']['conditional_nll'],marginal_nll=stage['population']['marginal_nll'],joint_kl=sum(kl),structural_kl=kl[0],weight_kl=sum(kl[1:]),risk=m.risk(),total_work=stage['work']+stage['proposal_work'],checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest()));check+=1
  audits=[json.loads((d/f'reset_audit_{t}.json').read_text()) for t in (2001,4001,6001)];assert all(x['weight_optimizer_preserved'] and x['dual_preserved'] and x['risk']<=.01+1e-12 for x in audits);assert v['risk_violations']==0
  row.update(audit='pass',status=v['status'],nll=v['population']['conditional_nll'],retain_nll=rv['population']['conditional_nll'],marginal_nll=v['population']['marginal_nll'],joint_kl=sum(v['final']['kl']),retain_joint_kl=sum(rv['final']['kl']),work=v['final']['work']+v['final']['proposal_work'],retain_work=rv['final']['work']+rv['final']['proposal_work'],risk_checks=v['risk_checks'],risk_violations=v['risk_violations'],stage_audits=check,transition_audits=len(audits),resizes=sum(x['old_widths']!=x['new_widths'] for x in audits),wall_seconds=v['wall_seconds'])
 except Exception as e:row.update(audit='fail',error=repr(e))
 rows.append(row)
for n,rs in [('t3_reset_audit.csv',rows),('t3_reset_stage_audit.csv',stages)]:
 if rs:
  with (R/n).open('w',newline='') as f:
   w=csv.DictWriter(f,list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
print(rows)

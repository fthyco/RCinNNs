"""Counterfactual state-transfer audit on already executed retain checkpoints, no retraining."""
import sys,json,torch,hashlib
from pathlib import Path
from types import SimpleNamespace
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'experiments/representational_complexity'),str(R/'experiments/priority_investigations')]
import corrective as c
from reference_solver import load_model
from coordinate_identity import keys
torch.set_num_threads(1);c.c.o.install('fused');c.c.RefModel.formulation='latent'
rows=[]
for b in range(1,11):
 for t in (2000,4000,6000):
  p=R/'runs'/f'C3_b{b:02}_retain'/f'stage_{t}_checkpoint.pt'; row=dict(block=b,stage=t)
  try:
   ck=torch.load(p,weights_only=False);a=SimpleNamespace(**ck['config']);m=load_model(ck,a);opt=m.optimizer();opt.load_state_dict(ck['optimizer']);ref=c.c.RefModel(a.seed,2,96);c.c.g.initialize(ref,'scheduled')
   def state(m):
    out=[]
    for j,(x,y) in enumerate(zip(m.mu,m.rho)):
     rk,rv=m.retired[j];out.append({int(k):tuple(v) for k,v in zip(torch.cat([keys(x.shape),rk]).tolist(),torch.cat([torch.stack([x.detach().flatten(),y.detach().flatten()],1),rv]).tolist())})
    return out
   before=state(m); widths=list(m.widths); old=[p.detach().clone() for p in (m.rate_mu,m.rate_rho)]; old_active=[p.detach().clone() for p in list(m.mu)+list(m.rho)]
   with torch.no_grad():m.rate_mu.copy_(ref.rate_mu);m.rate_rho.copy_(ref.rate_rho)
   opt.state.pop(m.rate_mu,None);opt.state.pop(m.rate_rho,None);opt=m.enforce(opt);after=state(m)
   assert all(k in j and j[k]==v for i,j in zip(before,after) for k,v in i.items());assert m.risk()<=.01+1e-12;assert torch.equal(m.rate_mu,ref.rate_mu) and torch.equal(m.rate_rho,ref.rate_rho)
   row.update(status='pass',before_widths=widths,after_widths=list(m.widths),new_coordinates=sum(len(j)-len(i) for i,j in zip(before,after)),retained_coordinates=sum(len(i) for i in before),risk=m.risk(),posterior_changed=any(not torch.equal(x,y) for x,y in zip(old,(m.rate_mu,m.rate_rho))))
  except Exception as e:row.update(status='fail',error=repr(e))
  rows.append(row)
(R/'t3_reset_preflight.json').write_text(json.dumps(rows,indent=2));print('reset mapping:',sum(r['status']=='pass' for r in rows),'/',len(rows),'; physical resize:',sum(r.get('before_widths')!=r.get('after_widths') for r in rows if r['status']=='pass'));print([r for r in rows if r['status']!='pass'][:3])

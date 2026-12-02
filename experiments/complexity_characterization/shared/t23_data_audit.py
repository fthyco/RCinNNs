import json,sys,math
from pathlib import Path
from types import SimpleNamespace
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R/'experiments/representational_complexity'),str(R/'experiments/priority_investigations/round6')]
import corrective as c,t123_extended as e,quality as q
import torch
torch.set_num_threads(1)
rows=json.loads((R/'t23_manifest.json').read_text());results=[]; seen={}; pair={}
for r in rows:
 a=SimpleNamespace(family='oscillatory',noise=0.,hetero=False,teacher_nested=False,teacher_depth=1,teacher_id=0,profile='native',entropy_target=.15,**{})
 vars(a).update(r['config']); data,p,clean,rho,meta=q.quality_make(a) if r['group']=='T3A' else e.data(a); tr,va,te,hs=data;key=(r['group'],r['block'],r['m']); xsets=[set(x[:,0].tolist()) for x,y in (tr,va,te)];assert not (xsets[0]&xsets[1] or xsets[0]&xsets[2] or xsets[1]&xsets[2]);
 if key not in pair:pair[key]=(tr[0].clone(),va[0].clone(),te[0].clone(),va[1].clone(),te[1].clone(),torch.bincount(tr[1].long(),minlength=2))
 old=pair[key];assert torch.equal(va[0],old[1]) and torch.equal(te[0],old[2]);
 if r['group']!='T3A':assert torch.equal(tr[0],old[0])
 if r['group']=='T3A':assert torch.equal(va[1],old[3]) and torch.equal(te[1],old[4]) and torch.equal(torch.bincount(tr[1].long(),minlength=2),old[5])
 if r['group']=='T2A':assert abs(meta['theoretical_entropy']-.15)<1e-9
 # Independent input population across data seed blocks, not across tasks within a block.
 sk=(r['group'],r['block']); seen.setdefault(sk,set()).update(*xsets)
 results.append(dict(id=r['id'],group=r['group'],block=r['block'],m=r['m'],paired=True,leakage=False,hashes=hs))
for (g,b),s in seen.items():
 for (h,z),t in seen.items():
  if g==h and b<z:assert not s&t,(g,b,z)
(R/'t23_data_audit.json').write_text(json.dumps(dict(runs=len(results),paired=True,no_split_leakage=True,no_cross_block_overlap=True,rows=results),indent=2));print('data checks',len(results),'passed')

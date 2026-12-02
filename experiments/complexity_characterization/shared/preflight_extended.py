from pathlib import Path
import sys, math, json, copy
sys.path.insert(0,str(Path(__file__).resolve().parent/'experiments'/'representational_complexity'))
import t123_extended as x
import torch
from types import SimpleNamespace
from diva.data import dataset_fingerprint
torch.set_num_threads(1)
a=SimpleNamespace(family='oscillatory',m=1,n=2048,noise=.1,hetero=False,teacher_depth=1,teacher_id=0,data_seed=90000101,teacher_nested=False,profile='native',entropy_target=.15)
rows=[]
for family in ('oscillatory','checkerboard'):
  for m in (1,2,4):
    a.family=family;a.m=m;a.profile='homogeneous';base=x.data(a);p0=base[0][2][0];c0=base[2]
    for profile in ('homogeneous','heterogeneous','localized','boundary','away'):
      a.profile=profile;d=x.data(a);assert torch.equal(d[0][2][0],p0) and torch.equal(d[2],c0)
      assert abs(d[4]['theoretical_entropy']-.15)<1e-10
      assert abs(d[4]['sample_entropy']-.15)<.02
      rows.append(dict(test='matched_entropy',family=family,m=m,profile=profile,sample_entropy=d[4]['sample_entropy']))
a.family='teacher';a.teacher_nested=True;a.profile='native';a.noise=0
for m in (1,2,4,8,16):
  a.m=m;d=x.data(a);assert abs(float(d[2].mean())-.5)<.04;rows.append(dict(test='teacher_balance',m=m,positive=float(d[2].mean())))
a.family='oscillatory';a.teacher_nested=False;a.m=1;a.noise=.1;d=x.data(a);h,info=x.estimate_entropy(d[0][0]);assert abs(h-x.H(.1))<.08;rows.append(dict(test='training_only_noise_estimation',entropy=h,oracle=x.H(.1),**info))
# Confirm independent input streams of the candidate confirmation seed namespace.
a.noise=0;seen=set()
for i in range(10):
  a.data_seed=130000001+2000000*i;d=x.data(a)
  for split in d[0][:3]:
    v=set(map(tuple,split[0].tolist()));assert not (seen&v);seen|=v
rows.append(dict(test='cross_block_input_overlap',blocks=10,unique_points=len(seen),overlaps=0))
Path('extended_preflight.json').write_text(json.dumps(rows,indent=2));print('PASS',len(rows))

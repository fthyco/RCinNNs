"""Deterministic training-only audit of frozen T2C data and noise adjustment; not training evidence."""
import sys,json,csv,math
from pathlib import Path
from types import SimpleNamespace
R=Path(__file__).resolve().parent
sys.path[:0]=[str(R/'experiments/representational_complexity')]
import t123_extended as ext
import torch
torch.set_num_threads(1)
p=ext.c.parser();p.add_argument('--teacher-nested',action='store_true');p.add_argument('--profile',default='native');p.add_argument('--entropy-target',type=float,default=.15);p.add_argument('--policy',default='raw');p.add_argument('--kappa',type=float,default=.15)
rows=[]
for r in json.loads((R/'t23_manifest.json').read_text()):
 if r['group']!='T2C' or r['arm']!='estimated':continue
 args=['--out','/tmp/t2c_estimator_preflight_unused']
 for k,v in r['config'].items():args+=['--'+k.replace('_','-'),str(v)]
 a=p.parse_args(args);d=ext.data(a);train=d[0][0];h,info=ext.estimate_entropy(train);true=ext.H(a.noise)
 rows.append(dict(block=r['block'],model_seed=a.seed,data_seed=a.data_seed,train_sha256=d[0][3]['train_sha256'],n=info['n'],true_flip=a.noise,estimated_flip=info['estimated_flip'],flip_error=info['estimated_flip']-a.noise,true_entropy=true,estimated_entropy=h,entropy_error=h-true,oracle_epsilon=true+a.kappa,estimated_epsilon=h+a.kappa))
with (R/'t2c_estimator_preflight.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
print('blocks',len(rows),'flip_MAE',sum(abs(r['flip_error']) for r in rows)/len(rows),'entropy_MAE',sum(abs(r['entropy_error']) for r in rows)/len(rows),'range',min(r['estimated_flip'] for r in rows),max(r['estimated_flip'] for r in rows))

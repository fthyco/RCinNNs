"""Matched-entropy fixed Bayesian adapter; archived reference objective unchanged."""
from pathlib import Path
import fixed_bayesian as f
import t123_extended as e
if __name__=='__main__':
 p=f.c.parser();p.add_argument('--profile',choices=['homogeneous','heterogeneous','localized','boundary','away'],required=True);p.add_argument('--entropy-target',type=float,default=.15);p.add_argument('--policy',choices=['oracle'],default='oracle');p.add_argument('--kappa',type=float,default=.05);a=p.parse_args();a.teacher_nested=False;assert a.initial=='16' and a.n==2048 and a.scale in (None,2048);d=e.data(a);a.epsilon=d[4]['theoretical_entropy']+a.kappa;f.c.make=lambda _:d;f.run(a);f.c.atomic_json(a.out/'config.json',{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()});f.c.atomic_json(a.out/'data.json',d[4])

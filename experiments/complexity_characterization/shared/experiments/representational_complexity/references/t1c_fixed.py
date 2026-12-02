"""T1.C adapter: archived fixed Bayesian diagnostic, paired task generators."""
import fixed_bayesian as f
import teacher2d
from generators.controlled import make
from pathlib import Path
if __name__=='__main__':
    a=f.c.parser().parse_args()
    assert a.initial=='16' and a.scale==a.n==2048
    f.c.make=teacher2d.make if a.family=='teacher' else make
    f.run(a)
    f.c.atomic_json(a.out/'config.json',{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()})

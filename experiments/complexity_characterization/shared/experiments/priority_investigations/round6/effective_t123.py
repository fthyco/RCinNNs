"""Fixed-effective-likelihood-pressure diagnostic. Not native DIVA.
Keeps EMA/controller state for allocation logic, but freezes lambda*s.
"""
import sys, math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'representational_complexity'))
import corrective as c

def main():
    p=c.parser();p.add_argument('--effective-weight',type=float,required=True);a=p.parse_args();assert a.effective_weight>0;scale=a.n if a.scale is None else a.scale;fixed=a.effective_weight/scale
    base=c.c.g.DualConstraint
    class FixedPressure(base):
        @property
        def multiplier(self):return fixed
        def observe_train_nll(self,nll):
            super().observe_train_nll(nll)
            self.log_lambda=math.log(fixed)
    c.c.g.DualConstraint=FixedPressure;c.run(a)
if __name__=='__main__':main()

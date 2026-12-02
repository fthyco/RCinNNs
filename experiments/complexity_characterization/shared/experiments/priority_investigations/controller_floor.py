"""P1.2 isolated lower-bound intervention. All other Stable paths unchanged."""
import sys,math,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'representational_complexity'))
import corrective as c

def main():
    p=c.parser();p.add_argument('--dual-min',type=float,choices=[1.,.1,.01,.001],required=True);a=p.parse_args();native=c.c.g.DualConstraint;trace=[]
    class Diagnostic(native):
        def __init__(self,**kwargs):
            assert 'minimum' not in kwargs;super().__init__(minimum=a.dual_min,**kwargs)
        def observe_train_nll(self,nll):
            v=super().observe_train_nll(nll);trace.append(dict(step=self.updates,loss=nll,ema=self.ema,epsilon=self.target,residual=self.ema-self.target,slack=self.target-self.ema,multiplier=self.multiplier,effective_multiplier=self.multiplier*(a.n if a.scale is None else a.scale),lower=math.isclose(v,self.minimum,rel_tol=1e-12),upper=math.isclose(v,self.maximum,rel_tol=1e-12)));return v
    c.c.g.DualConstraint=Diagnostic
    try:c.run(a)
    finally:
        if a.out.exists():
            c.atomic_json(a.out/'controller_trace.json',trace)
            if trace:c.atomic_json(a.out/'controller_summary.json',dict(updates=len(trace),fraction_lower=sum(t['lower'] for t in trace)/len(trace),fraction_upper=sum(t['upper'] for t in trace)/len(trace),final=trace[-1]))
if __name__=='__main__':main()

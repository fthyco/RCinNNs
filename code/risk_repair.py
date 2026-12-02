"""Finite-cap joint risk repair for independent width laws."""
import math
from dataclasses import dataclass
EPS=.01
TOL=1e-12
@dataclass(frozen=True)
class Allocation:
    status: str
    widths: tuple
    initial_risk: float
    risk: float
    cap_risk: float | None
    increments: int
class RepresentationInfeasible(RuntimeError): pass

def joint_risk(mu,sigma,cuts,widths):
    return 1-math.prod(1-.5*math.erfc((a-cuts[w-1])/(b*math.sqrt(2))) for a,b,w in zip(mu,sigma,widths))

def repair(mu,sigma,cuts,initial,delta=EPS):
    """Never shrink initial; only repair if necessary. No min-cost claim."""
    mu,sigma,cuts,initial=map(tuple,(mu,sigma,cuts,initial));cap=len(cuts)
    if (not initial or len(mu)!=len(sigma) or len(mu)!=len(initial) or not 0<delta<1 or not cap or any(not isinstance(w,int) or not 1<=w<=cap for w in initial) or any(not math.isfinite(a) for a in (*mu,*sigma,*cuts)) or any(b<=0 for b in sigma) or any(a<b for a,b in zip(cuts,cuts[1:]))):
        raise ValueError('invalid representation inputs')
    risk=lambda w:joint_risk(mu,sigma,cuts,w)
    r0=risk(initial)
    if r0<=delta+TOL:return Allocation('unchanged',initial,r0,r0,None,0)
    capw=(cap,)*len(initial);rc=risk(capw)
    if rc>delta+TOL:return Allocation('infeasible',capw,r0,rc,rc,0)
    w=list(initial);current=r0;increments=0
    while current>delta+TOL:
        options=[]
        for i in range(len(w)):
            if w[i]<cap:
                trial=w.copy();trial[i]+=1;options.append((risk(trial),i))
        if not options:raise RuntimeError('feasible cap was not reached')
        current,i=min(options);w[i]+=1;increments+=1
    return Allocation('repaired',tuple(w),r0,current,rc,increments)

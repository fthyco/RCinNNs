"""Finite, preregistered coverage conditions; aliases deduplicated by configuration."""
import math,json,itertools
from pathlib import Path

def entropy(r):return -r*math.log(r)-(1-r)*math.log1p(-r) if r else 0.
def conditions():
    rows={}
    def add(name,**kw):
        base=dict(family='oscillatory',m=1,n=2048,noise=0.,epsilon=.15,initial='2',posterior='reference',steps=8000,mc=1024,seed=42,data_seed=314159);base.update(kw);key=json.dumps(base,sort_keys=True);rows.setdefault(key,dict(aliases=[],config=base,status='blocked' if not 0<base['epsilon']<math.log(2) else 'not_executed'))['aliases'].append(name)
    for m in [1,2,4,8,16]:add(f'T1_m{m}',m=m)
    for m in [1,2,4,8]:add(f'T1_checker{m}',family='checkerboard',m=m)
    for d,w,r in itertools.product([1,3],[2,4,8,16,32],range(3)):add(f'T1_teacher{d}_{w}_{r}',family='teacher',m=w,teacher_depth=d,teacher_id=r)
    for m,r in sorted(set(itertools.product([1],[0,.02,.05,.1,.2,.3]))|set(itertools.product([1,4,16],[0,.1,.2]))):
        for arm,e in [('raw',.15),('oracle05',entropy(r)+.05),('oracle15',entropy(r)+.15)]:add(f'T2_m{m}_r{r}_{arm}',m=m,noise=r,epsilon=e)
    for r in [.1,.2,.3]:
        for k in [.05,.15]:add(f'T2_hetero{r}_oracle{k}',noise=r,hetero=True,epsilon=entropy(r)/2+k)
    for m,r in [(1,0),(4,0),(1,.1)]:
        for n in [128,256,512,1024,2048,4096,8192]:
            for s in [None,2048]:add(f'T3_m{m}_r{r}_N{n}_s{s}',m=m,noise=r,n=n,scale=s,epsilon=entropy(r)+.15)
    for n,s in itertools.product([128,2048,8192],repeat=2):add(f'T3_factorial_N{n}_s{s}',n=n,scale=s)
    for m in [1,4]:
        for w in [2,4,8,16,32,64]:add(f'T4_m{m}_w{w}',m=m,initial=str(w))
        for post in ['low','medium','high']:add(f'T4_m{m}_{post}',m=m,initial='96',posterior=post)
    for w in ['2,16,32','32,16,2','8,32,8','32,8,32','16,16,16']:add(f'T4_asym_{w}',m=4,initial=w)
    for m,r in [(1,0),(4,0),(1,.1)]:
        for e in [.05,.1,.15,.2,.3,.5]:add(f'T5_m{m}_r{r}_eps{e}',m=m,noise=r,epsilon=e)
    return list(rows.values())
if __name__=='__main__':print(json.dumps(conditions(),indent=2))

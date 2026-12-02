"""T3 controlled objective intervention; NOT unchanged stable DIVA."""
import argparse, inspect
from pathlib import Path
import preflight as p

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);parser.add_argument('--n',type=int,default=128);parser.add_argument('--nref',type=int,default=2048);parser.add_argument('--steps',type=int,default=8000);parser.add_argument('--seed',type=int,default=42);parser.add_argument('--data-seed',type=int,default=314159);parser.add_argument('--m',type=int,default=1);parser.add_argument('--noise',type=float,default=0.);parser.add_argument('--epsilon',type=float,default=.15);parser.add_argument('--initial',type=int,default=2);parser.add_argument('--mc',type=int,default=1024);a=parser.parse_args()
    if a.nref<=0:parser.error('nref must be positive')
    original=p.c.monte_carlo_gradients.install
    def install(g,sw,sd,binary):
        counters=original(g,sw,sd,binary);step=g.ablated_step
        def fixed(model,opt,dual,x,y,n,seed,t):
            return step(model,opt,dual,x,y,a.nref,seed,t)
        g.ablated_step=fixed;return counters
    p.c.monte_carlo_gradients.install=install
    src=inspect.getsource(p.c.pairwise)
    needle='scale=dual.multiplier*n;'
    if src.count(needle)!=1:raise RuntimeError('frozen proposal scale changed')
    src=src.replace(needle,f'scale=dual.multiplier*{a.nref};')
    exec(compile(src,'<registered T3 fixed likelihood scale>','exec'),p.c.__dict__)
    p.run(a)
if __name__=='__main__':main()

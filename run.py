"""Stable DIVA reference runner (historical SpiralHard development split)."""
import argparse, math, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--steps', type=int, default=8000)
    p.add_argument('--epsilon', type=float, default=.15)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--check', action='store_true', help='Run certified-screening smoke check only')
    a = p.parse_args()
    if a.steps <= 0 or not math.isfinite(a.epsilon) or a.epsilon <= 0:
        p.error('steps and epsilon must be positive and finite')
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[k]='1'
    sys.path[:0] = [str(ROOT/'code'), str(ROOT/'code'/'src')]
    import certified_screening as c
    c.ROOT = out
    if a.check:
        c.check()
    else:
        c.run((a.seed, a.steps, True, a.epsilon))

if __name__ == '__main__':
    main()

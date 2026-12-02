from pathlib import Path
import argparse, shutil
p=argparse.ArgumentParser();p.add_argument('p4_code',type=Path);p.add_argument('dest',type=Path);a=p.parse_args()
shutil.copytree(a.p4_code,a.dest,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
f=a.dest/'monte_carlo_gradients.py';s=f.read_text();old='if dual.ema is None or dual.ema>dual.target:';assert s.count(old)==1
s=s.replace(old,'if AUX_ENABLED and (dual.ema is None or dual.ema>dual.target):');s=s.replace('import torch\n','import torch\nAUX_ENABLED=True\n',1);f.write_text(s)

"""Data loaders and synthetic matched episodes."""
import hashlib
import json
import numpy as np
import torch

def make_xor_data(seed:int,n:int=96)->tuple[torch.Tensor,torch.Tensor]:
    if type(seed) is not int or seed < 0 or type(n) is not int or n<8:
        raise ValueError('nonnegative seed and n>=8 required')
    g=torch.Generator(device='cpu').manual_seed(seed)
    x=torch.rand((n,2),generator=g,dtype=torch.float64)*2-1
    y=((x[:,0]*x[:,1])<0).long()
    return x,y

def examples(seed,n,task):
    x,_=make_xor_data(seed,n)
    x=x.float().double()
    y=(x.prod(1)<0 if task=="xor" else x.square().sum(1)>.42).double()
    return x,y

def dataset_fingerprint(x,y):
    h=hashlib.sha256()
    h.update(x.numpy().tobytes())
    h.update(y.numpy().tobytes())
    return h.hexdigest()

def episode(task,n,replicate):
    uid=(0 if task=="xor" else 10000)+n*10+replicate
    train=examples(171000+uid,n,task)
    val=examples(181000+uid,256,task)
    # Independent locked evaluation examples (never used for checkpoint selection).
    evaluation=examples(201000+uid,1024,task)
    return uid, train, val, evaluation, {
        "train_sha256":dataset_fingerprint(*train),
        "validation_sha256":dataset_fingerprint(*val),
        "evaluation_sha256":dataset_fingerprint(*evaluation),
    }

def load(path, source=False):
    with np.load(path, allow_pickle=False) as a:
        meta = json.loads(str(a["metadata"]))
        x = torch.from_numpy(a["x_source" if source else "x"].copy()).double()
        y = torch.from_numpy(a["y"].copy()).double()
        idx = {k: torch.from_numpy(a[k].copy()).long() for k in ("train","val","test")}
    if x.ndim != 2 or y.shape != (len(x),) or not torch.isfinite(x).all():
        raise ValueError("invalid binary matrix")
    if not torch.equal(torch.cat(list(idx.values())).sort().values, torch.arange(len(x))):
        raise ValueError("invalid split partition")
    if not set(y.tolist()) <= {0.,1.} or set(y[idx["train"]].tolist()) != {0.,1.}:
        raise ValueError("invalid binary labels")
    return {k: (x[i], y[i]) for k,i in idx.items()}, meta


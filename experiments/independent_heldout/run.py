"""E10: independent SpiralHard data blocks, pinned Stable, no held-out feedback."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
import time

ROOT = Path(__file__).resolve().parents[2]
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "code" / "src")]
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from diva.data import dataset_fingerprint
import certified_screening as stable
import fixed_bayesian as fixed
from predictive_evaluation import evaluate

PIN = "c42ca65d3586e04faf03a45e808c56c40e09fa56"
SEEDS = (42, 123, 456, 789, 1000)
METHODS = ("diva", "bayes24", "bayes32", "mlp24")

def raw_spiral(seed, n):
    # Same SpiralHard class geometry/noise as Stable, independent draws.
    rng = np.random.RandomState(seed)
    def arm():
        t = np.sqrt(rng.rand(n)) * 8 * np.pi
        return np.stack((-np.cos(t)*t + rng.randn(n)*.3,
                         np.sin(t)*t + rng.randn(n)*.3), 1) / 2
    x = torch.from_numpy(np.concatenate((arm(), -arm())).astype(np.float32)).double()
    y = torch.cat((torch.zeros(n, dtype=torch.float64),
                   torch.ones(n, dtype=torch.float64)))
    return x, y

def development(block):
    base = 202612020 + 10*block
    tr, va = raw_spiral(base+1, 3600), raw_spiral(base+2, 400)
    mean, std = tr[0].mean(0), tr[0].std(0, unbiased=False)
    norm = lambda xy: ((xy[0]-mean)/std, xy[1])
    tr, va = norm(tr), norm(va)
    return tr, va, mean, std, base+3

def write(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n")

def run_cell(block, method, steps, smoke, out):
    seed = SEEDS[block]
    tr, va, mean, std, test_seed = development(block)
    hashes = {"train_sha256": dataset_fingerprint(*tr),
              "validation_sha256": dataset_fingerprint(*va)}
    # No test tensor, labels or metrics are provided to either training runner.
    def train_data(task, ignored_seed):
        assert task == "SpiralHard" and ignored_seed == seed
        return tr, va, None, dict(hashes)
    cell = out / f"block_{block}_{method}"
    cell.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = None
    started = time.perf_counter()
    try:
        if method == "diva":
            g3 = stable.g.g3
            old_data, old_eval, old_root = g3.data, g3.evaluate, stable.ROOT
            def capture(m, *args, **kwargs):
                nonlocal model
                model = m
                return old_eval(m, *args, **kwargs)
            try:
                g3.data, g3.evaluate, stable.ROOT = train_data, capture, cell
                stable.run((seed, steps, True, .15))
            finally:
                g3.data, g3.evaluate, stable.ROOT = old_data, old_eval, old_root
            source = next(cell.rglob(f"SpiralHard_{seed}_no_rb_{steps}.json"))
            training = json.loads(source.read_text())
            scorer = lambda xy, s: evaluate(model, xy, s, "DIVA-current", 256)
        elif method.startswith("bayes"):
            width = int(method[5:])
            old_data, old_eval = fixed.data, fixed.evaluate
            def capture(m, *args, **kwargs):
                nonlocal model
                model = m
                return old_eval(m, *args, **kwargs)
            try:
                fixed.data, fixed.evaluate = train_data, capture
                fixed.run(("SpiralHard", seed, steps, str(cell), width))
            finally:
                fixed.data, fixed.evaluate = old_data, old_eval
            source = cell / f"SpiralHard_{seed}_w{width}.json"
            training = json.loads(source.read_text())
            scorer = lambda xy, s: old_eval(model, xy, s, 256)
        else:
            width = 24
            model = nn.Sequential(nn.Linear(2,width), nn.ReLU(),
                       nn.Linear(width,width), nn.ReLU(), nn.Linear(width,width),
                       nn.ReLU(), nn.Linear(width,1)).double()
            opt = torch.optim.Adam(model.parameters(), lr=.003)
            x,y = tr
            for t in range(1, steps+1):
                ids = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed+300000+t))[:32]
                opt.zero_grad(set_to_none=True)
                F.binary_cross_entropy_with_logits(model(x[ids]).squeeze(-1), y[ids]).backward()
                opt.step()
            scorer = lambda xy,s: evaluate(model, xy, s, "FixedMLP", 256)
            training = {"train": scorer(tr,555+seed), "trace":[{"validation":scorer(va,919191+seed)}],
                        "connections": 2*width*width+3*width, "work": steps*32*(2*width*width+3*width)}
            write(cell/"development.json", training)
        assert model is not None
        # Final model only; hash it before the test is generated/scored.
        def state_digest():
            h=hashlib.sha256()
            for p in model.parameters():
                h.update(str(tuple(p.shape)).encode())
                h.update(p.detach().contiguous().numpy().tobytes())
            return h.hexdigest()
        frozen = state_digest()
        training_seconds = time.perf_counter() - started
        with torch.no_grad():
            x,y = raw_spiral(test_seed,1000)
            te = ((x-mean)/std,y)
            hashes["test_sha256"] = dataset_fingerprint(*te)
            assert len(set(hashes.values())) == 3
            test = scorer(te, 7010000+block)
        assert frozen == state_digest()
        last = training["trace"][-1]
        connections = last.get("physical_connections", training.get("connections"))
        expected_connections = last.get("expected_connections", connections)
        kl = sum(last["kl"]) if last.get("kl") is not None else training.get("kl")
        result = dict(status="completed", smoke=smoke, stable_pin=PIN, block=block,
                      optimizer_seed=seed, method=method, steps=steps,
                      data_hashes=hashes, final_parameter_hash=frozen, test=test,
                      train=training["train"], final_validation=last["validation"],
                      physical_connections=connections, expected_connections=expected_connections,
                      joint_kl=kl, work_proxy=training.get("work"), proposal_work=training.get("proposal_work"),
                      max_risk=training.get("max_risk"), step_violations=training.get("step_violations"),
                      step_checks=training.get("step_checks"), training_seconds=training_seconds,
                      torch_version=str(torch.__version__), numpy_version=np.__version__,
                      training_record=str(source.relative_to(cell)) if method!="mlp24" else "development.json")
        write(cell/"heldout.json",result)
        return result
    except Exception as exc:
        result=dict(status="failed", smoke=smoke, block=block, method=method,
                    steps=steps, error=repr(exc), traceback=traceback.format_exc())
        write(cell/"failure.json",result)
        return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--block",type=int,choices=range(len(SEEDS)))
    p.add_argument("--method",choices=METHODS)
    a=p.parse_args()
    if a.smoke and a.block not in (None,0): p.error("smoke uses block 0")
    a.out.mkdir(parents=True,exist_ok=False)
    steps=20 if a.smoke else 8000
    blocks=range(1) if a.smoke else range(len(SEEDS))
    if a.block is not None: blocks=[a.block]
    methods=[a.method] if a.method else METHODS
    cells=[run_cell(b,m,steps,a.smoke,a.out) for b in blocks for m in methods]
    write(a.out/"summary.json",dict(protocol="E10-v1",smoke=a.smoke,
          planned=len(cells),completed=sum(c["status"]=="completed" for c in cells),cells=cells))
    if any(c["status"]!="completed" for c in cells):
        sys.exit(1)
if __name__=="__main__":
    main()

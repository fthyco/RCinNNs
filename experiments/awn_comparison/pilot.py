"""Paired capacity at matched predictive quality, one independent SpiralHard block."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from unittest.mock import patch

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "code/src")]
import certified_screening as stable
from diva.data import dataset_fingerprint
from diva.multilayer import generator

TARGETS = (.15, .30, .50)
TOLERANCE = .015
CADENCE = 400
STABLE_PIN = "c42ca65d3586e04faf03a45e808c56c40e09fa56"
AWN_PIN = "8f9b23648678990dda9c46d2845d06d14c8431e1"
SOURCES = {
    "source/upstream_awn.py": "43b69b4ac1da890894165daac4b613f38d13a79df8de5652ba5949aa8280ef17",
    "source/layout.py": "a9d3f8dffcbf27220743f29dd259cc086210689e997dae0e6d7ac036e78b78d7",
    "reference/awn/model.py": "88b79b2500def81b876182f9dad212c0eefc0be9a93905489ad067157be5a21d",
    "reference/awn/distribution.py": "a4b9dbf5c9f34fc4ba358b0330f42b1f2c2c78efb247c227128b02c6b58a708b",
    "reference/awn/dynamic_architecture.py": "c02587d64e87efb7e3de626543d0f2d98e94af055e135cd71bd2a3fac4e1bfa4",
    "reference/awn/dynamic_optimizers.py": "caa2c07e8fcf459d1a7ae576082844f04bf53259bbb61ca26be746bc2c8b37e1",
    "reference/awn/metric.py": "74b1e4919f837778c1a9b8f953963030b3a099786d109498edc0c8038a8f7bea",
}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def spiral_block(seed):
    """Stable SpiralHard geometry. Fresh balanced samples for each split."""
    splits = []
    for size, child in zip((2048, 1024, 4096), np.random.SeedSequence(seed).spawn(3)):
        rng = np.random.default_rng(child)
        half = size // 2
        arms = []
        for sign in (1, -1):
            angle = np.sqrt(rng.random(half)) * 8 * np.pi
            xy = np.column_stack((-np.cos(angle) * angle, np.sin(angle) * angle))
            arms.append(sign * (xy + rng.normal(0, .3, size=(half, 2))) / 2)
        x = torch.from_numpy(np.concatenate(arms).astype(np.float32)).double()
        y = torch.arange(2, dtype=torch.float64).repeat_interleave(half)
        splits.append((x, y))
    x, _ = splits[0]
    mean, sd = x.mean(0), x.std(0, unbiased=False)
    return [((x - mean) / sd, y) for x, y in splits]


def train_diva(splits, hashes, args, out):
    train, val, test = splits
    engine = stable.g.g3
    original_snap = engine.snap
    checkpoints = []

    def snapshot(model, opt, method):
        state = original_snap(model, opt, method)
        checkpoints.append(copy.deepcopy(model))
        return state

    with patch.object(stable, "ROOT", out), patch.object(engine, "snap", snapshot), patch.object(
        engine, "data", return_value=(train, val, test, hashes)
    ):
        stable.run((args.model_seed, args.steps, True, .15))
    trace_path, = out.rglob(f"SpiralHard_{args.model_seed}_no_rb_{args.steps}.json")
    run = json.loads(trace_path.read_text())
    assert run["hashes"] == hashes
    rows = [{"step": v["step"], "nll": v["validation"]["nll"],
             "widths": v["widths"], "connections": v["physical_connections"]} for v in run["trace"]]
    assert len(rows) == len(checkpoints)
    return rows, checkpoints


@torch.no_grad()
def score_awn(model, xy):
    x, y = xy
    logits = torch.cat([model(batch.float())[0].double() for batch in x.split(128)])
    return {"nll": F.cross_entropy(logits, y.long()).item(),
            "accuracy": (logits.argmax(1) == y).double().mean().item()}


def train_awn(splits, args, initialize):
    (x, y), val, _ = splits
    model, optimizer, loss_fn, cfg = initialize(args.model_seed)
    assert cfg["n_observations"] == len(y)
    # This fixed parameter enters the native ELBO at each forward pass.
    # The upstream SpiralHard grid includes both 1.0 and 100.0.
    with torch.no_grad():
        model.theta_prior_scale.fill_(args.awn_prior_scale)
    rows, checkpoints = [], []
    for step in range(1, args.steps + 1):
        idx = torch.randperm(len(y), generator=generator(args.model_seed + 300000 + step))[:32]
        optimizer.zero_grad(set_to_none=True)
        pred, target = loss_fn.get_predictions_and_targets(y[idx, None].long(), *model(x[idx].float()))
        loss = loss_fn.compute_metric(target, pred)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite AWN objective at {step}")
        loss.backward()
        optimizer.step()
        if step % CADENCE == 0:
            with torch.random.fork_rng(devices=[]):
                model.qW_probs = [q.detach() for q in model.qW_probs]
                frozen = copy.deepcopy(model)
                metrics = score_awn(frozen, val)
            widths = [len(q) for q in frozen.qW_probs]
            dims = [2, *widths, 2]
            connections = sum(a * b for a, b in zip(dims, dims[1:]))
            rows.append(dict(step=step, nll=metrics["nll"], widths=widths, connections=connections))
            checkpoints.append(frozen)
    return rows, checkpoints


def select_pairs(diva, awn):
    selections = []
    for target in TARGETS:
        pairs = []
        for d in diva:
            for a in awn:
                deviation = max(abs(d["nll"] - target), abs(a["nll"] - target))
                gap = abs(d["nll"] - a["nll"])
                if deviation <= TOLERANCE and gap <= TOLERANCE:
                    pairs.append((deviation, gap, d["step"], a["step"]))
        result = {"target": target, "validation_matched": bool(pairs)}
        if pairs:
            _, _, ds, aws = min(pairs)
            result.update(diva_step=ds, awn_step=aws)
        selections.append(result)
    return selections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path, help="Extracted targeted campaign with AWN sources")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data-seed", type=int, default=14001001)
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--awn-prior-scale", type=float, choices=(1., 100.), default=1.)
    parser.add_argument("--steps", type=int, default=8000)
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % CADENCE or not 0 <= args.data_seed < 2**32 or not 0 <= args.model_seed < 2**32:
        parser.error("steps must be a positive multiple of 400 and seeds unsigned 32-bit integers")
    campaign = args.campaign.resolve()
    for name, digest in SOURCES.items():
        if hashlib.sha256((campaign / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Reference source differs: {name}")
    sys.path.insert(0, str(campaign / "source"))
    from upstream_awn import initialize
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    splits = spiral_block(args.data_seed)
    hashes = {key: dataset_fingerprint(*xy) for key, xy in zip(
        ("train_sha256", "validation_sha256", "evaluation_sha256"), splits)}
    protocol = dict(stable_pin=STABLE_PIN, awn_pin=AWN_PIN, awn_prior_scale=args.awn_prior_scale, steps=args.steps, cadence=CADENCE,
                    seed=args.model_seed, data_seed=args.data_seed, targets=TARGETS, tolerance=TOLERANCE,
                    split_sizes=[len(y) for _, y in splits], hashes=hashes, torch=str(torch.__version__),
                    numpy=np.__version__, python=platform.python_version(), stable_training_target=.15,
                    runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    checkout=subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip())
    write_json(args.out / "protocol.json", protocol)
    start = time.monotonic()
    diva, diva_models = train_diva(splits, hashes, args, args.out / "native")
    diva_seconds = time.monotonic() - start
    start = time.monotonic()
    awn, awn_models = train_awn(splits, args, initialize)
    awn_seconds = time.monotonic() - start
    if [r["step"] for r in diva] != [r["step"] for r in awn]:
        raise RuntimeError("Unequal checkpoint budgets")
    if any(not math.isfinite(r["nll"]) for r in diva + awn):
        raise FloatingPointError("Nonfinite validation NLL")
    selected = select_pairs(diva, awn)
    write_json(args.out / "selection.json", dict(diva=diva, awn=awn, decisions=selected))
    # The terminal checkpoint is always reported, including when matching fails.
    # A checkpoint reused by several comparisons is evaluated just once per arm.
    test = splits[2]
    diva_scores, awn_scores = {}, {}

    def test_scores(i, j):
        if i not in diva_scores:
            diva_scores[i] = stable.g.g3.evaluate(
                diva_models[i], test, 970000 + args.model_seed, "DIVA-current", 256)
        if j not in awn_scores:
            awn_scores[j] = score_awn(awn_models[j], test)
        return diva_scores[i], awn_scores[j]

    results = []
    for decision in selected:
        entry = decision.copy()
        if entry["validation_matched"]:
            i, j = (entry[k] // CADENCE - 1 for k in ("diva_step", "awn_step"))
            d, a = test_scores(i, j)
            gap = d["nll"] - a["nll"]
            target = entry["target"]
            entry.update(diva_test=d, awn_test=a, test_nll_difference=gap,
                         test_matched=max(abs(gap), abs(d["nll"]-target), abs(a["nll"]-target)) <= TOLERANCE,
                         diva_connections=diva[i]["connections"], awn_connections=awn[j]["connections"])
        results.append(entry)
    d, a = test_scores(len(diva) - 1, len(awn) - 1)
    endpoint = dict(diva_test=d, awn_test=a, diva_connections=diva[-1]["connections"],
                    awn_connections=awn[-1]["connections"])
    write_json(args.out / "results.json", dict(pairs=results, endpoint=endpoint,
                                               diva_run_seconds=diva_seconds, awn_run_seconds=awn_seconds))
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()

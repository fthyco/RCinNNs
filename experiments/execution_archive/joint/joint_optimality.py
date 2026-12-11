"""V1: target-free joint variational learning on the stable RCL realization."""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "code" / "src")]

import torch
from torch.nn import functional as F
import certified_screening as screening
import fused_cpu
from structural_reference import RefModel
from adaptive_capacity import initialize
from diva.multilayer import generator
from diva.optimization import DualConstraint
from monte_carlo_gradients import components
from predictive_evaluation import evaluate, snap
from synthetic_data import data, TASKS

BASE = "7b5e935293344544c45cb7da4ff1fb8499fbdab7"
DELTA = .01


class UnitScale:
    """Scale adapter for the existing common-support proposal scorer only."""
    multiplier = 1.0


def connections(m):
    w = m.widths
    return m.input_dim * w[0] + sum(a*b for a,b in zip(w,w[1:])) + w[-1]


def loss_fn(z, y):
    return F.binary_cross_entropy_with_logits(z, y.expand_as(z), reduction="none")


def objective(m, x, y, n, seed, scale=1.0):
    # Same stable 8/8 estimator; score correction has zero forward value.
    fit, score = components(m, x, y, seed, 8, 8, loss_fn)
    kl = sum(m.costs())
    return scale*n*(fit + score - score.detach()) + kl, fit, kl


def step(m, opt, x, y, n, seed, controller=None):
    scale = 1.0 if controller is None else controller.multiplier
    opt.zero_grad(set_to_none=True)
    obj, fit, kl = objective(m, x, y, n, seed, scale)
    obj.backward()
    if not torch.isfinite(obj) or any(
        p.grad is None or not torch.isfinite(p.grad).all() for p in m.parameters()
    ):
        raise FloatingPointError("nonfinite objective or gradient")
    opt.step()
    if controller is not None:
        controller.observe_train_nll(float(fit.detach()))
    return float(fit.detach()), float(kl.detach())


def reserve_target(m, t):
    # Identical, target-independent exploration for V1 and matched control.
    # Reserve two coordinates; every 400 steps open a 100-step pulse.
    # This is an explicit exploration heuristic, not an optimal allocator.
    required = m.required_all()
    pulse = t >= 400 and t % 400 < 100
    widths = []
    for w, r in zip(m.widths, required):
        need = min(m.budget, r + 2 + (4 if pulse else 0))
        if need > w:
            need = min(need, w + max(2, math.ceil(.25*w)))
        else:
            need = max(need, w-2)
        widths.append(max(r, need))
    return m.safe_target(tuple(widths))


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def run(a):
    torch.set_num_threads(1)
    fused_cpu.install("fused")
    RefModel.formulation = "latent"
    screening.AUDIT = a.audit_screening
    tr, va, te, hashes = data(a.task, a.seed)
    x, y = tr
    n = len(y)
    m = RefModel(a.seed, 2, 96)
    m.mode = "scheduled"
    m.allocation_cap = 96
    m.risk_seed = a.seed
    m.ablation = "no_rb"
    initialize(m, "scheduled")
    opt = m.enforce(m.optimizer())
    controller = DualConstraint(target=.15) if a.mode == "matched-constrained" else None
    proposal_scale = UnitScale() if controller is None else controller
    trace, proposals, events = [], [], []
    work = backward = proposal_work = checks = 0
    max_risk = 0.0
    peak_connections = connections(m)
    connection_steps = 0
    batch_hash = hashlib.sha256()
    t0 = time.perf_counter()

    def check_risk():
        nonlocal checks, max_risk, peak_connections
        r = m.risk()
        checks += 1
        max_risk = max(max_risk, r)
        peak_connections = max(peak_connections, connections(m))
        if r > DELTA + 1e-12:
            raise AssertionError(f"allocation risk violation: {r}")
        return r

    check_risk()
    for t in range(1, a.steps+1):
        m.risk_step = t
        old = m.widths
        if t % 20 == 0:
            opt = m.resize(opt, reserve_target(m, t))
            check_risk()
        if old != m.widths:
            events.append(dict(step=t, cause="reserve", old=old, new=m.widths))
        ids = torch.randperm(n, generator=generator(a.seed+300000+t))[:32]
        batch_hash.update(ids.numpy().tobytes())
        unit = len(ids)*connections(m)
        connection_steps += connections(m)
        work += 8*unit
        backward += 8*unit
        fit, kl = step(m,opt,x[ids],y[ids],n,8000000+a.seed+t,controller)
        old = m.widths
        opt = m.enforce(opt)
        check_risk()
        if old != m.widths:
            events.append(dict(step=t,cause="risk_repair",old=old,new=m.widths))
        if not a.no_proposals and t >= 800 and t % 400 == 0:
            # Existing finite-pool ranker, with lambda=1 in V1.
            # The proposal still uses frozen weights; V2 will change this.
            p = screening.pairwise(m,opt,proposal_scale,x,y,a.seed,t,t<a.steps,"400")
            proposals.append(p)
            proposal_work += p["proposal_work"]
            old = m.widths
            if p["accepted"]:
                opt = m.resize(opt,tuple(p["evaluated_widths"]))
            opt = m.enforce(opt)
            check_risk()
            if old != m.widths:
                events.append(dict(step=t,cause="proposal",old=old,new=m.widths))
        if t % 400 == 0 or t == a.steps:
            ss = snap(m,opt,"DIVA-current")
            v = evaluate(m,va,919191+a.seed,"DIVA-current",128)
            trace.append(dict(step=t,validation=v,train_batch_nll=fit,
                train_batch_kl=kl,likelihood_multiplier=proposal_scale.multiplier,
                risk=m.risk(),forward_proxy=work,backward_proxy=backward,
                proposal_proxy=proposal_work,**ss))
            atomic_json(a.out/"partial.json",dict(trace=trace,proposals=proposals,events=events))
            print(a.mode,a.task,a.seed,t,v["nll"],m.widths,flush=True)
    train = evaluate(m,tr,555+a.seed,"DIVA-current",256)
    validation = evaluate(m,va,919191+a.seed,"DIVA-current",256)
    final = snap(m,opt,"DIVA-current")
    final_kl = sum(final["kl"])
    result = dict(mode=a.mode,task=a.task,seed=a.seed,steps=a.steps,base=BASE,
        predictive_target=None if controller is None else .15,
        allocation_risk_budget=DELTA,cap=96,train=train,validation=validation,
        train_joint_objective=n*train["conditional_nll"]+final_kl,
        final=final,hashes=hashes,batch_hash=batch_hash.hexdigest(),
        trace=trace,proposals=proposals,events=events,risk_checks=checks,
        max_risk=max_risk,risk_violations=0,forward_proxy=work,
        backward_proxy=backward,proposal_proxy=proposal_work,
        peak_connections=peak_connections,mean_training_connections=connection_steps/a.steps,
        proposals_enabled=not a.no_proposals,screening_audit=a.audit_screening,
        wall_seconds=time.perf_counter()-t0,torch_version=str(torch.__version__),
        test_scored=a.test)
    # Explicit opt-in, terminal-only; development defaults to no test scoring.
    if a.test:
        result["test"]=evaluate(m,te,901001+a.seed,"DIVA-current",256)
    atomic_json(a.out/"result.json",result)
    (a.out/"partial.json").unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["v1","matched-constrained"], default="v1")
    p.add_argument("--task", choices=TASKS, default="SpiralHard")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-proposals", action="store_true")
    p.add_argument("--audit-screening", action="store_true")
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    if a.steps <= 0:
        p.error("steps must be positive")
    a.out.mkdir(parents=True, exist_ok=False)
    try:
        run(a)
    except Exception as exc:
        atomic_json(a.out/"failure.json",dict(mode=a.mode,task=a.task,seed=a.seed,
            steps=a.steps,error=repr(exc)))
        raise

if __name__ == "__main__":
    main()

"""Prospective P1: native AWN objective vs feedback-weighted AWN, full vs no-search RCinNNs."""
import argparse, copy, hashlib, json, math, sys, time, traceback
from pathlib import Path
from statistics import median, mean
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "awn_comparison" / "extension"))
import run as tss
import torch
import torch.nn.functional as F
import numpy as np

p = tss.p
TARGET = .15
TOL = .015
AWN_CONFIGS = {k: v for k,v in tss.CONFIGS.items() if v[0] == "awn"}
ARMS = ("awn", "awn_c", "full", "no_search", "awn_best")

def write(path, obj):
    p.write_json(path, obj)

def settings(phase, block):
    if phase == "smoke":
        assert block == 1
        return 14003999, 9099, 800
    if phase == "development":
        assert 1 <= block <= 2
        return 14004000+block, 9100+block, 32000
    assert 1 <= block <= 10
    return 14005000+block, 9200+block, 32000

def objective(outputs, labels, multiplier):
    logits, _, log_p_theta, kld_alpha, _, n, _, _ = outputs
    ce = F.cross_entropy(logits, labels.reshape(-1).long())
    penalty = -(log_p_theta + kld_alpha).mean() / n
    return multiplier * ce + penalty, ce, penalty

def check_parity(model, loss_fn, outputs, labels):
    pred, target = loss_fn.get_predictions_and_targets(labels[:,None].long(), *outputs)
    native = loss_fn.compute_metric(target, pred)
    alternative, _, _ = objective(outputs, labels, 1.)
    torch.testing.assert_close(native, alternative, atol=1e-6, rtol=1e-5)
    params = [x for x in model.parameters() if x.requires_grad]
    g1 = torch.autograd.grad(native, params, retain_graph=True, allow_unused=True)
    g2 = torch.autograd.grad(alternative, params, retain_graph=True, allow_unused=True)
    for a,b in zip(g1,g2):
        assert (a is None) == (b is None)
        if a is not None:
            torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)

def counts(w, method):
    hidden = 2*w[0] + w[0]*w[1] + w[1]*w[2]
    return hidden + (2 if method == "awn" else 1)*w[2], hidden

def train_awn(splits, seed, steps, config, campaign, constrained, keep):
    _, scale, activation = AWN_CONFIGS[config]
    init = tss.initialize_from(campaign, activation)
    (x,y), val, _ = splits
    model,opt,loss_fn,cfg = init(seed)
    assert cfg["n_observations"] == len(y)
    with torch.no_grad():
        model.theta_prior_scale.fill_(scale)
    rows, models = [], []
    ema, u = None, 0.
    for step in range(1,steps+1):
        idx = torch.randperm(len(y),generator=p.generator(seed+300000+step))[:32]
        opt.zero_grad(set_to_none=True)
        outputs = model(x[idx].float())
        labels = y[idx]
        if step == 1:
            check_parity(model,loss_fn,outputs,labels)
        multiplier = math.exp(u) if constrained else 1.
        proposed, ce, penalty = objective(outputs, labels, multiplier)
        if constrained:
            loss = proposed
        else:
            pred,target = loss_fn.get_predictions_and_targets(labels[:,None].long(),*outputs)
            loss = loss_fn.compute_metric(target,pred)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite AWN loss at {step}")
        loss.backward()
        opt.step()
        observed = float(ce.detach())
        ema = observed if ema is None else .9*ema+.1*observed
        if constrained:
            u = min(math.log(100.),max(0.,u+.07*(ema-TARGET)))
        if step % 400 == 0:
            with torch.random.fork_rng(devices=[]):
                model.qW_probs = [q.detach() for q in model.qW_probs]
                frozen = copy.deepcopy(model)
                metrics = p.score_awn(frozen,val)
            w = [len(q) for q in frozen.qW_probs]
            c,h = counts(w,"awn")
            rows.append(dict(step=step,nll=metrics["nll"],accuracy=metrics["accuracy"],
                widths=w,connections=c,hidden_connections=h,train_batch_ce=observed,
                train_ce_ema=ema,lambda_used=multiplier,lambda_next=math.exp(u),
                native_penalty=float(penalty.detach())))
            if keep:
                models.append(frozen)
    return rows,models,dict(lambda_one_loss_gradient_parity=True)

def train_rcl(splits,hashes,seed,steps,out,no_search,keep):
    c=p.stable
    g=c.g
    c.AUDIT=True
    c.o.install("fused")
    g.AblationModel=c.RefModel
    c.RefModel.formulation="latent"
    g.proposal=c.pairwise
    counters=c.monte_carlo_gradients.install(g,8,8,True)
    c.monte_carlo_gradients.AUX_ENABLED=True
    g.ROOT=out
    out.mkdir(parents=True,exist_ok=False)
    variant="no_search" if no_search else "no_rb"
    engine=g.g3
    original=engine.snap
    models=[]
    def snapshot(model,opt,method):
        state=original(model,opt,method)
        if keep: models.append(copy.deepcopy(model))
        return state
    train,val,_=splits
    with patch.object(engine,"snap",snapshot),patch.object(engine,"data",return_value=(train,val,None,hashes)):
        g.run(("SpiralHard",seed,"400",steps,"after",variant,TARGET))
    path=out/f"SpiralHard_{seed}_{variant}_{steps}.json"
    d=json.loads(path.read_text())
    assert d["hashes"]==hashes and d["predictive_constraint"]==TARGET
    assert d["step_violations"]==0
    if no_search: assert not d["proposals"]
    rows=[]
    for r in d["trace"]:
        w=r["widths"]
        actual,hidden=counts(w,"rcl")
        assert actual==r["physical_connections"]
        rows.append(dict(step=r["step"],nll=r["validation"]["nll"],
            accuracy=r["validation"]["accuracy"],widths=w,connections=actual,
            hidden_connections=hidden))
    return rows,models,dict(train=d["train"],step_checks=d["step_checks"],
        step_violations=d["step_violations"],max_risk=d["max_risk"],
        proposals=len(d["proposals"]),accepted=sum(bool(v["accepted"]) for v in d["proposals"]),
        mc_counters=counters)

def selected(rows):
    eligible=[r for r in rows if r["nll"] <= TARGET]
    return min(eligible,key=lambda r:(r["connections"],r["nll"],r["step"])) if eligible else None

def experiment(args):
    data_seed,seed,steps=settings(args.phase,args.block)
    arm=args.arm
    config=args.config
    lock_hash=None
    if args.phase=="confirmation":
        assert args.lock is not None and config is None
        lock=json.loads(args.lock.read_text())
        assert lock["protocol"]=="P1-v1" and lock["ready"] and lock["test_scored"] is False
        assert arm in lock["arms"]
        config=lock["arms"][arm]
        lock_hash=hashlib.sha256(args.lock.read_bytes()).hexdigest()
    else:
        assert args.lock is None and arm!="awn_best"
    if arm.startswith("awn"):
        assert config in AWN_CONFIGS
    else:
        assert config is None
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    splits=p.spiral_block(data_seed)
    hashes={k:p.dataset_fingerprint(*v) for k,v in zip(
        ("train_sha256","validation_sha256","evaluation_sha256"),splits)}
    keep=args.phase=="confirmation"
    meta=dict(protocol="P1-v1",phase=args.phase,block=args.block,arm=arm,config=config,
              data_seed=data_seed,model_seed=seed,steps=steps,target=TARGET,hashes=hashes,
              lock_sha256=lock_hash,stable_pin=p.STABLE_PIN,awn_pin=p.AWN_PIN,
              torch=str(torch.__version__),numpy=np.__version__)
    write(out/"protocol.json",meta)
    start=time.perf_counter()
    try:
        if arm.startswith("awn"):
            rows,models,details=train_awn(splits,seed,steps,config,args.campaign.resolve(),arm=="awn_c",keep)
        else:
            rows,models,details=train_rcl(splits,hashes,seed,steps,out/"native",arm=="no_search",keep)
        assert [r["step"] for r in rows]==list(range(400,steps+1,400))
        assert all(math.isfinite(r["nll"]) for r in rows)
        choice=selected(rows)
        near=min(rows,key=lambda r:(abs(r["nll"]-TARGET),r["step"]))
        strict_choice=near if abs(near["nll"]-TARGET)<=TOL else None
        record=dict(meta,rows=rows,selected=choice,strict_selected=strict_choice,details=details,
            wall_seconds=time.perf_counter()-start,test_scored=False,status="completed")
        write(out/"selection.json",record)
        if keep:
            assert len(models)==len(rows)
            def test(row):
                if row is None: return None
                return tss.score("awn" if arm.startswith("awn") else "rcl",
                    models[row["step"]//400-1],splits[2],seed)
            record.update(test_scored=True,selected_test=test(choice),strict_test=test(strict_choice),terminal_test=test(rows[-1]))
        write(out/"record.json",record)
        print("P1 completed",arm,args.phase,args.block,flush=True)
    except Exception as e:
        write(out/"failure.json",dict(meta,status="failed",error=repr(e),traceback=traceback.format_exc()))
        raise

def make_lock(args):
    records={}
    for path in sorted(args.records.rglob("record.json")):
        r=json.loads(path.read_text())
        if r.get("phase")!="development": continue
        assert r["protocol"]=="P1-v1" and r["test_scored"] is False and r["status"]=="completed"
        k=(r["arm"],r["config"],r["block"])
        assert k not in records
        records[k]=r
    expected={(a,c,b) for a in ("awn","awn_c") for c in AWN_CONFIGS for b in (1,2)}
    expected|={(a,None,b) for a in ("full","no_search") for b in (1,2)}
    assert set(records)==expected, "incomplete or duplicate development matrix"
    for block in (1,2):
        subset=[r for k,r in records.items() if k[2]==block]
        assert all(r["hashes"]==subset[0]["hashes"] for r in subset)
    def rank(arm,cfg):
        good=[records[arm,cfg,b]["selected"] for b in (1,2)]
        good=[g for g in good if g is not None]
        return (-len(good),median([g["connections"] for g in good]) if good else float("inf"),
                mean([g["nll"] for g in good]) if good else float("inf"),cfg)
    ac=min(AWN_CONFIGS,key=lambda cfg:rank("awn_c",cfg))
    an=min(AWN_CONFIGS,key=lambda cfg:rank("awn",cfg))
    ready=all(records["full",None,b]["selected"] is not None and
        records["awn_c",ac,b]["selected"] is not None for b in (1,2))
    arms={"full":None,"no_search":None,"awn":ac,"awn_c":ac}
    if an!=ac: arms["awn_best"]=an
    args.out.parent.mkdir(parents=True,exist_ok=True)
    assert not args.out.exists()
    write(args.out,dict(protocol="P1-v1",ready=ready,test_scored=False,arms=arms,
        native_best=an,development_records=len(records)))
    print("LOCK",ready,arms,flush=True)

def summarize(args):
    lock=json.loads(args.lock.read_text())
    assert lock["ready"]
    lock_hash=hashlib.sha256(args.lock.read_bytes()).hexdigest()
    arms=lock["arms"]
    records={}
    for path in sorted(args.records.rglob("record.json")):
        r=json.loads(path.read_text())
        if r.get("phase")!="confirmation":continue
        assert r["lock_sha256"]==lock_hash and r["test_scored"] is True
        k=(r["block"],r["arm"]);assert k not in records;records[k]=r
    result=[]
    for b in range(1,11):
        pair=[records.get((b,a)) for a in ("full","awn_c")]
        x,y=pair
        success=False
        row=dict(block=b,arms={a:None for a in arms})
        for a in arms:
            r=records.get((b,a))
            if r is not None:
                row["arms"][a]={k:r[k] for k in ("selected","selected_test","strict_selected","strict_test","terminal_test","details","wall_seconds")}
                row["arms"][a]["terminal_checkpoint"]=r["rows"][-1]
        if x and y:
            assert x["hashes"]==y["hashes"]
            sx,sy=x["selected"],y["selected"]
            tx,ty=x["selected_test"],y["selected_test"]
            if sx and sy and tx and ty:
                success=max(tx["nll"],ty["nll"])<=TARGET+TOL and tx["nll"]-ty["nll"]<=TOL and sx["connections"]<sy["connections"]
                row.update(nll_difference=tx["nll"]-ty["nll"],capacity_ratio=sx["connections"]/sy["connections"])
        # Independent nearest-target selections; no capacity or test-driven choice.
        row["strict_match"]=False
        if x and y:
            vx,vy=x["strict_selected"],y["strict_selected"]
            tx,ty=x["strict_test"],y["strict_test"]
            if vx and vy and tx and ty:
                row["strict_match"]=all(max(abs(a-TARGET),abs(b-TARGET),abs(a-b))<=TOL
                    for a,b in ((vx["nll"],vy["nll"]),(tx["nll"],ty["nll"])))
                if row["strict_match"]:
                    row["strict_capacity_ratio"]=vx["connections"]/vy["connections"]
        row["contrasts"]={}
        for left,right in (("awn_c","awn"),("full","no_search"),("full","awn_c")):
            l,r=records.get((b,left)),records.get((b,right))
            if l and r:
                assert l["hashes"]==r["hashes"]
                row["contrasts"][left+"_vs_"+right]=dict(
                    terminal_nll_difference=l["terminal_test"]["nll"]-r["terminal_test"]["nll"],
                    terminal_accuracy_difference=l["terminal_test"]["accuracy"]-r["terminal_test"]["accuracy"],
                    terminal_capacity_ratio=l["rows"][-1]["connections"]/r["rows"][-1]["connections"])
        row["primary_success"]=success
        result.append(row)
    n=sum(r["primary_success"] for r in result)
    assert not args.out.exists()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    write(args.out,dict(protocol="P1-v1",completed_records=len(records),
        strict_matches=sum(r["strict_match"] for r in result),
        expected_records=10*len(arms),primary_successes=n,denominator=10,
        primary_threshold_met=n>=9 and len(records)==10*len(arms),
        exact_one_sided_binomial_p=sum(math.comb(10,k) for k in range(n,11))/2**10,
        blocks=result))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    a=sub.add_parser("run")
    a.add_argument("--phase",choices=("smoke","development","confirmation"),required=True)
    a.add_argument("--arm",choices=ARMS,required=True)
    a.add_argument("--config",choices=AWN_CONFIGS)
    a.add_argument("--block",type=int,default=1)
    a.add_argument("--campaign",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--lock",type=Path)
    a.set_defaults(fn=experiment)
    a=sub.add_parser("lock")
    a.add_argument("--records",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True)
    a.set_defaults(fn=make_lock)
    a=sub.add_parser("summarize")
    a.add_argument("--records",type=Path,required=True)
    a.add_argument("--lock",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True)
    a.set_defaults(fn=summarize)
    args=parser.parse_args()
    args.fn(args)

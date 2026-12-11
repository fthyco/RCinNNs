"""D1: controlled structural-information interventions on the stable implementation."""
import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "code" / "src")]
import torch
from torch.nn import functional as F
from diva.model import normal_kl, log_width_mass
from diva.multilayer import FLOOR, inclusion
import certified_screening as c
from structural_reference import RefModel, g, o, monte_carlo_gradients
from risk_repair import RepresentationInfeasible

ARMS = ("full", "decoupled", "uniform", "shuffled", "size")
SEEDS = tuple(range(12001,12011))
TASKS = ("Linear","Parity4","Teacher","Sparse2","Sparse8","Redundant",
         "NoiseHomogeneous","NoiseHeterogeneous","DoubleMoon","SpiralHard")
DIM = {t: (2 if t in ("Linear","DoubleMoon","SpiralHard") else 4 if t=="Parity4" else 16) for t in TASKS}
def data_seed(task,seed):
    return 15000000+1000*TASKS.index(task)+seed-12000


def coefficients(m):
    return [normal_kl(a, F.softplus(b) + FLOOR).detach()
            for a, b in zip(m.mu, m.rho)][:-1]

def transform(ks, arm, seed):
    if arm == "full":
        return ks
    if arm == "decoupled":
        return [torch.zeros_like(k) for k in ks]
    if arm == "uniform":
        return [torch.full_like(k, float(k.mean())) for k in ks]
    if arm == "size":
        mean = sum(float(k.sum()) for k in ks) / sum(k.numel() for k in ks)
        return [torch.full_like(k, mean) for k in ks]
    if arm == "shuffled":
        return [k.flatten()[torch.randperm(k.numel(), generator=torch.Generator()
                .manual_seed(seed + 1009 * (j + 1) + 7919 * k.numel()))].reshape_as(k)
                for j, k in enumerate(ks)]
    raise ValueError(arm)

def structural_weight_cost(m, ks):
    p = [inclusion(q) for q in m.laws()]
    return sum((ks[2*i]*p[i]*(p[i-1][:,None] if i else 1)).sum()
               + (ks[2*i+1]*p[i]).sum() for i in range(m.depth)) + (ks[-1]*p[-1]).sum()

class InterventionModel(RefModel):
    formulation = "latent"
    arm = "full"
    seed = 42
    proposal_context = False
    instance = None
    input_features = 2

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("input_dim", self.input_features)
        super().__init__(*args, **kwargs)
        type(self).instance = self

    def costs(self, weighting="inclusion"):
        real = super().costs(weighting)
        if self.arm == "full":
            return real
        if weighting != "inclusion":
            raise ValueError("D1 requires inclusion weighting")
        if not torch.is_grad_enabled() and not self.proposal_context:
            return real
        ks = coefficients(self)
        alt = structural_weight_cost(self, transform(ks, self.arm, self.seed))
        if self.proposal_context:
            return real[0], real[1], alt
        native = structural_weight_cost(self, ks)
        correction = alt - native
        return real[0], real[1], real[2] + (correction - correction.detach())

def law(m):
    return torch.stack([log_width_mass(m.cuts(m.budget), a, b).exp()
                        for a,b in zip(m.rate_mu,F.softplus(m.rate_rho)+FLOOR)])

def grad_pair(value, params):
    return torch.cat([x.reshape(-1) for x in torch.autograd.grad(value, params,
                     retain_graph=True)])

def check():
    torch.set_num_threads(1)
    o.install("fused")
    m = InterventionModel(42, 2, 96)
    m.mode = "scheduled"
    g.initialize(m, "scheduled")
    opt = m.enforce(m.optimizer())
    opt = m.resize(opt, (4,5,6))
    with torch.no_grad():
        for j, a in enumerate(m.mu):
            a.copy_(torch.arange(a.numel(), dtype=a.dtype).reshape_as(a)*.17)
    params = [m.rate_mu,m.rate_rho]
    wp = list(m.mu)+list(m.rho)
    m.arm = "full"
    true = sum(m.costs())
    wref = grad_pair(true, wp)
    ks = coefficients(m)
    s = m.costs()[0]
    ref = grad_pair(s+structural_weight_cost(m,ks),params)
    torch.testing.assert_close(ref,grad_pair(true,params))
    for arm in ARMS:
        m.arm = arm
        v = sum(m.costs())
        torch.testing.assert_close(v,true)
        torch.testing.assert_close(grad_pair(v,wp),wref)
        alt = transform(ks,arm,42)
        torch.testing.assert_close(grad_pair(v,params),
            grad_pair(s+structural_weight_cost(m,alt),params))
        if arm in ("uniform","shuffled"):
            for a,b in zip(ks,alt):
                torch.testing.assert_close(a.sum(),b.sum())
        if arm == "size":
            torch.testing.assert_close(sum(k.sum() for k in ks),sum(k.sum() for k in alt))
        with torch.no_grad():
            torch.testing.assert_close(sum(m.costs()),true)
            InterventionModel.proposal_context = True
            try:
                torch.testing.assert_close(m.costs()[2],structural_weight_cost(m,alt))
            finally:
                InterventionModel.proposal_context = False
    print("D1 gradient, forward-value, coefficient and proposal-cost checks PASS",flush=True)


def independent_data(task, seed):
    """Ten prospectively specified task distributions, independently sampled blocks."""
    import numpy as np
    from scipy.optimize import brentq
    from diva.data import dataset_fingerprint
    rng=np.random.default_rng(data_seed(task,seed))
    N=5000
    if task in ("DoubleMoon","SpiralHard"):
        n=N//2
        if task=="DoubleMoon":
            t=rng.uniform(0,np.pi,n)
            a=np.stack((10*np.cos(t)-5,10*np.sin(t)),1)+rng.normal(0,.3,(n,2))
            t=rng.uniform(0,np.pi,n)
            b=np.stack((-10*np.cos(t)+5,-10*np.sin(t)),1)+rng.normal(0,.3,(n,2))
        else:
            def arm():
                t=np.sqrt(rng.random(n))*8*np.pi
                return np.stack((-np.cos(t)*t,np.sin(t)*t),1)/2+rng.normal(0,.15,(n,2))
            a,b=arm(),-arm()
        xx=np.concatenate((a,b)); yy=np.repeat([0.,1.],n)
    else:
        xx=rng.normal(size=(N,DIM[task]))
        if task=="Linear":
            score=(xx[:,0]+xx[:,1])/np.sqrt(2)
        elif task=="Parity4":
            score=np.prod(np.where(xx>0,1.,-1.),axis=1)
        elif task=="Teacher":
            # Balanced sign compositions; four nonlinear groups, then a second level.
            h=np.tanh(2*(xx[:,::4]+xx[:,1::4]))*np.tanh(2*(xx[:,2::4]-xx[:,3::4]))
            score=h[:,0]*h[:,1]+h[:,2]*h[:,3]
        elif task in ("Sparse2","Sparse8","Redundant"):
            k=8 if task=="Sparse8" else 2
            score=xx[:,:k].sum(1)/np.sqrt(k)
            if task=="Redundant":
                for i in range(2,16):
                    xx[:,i]=xx[:,i%2] # exact copies; no new target information
        else:
            score=(xx[:,0]+xx[:,1])/np.sqrt(2)
        yy=(score>0).astype(float)
        if task.startswith("Noise"):
            # Match expected conditional label entropy, not mean flip rate.
            ent=lambda p: -p*np.log(p)-(1-p)*np.log1p(-p)
            lo,hi=.002,.08
            p=brentq(lambda p:ent(p)-(ent(lo)+ent(hi))/2,lo,hi)
            flip=np.where(xx[:,2]>0,hi,lo) if task=="NoiseHeterogeneous" else p
            yy=np.where(rng.random(N)<flip,1-yy,yy)
    # Independent samples, stratification, train-only normalization.
    idx=[rng.permutation(np.flatnonzero(yy==k)) for k in (0,1)]
    split=[np.concatenate([v[int(lo*len(v)):int(hi*len(v))] for v in idx])
           for lo,hi in ((0,.72),(.72,.8),(.8,1))]
    x=torch.from_numpy(xx).double(); y=torch.from_numpy(yy).double()
    x=(x-x[split[0]].mean(0))/x[split[0]].std(0,unbiased=False).clamp_min(1e-12)
    tr,va,te=[(x[i],y[i]) for i in split]
    h={k:dataset_fingerprint(*v) for k,v in zip(
        ("train_sha256","validation_sha256","evaluation_sha256"),(tr,va,te))}
    return tr,va,te,h

def run(job):
    task, seed, arm, pathway, steps, target, out, fresh = job
    if not fresh:
        raise ValueError("D1 v2 requires independently sampled data")
    g.g3.data = independent_data
    InterventionModel.input_features = DIM[task]
    torch.set_num_threads(1)
    o.install("fused")
    InterventionModel.arm, InterventionModel.seed = arm, seed
    InterventionModel.proposal_context = False
    g.AblationModel = InterventionModel
    counters = monte_carlo_gradients.install(g,8,8,True)
    # Stable binary helper assumes two inputs in its compute proxy, not in its gradients.
    original_step=g.ablated_step
    def counted_step(m,opt,dual,x,y,n,seed,t):
        before=dict(counters)
        value=original_step(m,opt,dual,x,y,n,seed,t)
        delta=len(x)*(m.input_dim-2)*m.widths[0]
        main=counters["forward_draws"]-before["forward_draws"]
        aux=counters["aux_draws"]-before["aux_draws"]
        counters["main_backward_proxy"]+=delta*(counters["pathwise_draws"]-before["pathwise_draws"])
        counters["aux_backward_proxy"]+=delta*aux
        return value+delta*(main+aux)
    g.ablated_step=counted_step
    orig_snap = g.g3.snap
    def snap(m,opt,method):
        row = orig_snap(m,opt,method)
        with torch.no_grad():
            row.update(common_cap_law=law(m).tolist(),
                       rate_mu=m.rate_mu.tolist(),
                       rate_sigma=(F.softplus(m.rate_rho)+FLOOR).tolist())
        return row
    g.g3.snap = snap
    def proposal(*args, **kwargs):
        InterventionModel.proposal_context = True
        try:
            return c.pairwise(*args,**kwargs)
        finally:
            InterventionModel.proposal_context = False
    g.proposal = proposal
    c.AUDIT = True
    folder = Path(out)/pathway/arm
    folder.mkdir(parents=True,exist_ok=True)
    g.ROOT = folder
    variant = "no_search" if pathway == "gradient" else "no_rb"
    f = folder/f"{task}_{seed}_{variant}_{steps}.json"
    if f.exists():
        raise FileExistsError(f)
    try:
        g.run((task,seed,"400",steps,"after",variant,target))
    except RepresentationInfeasible as exc:
        failure = f.with_name(f.stem+"_failure.json")
        failure.write_text(json.dumps(dict(task=task,seed=seed,arm=arm,pathway=pathway,
                            steps=steps,status="representation_infeasible",error=str(exc))))
        return str(failure)
    m = InterventionModel.instance
    _,_,test,hashes = g.g3.data(task,seed)
    result = json.loads(f.read_text())
    assert result["hashes"] == hashes
    result.update(arm=arm,pathway=pathway,status="complete",mc_counters=counters,
                  data_seed=data_seed(task,seed),
                  test=g.g3.evaluate(m,test,901001+seed,"DIVA-current",512),
                  terminal_common_cap_law=law(m).detach().tolist(),
                  terminal_true_kl=[float(v.detach()) for v in RefModel.costs(m)])
    f.write_text(json.dumps(result,indent=2,allow_nan=False))
    return str(f)

def summarize(root,out):
    """Strict, all-registered-block analysis; no post-hoc checkpoint selection."""
    from scipy.stats import binomtest
    import numpy as np
    expected={(t,s,p,a) for t in TASKS for s in SEEDS
              for p in ("gradient","joint") for a in ARMS}
    rows={}
    for f in sorted(root.rglob("*.json")):
        if f.name.endswith("_partial.json") or f.name=="manifest.json":
            continue
        r=json.loads(f.read_text())
        if not isinstance(r,dict) or not all(k in r for k in ("task","seed","pathway","arm")):
            continue
        key=tuple(r[k] for k in ("task","seed","pathway","arm"))
        if key not in expected or key in rows or r["steps"]!=32000:
            raise ValueError(f"unregistered or duplicate record: {key} {f}")
        if r["status"]=="complete":
            assert r["data_seed"]==data_seed(r["task"],r["seed"])
            assert r["step_violations"]==0 and r["violations"]==0
            q=np.asarray(r["terminal_common_cap_law"])
            assert q.shape==(3,96) and np.isfinite(q).all() and (q>=0).all()
            np.testing.assert_allclose(q.sum(1),1,atol=1e-8)
        rows[key]=r
    pairs=[]
    for t in TASKS:
        for seed in SEEDS:
            hashes=[r["hashes"] for k,r in rows.items() if k[:2]==(t,seed) and r["status"]=="complete"]
            assert not hashes or all(h==hashes[0] for h in hashes), (t,seed)
            for path in ("gradient","joint"):
                full=rows.get((t,seed,path,"full"))
                for arm in ARMS[1:]:
                    other=rows.get((t,seed,path,arm))
                    pair=dict(task=t,seed=seed,pathway=path,control=arm,
                              full_status=full["status"] if full else "missing",
                              control_status=other["status"] if other else "missing")
                    if full and other and full["status"]==other["status"]=="complete":
                        q=np.asarray(full["terminal_common_cap_law"]); z=np.asarray(other["terminal_common_cap_law"])
                        tv=float(np.abs(q-z).sum(1).mean()/2)
                        fk,ok=sum(full["terminal_true_kl"]),sum(other["terminal_true_kl"])
                        fe,oe=[r["trace"][-1]["expected_connections"] for r in (full,other)]
                        fp,op=[r["trace"][-1]["physical_connections"] for r in (full,other)]
                        fn,on=[r["test"]["nll"] for r in (full,other)]
                        train_ok=all(r["train"]["conditional_nll"]<=.15 for r in (full,other))
                        matched=train_ok and max(fn,on)<=.165 and abs(fn-on)<=.015
                        pair.update(tv=tv,delta_true_kl=fk-ok,delta_expected_connections=fe-oe,
                                    delta_physical_connections=fp-op,delta_test_nll=fn-on,
                                    train_feasible_both=train_ok,matched_quality=matched,
                                    useful_kl=bool(matched and fk<ok),useful_connections=bool(matched and fe<oe))
                    pairs.append(pair)
    contrasts=[]
    def contrast(group,label):
        valid=[p for p in group if "tv" in p]
        n=len(group); k=sum(p["tv"]>.05 for p in valid)
        return dict(**label,registered=n,observed=len(valid),tv_gt_005=k,
                    median_tv=float(np.median([p["tv"] for p in valid])) if valid else None,
                    p_one_sided=float(binomtest(k,n,.5,alternative="greater").pvalue),
                    matched_quality=sum(p["matched_quality"] for p in valid),
                    useful_kl=sum(p["useful_kl"] for p in valid),
                    useful_connections=sum(p["useful_connections"] for p in valid))
    for path in ("gradient","joint"):
        for arm in ARMS[1:]:
            group=[p for p in pairs if p["pathway"]==path and p["control"]==arm]
            contrasts.append(contrast(group,dict(pathway=path,control=arm,scope="pooled_independent_task_blocks")))
    primary=[r for r in contrasts if r["control"] in ("uniform","shuffled")]
    previous=0
    for i,r in enumerate(sorted(primary,key=lambda x:x["p_one_sided"])):
        previous=max(previous,min(1.,(len(primary)-i)*r["p_one_sided"]))
        r["p_holm_primary"]=previous
    per_task=[contrast([p for p in pairs if (p["task"],p["pathway"],p["control"])==(t,path,a)],
                       dict(task=t,pathway=path,control=a,scope="descriptive"))
              for t in TASKS for path in ("gradient","joint") for a in ARMS[1:]]
    complete=sum(r["status"]=="complete" for r in rows.values())
    report=dict(protocol="D1-v2",registered=len(expected),recorded=len(rows),completed=complete,
                missing=[list(k) for k in sorted(expected-rows.keys())],
                scientific_failures=[list(k) for k,r in rows.items() if r["status"]!="complete"],
                contrasts=contrasts,per_task=per_task,pairs=pairs)
    out.mkdir(parents=True,exist_ok=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    lines=["# D1 v2 — causal intervention","",f"Registered {len(expected)}; recorded {len(rows)}; completed {complete}.",
           "", "| Pathway | Control | TV > .05 / registered | Median TV | Holm primary p | Matched | Lower native KL | Fewer expected connections |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in contrasts:
        lines.append(f"| {r['pathway']} | {r['control']} | {r['tv_gt_005']}/{r['registered']} | {r['median_tv']} | {r.get('p_holm_primary','secondary')} | {r['matched_quality']} | {r['useful_kl']} | {r['useful_connections']} |")
    lines+=["","Task-specific contrasts, paired effect directions, missing cells and scientific failures are in summary.json. No universal or optimality claim follows from divergence alone. Conditional quality comparisons are descriptive."]
    (out/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines),flush=True)
    if expected-rows.keys():
        raise RuntimeError("Incomplete confirmation: summary retained, do not adopt as final.")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    p.add_argument("--fresh-data",action="store_true",default=True)
    p.add_argument("--summarize",type=Path,help="Root containing downloaded confirmation artifacts")
    p.add_argument("--out",type=Path)
    p.add_argument("--steps",type=int,default=32000)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--target",type=float,default=.15)
    p.add_argument("--tasks",nargs="+",choices=TASKS,default=TASKS)
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    p.add_argument("--pathways",nargs="+",choices=("gradient","joint"),default=("gradient","joint"))
    a=p.parse_args()
    if a.summarize:
        if a.out is None: p.error("--summarize needs --out")
        summarize(a.summarize,a.out)
        return
    check()
    if a.check:
        return
    if a.out is None or a.steps < 1 or a.workers < 1 or a.target <= 0:
        p.error("positive steps/workers/target and a new --out required")
    a.out.mkdir(parents=True,exist_ok=False)
    jobs=[(t,s,arm,path,a.steps,a.target,str(a.out.resolve()),a.fresh_data) for t in a.tasks
          for s in a.seeds for path in a.pathways for arm in a.arms]
    (a.out/"manifest.json").write_text(json.dumps(jobs,indent=2))
    with cf.ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context("spawn"),
                                max_tasks_per_child=1) as pool:
        for future in cf.as_completed([pool.submit(run,j) for j in jobs]):
            print("DONE",future.result(),flush=True)

if __name__=="__main__":
    main()

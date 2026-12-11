"""S5: frozen S3.A/S2/S4.B transfer to four binary tasks.

Reuse the exact registered training functions. Only substitute the data
source, and perform terminal test evaluation after training completes.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import joint_optimality as j
import adaptive_exploration as s3
import shared_exploration as s2
import optimality_reference as s4
from synthetic_data import data
from predictive_evaluation import evaluate

TASKS=("xor","radial","DoubleMoon","Spiral")
SEEDS=(42,123,456,789,1000)
MODES=("adaptive-frontier","s2","direct-width8")

def run(job):
    task,seed,mode,steps,dest=job
    dest=Path(dest)
    # Materialize once per worker; the training functions receive the
    # exact original training/validation tuples and hashes.
    tr,va,te,hashes=data(task,seed)
    mod={"adaptive-frontier":s3,"s2":s2,"direct-width8":s4}[mode]
    original_data=mod.data
    original_endpoint=mod.endpoint
    terminal=[]
    def fixed_data(requested,requested_seed):
        assert requested=="SpiralHard" and requested_seed==seed
        return tr,va,te,hashes
    def final_endpoint(m,opt,train,validation,s,t):
        assert t==steps and s==seed and train is tr and validation is va
        result=original_endpoint(m,opt,train,validation,s,t)
        # Called exactly once, after the final update and proposal.
        # Keep test scores outside the original return value so no
        # training or selection policy can read them.
        terminal.append(evaluate(m,te,901001+seed,"DIVA-current",256))
        return result
    mod.data=fixed_data
    mod.endpoint=final_endpoint
    try:
        if mode=="direct-width8":
            row=s4.neural((seed,8,steps,dest))
        elif mode=="s2":
            row=s2.run_seed((seed,"s2",steps,dest,False))
        else:
            row=s3.run_seed((seed,"adaptive-frontier",steps,dest))
        if row.get("status")!="completed":
            return dict(task=task,mode=mode,seed=seed,status="failed",
                        error=row.get("error","unknown failure"))
        assert len(terminal)==1
        result=json.loads((dest/"result.json").read_text())
        assert result["hashes"]==hashes
        # The recorded wall time includes terminal test scoring in the
        # wrapper, and direct also includes S4's original extra MC estimates.
        result.update(task=task,s5_mode=mode,test_scored=True,test=terminal[0],
                      data_counts=[len(tr[1]),len(va[1]),len(te[1])],
                      frozen_reference="1ae83d23e84233614364504fc6a49de0267b0645")
        j.atomic_json(dest/"result.json",result)
        fin=result["final"]
        if mode=="direct-width8":
            fw=result["forward_proxy"]
            bw=result["backward_proxy"]
            searches=0
        else:
            fw=result["total_forward_proxy"]
            bw=result["training_backward_proxy"]
            searches=len(result["proposals"])
        row=dict(task=task,seed=seed,mode=mode,status="completed",
            steps=steps,hashes=hashes,train_n=len(tr[1]),
            train_conditional_nll=fin["train"]["conditional_nll"],
            objective=fin["common_objective"],
            objective_per_example=fin["common_objective"]/len(tr[1]),
            val_nll=fin["validation"]["nll"],
            val_accuracy=fin["validation"]["accuracy"],
            test_nll=terminal[0]["nll"],test_accuracy=terminal[0]["accuracy"],
            test_conditional_nll=terminal[0]["conditional_nll"],
            joint_kl=fin["joint_kl"],physical_connections=fin["physical_connections"],
            expected_connections=fin["expected_connections"],
            widths=fin["widths"],risk_checks=result["risk_checks"],
            risk_violations=result["risk_violations"],
            forward_proxy=fw,backward_proxy=bw,searches=searches,
            wall_seconds=result["wall_seconds"],
            raw_sha256=hashlib.sha256((dest/"result.json").read_bytes()).hexdigest())
        assert row["risk_violations"]==0
        print("S5 DONE",task,mode,seed,row["objective_per_example"],
              row["test_nll"],row["test_accuracy"],flush=True)
        return row
    finally:
        mod.data=original_data
        mod.endpoint=original_endpoint

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks",nargs="+",choices=TASKS,default=list(TASKS))
    p.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    p.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    p.add_argument("--steps",type=int,default=8000)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.steps<1200 or a.workers<1 or any(len(set(v))!=len(v) for v in (a.tasks,a.modes,a.seeds)):
        p.error(">=1200 steps, positive workers, unique tasks/modes/seeds required")
    a.out.mkdir(parents=True,exist_ok=False)
    jobs=[(t,s,m,a.steps,a.out/t/f"{m}-{s}") for t in a.tasks for s in a.seeds for m in a.modes]
    rows=[]
    with cf.ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context("spawn")) as ex:
        fs={ex.submit(run,z):z for z in jobs}
        for f in cf.as_completed(fs):
            try:
                rows.append(f.result())
            except Exception as exc:
                t,s,m,_,_=fs[f]
                rows.append(dict(task=t,seed=s,mode=m,status="failed",error=repr(exc)))
            rows.sort(key=lambda v:(v["task"],v["mode"],v["seed"]))
            j.atomic_json(a.out/"summary.json",dict(workers=a.workers,registered=len(jobs),rows=rows))
    # All planned runs attempted, failures retained. Same-task, same-seed
    # split hashes must agree across every successful arm.
    for t in a.tasks:
        for s in a.seeds:
            matching=[r for r in rows if r["task"]==t and r["seed"]==s and r["status"]=="completed"]
            assert not matching or all(r["hashes"]==matching[0]["hashes"] for r in matching)
    if any(r["status"]!="completed" for r in rows):
        raise SystemExit(1)

if __name__=="__main__":
    main()

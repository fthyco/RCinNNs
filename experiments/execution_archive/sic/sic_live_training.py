"""S3: live structural decisions, matched weighted evidence, frozen Stable source.

All policies retain Stable's candidate generator, nonnegative partial-MC screening,
allocation checks, confirmation threshold, weight update and original training set.
The full-data policy is a finite-MC reference, not an exact posterior oracle.
"""
import argparse, inspect, json, os, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'code'/'src')]
import numpy as np
import torch
from torch.nn import functional as F
import sic_compression_audit as comp

POLICIES=('uniform','full','stratified','local_moments','stratified_matched')
POLICY='uniform'
CACHE={}
BUILD=[]
def select(x,y,seed,sid,B):
    if POLICY=='uniform':
        import certified_screening as c
        ids=torch.randperm(len(y),generator=c.g.g3.generator(sid))[:B]
        return x[ids],y[ids],None,dict(points=len(ids),bytes=24*len(ids))
    if POLICY=='full':
        return x,y,None,dict(points=len(y),bytes=24*len(y))
    key=(seed,B)
    if key not in CACHE:
        t=time.perf_counter()
        X=x.detach().cpu().numpy(); Y=y.detach().cpu().numpy().reshape(-1)
        assert X.shape[1]==2 and set(np.unique(Y))=={0.,1.}
        lo=X.min(0); span=np.maximum(np.ptp(X,axis=0),1e-12); z=2*(X-lo)/span-1
        cap=min(len(Y),B*3//4)
        calibration=0.
        if POLICY=='local_moments':
            ix,p=comp.local(z,Y,cap,np.random.default_rng(seed+12))
        else:
            if POLICY=='stratified_matched':
                tc=time.perf_counter()
                ix0,_=comp.local(z,Y,cap,np.random.default_rng(seed+12))
                cap=len(ix0); calibration=time.perf_counter()-tc
            ix,p=comp.strat(z,Y,cap,np.random.default_rng(seed+11))
        assert len(ix)<=B and 32*len(ix)<=24*B
        assert np.min(p)>=-1e-10 and abs(np.sum(p)-1)<1e-8
        p=np.maximum(p,0); p/=p.sum()
        meta=dict(points=len(ix),bytes=32*len(ix))
        CACHE[key]=(torch.as_tensor(X[ix],dtype=x.dtype),torch.as_tensor(Y[ix],dtype=y.dtype),
                    torch.as_tensor(p,dtype=x.dtype),meta)
        BUILD.append(dict(seed=seed,stage=B,**meta,seconds=time.perf_counter()-t-calibration,
                          match_calibration_seconds=calibration))
    return CACHE[key]

def loss(model,xx,yy,ds,weights,p):
    # Preserve Stable's mean exactly for its original small uniform samples.
    if p is None and len(yy)<=512:
        z=model.logits(xx,ds,weights)
        return F.binary_cross_entropy_with_logits(z,yy.expand_as(z),reduction='none').mean(1)
    if p is not None:
        z=model.logits(xx,ds,weights)
        return F.binary_cross_entropy_with_logits(z,yy.expand_as(z),reduction='none')@p
    # Full reference: accumulate over all samples without a huge logits tensor.
    acc=torch.zeros(len(ds),dtype=xx.dtype,device=xx.device)
    for off in range(0,len(yy),256):
        xb=xx[off:off+256];yb=yy[off:off+256]
        z=model.logits(xb,ds,weights)
        acc+=F.binary_cross_entropy_with_logits(z,yb.expand_as(z),reduction='none').sum(1)
    return acc/len(yy)

DIAGNOSTIC=r'''
    # Independent full-data comparison of each policy's selected candidates
    # at its own live state. Same 24 draws and global support, no training effect.
    full_diag=[]
    if t in SIC_DIAG_STEPS:
        diag_scores=[]
        for row in rows:
            sc=float(SIC_LOSS(full,x,y,row['ds'],global_weights(),None).mean())+row['kl']
            diag_scores.append(dict(name=row['name'],index=row['index'],score=sc))
        for rank in ranks:
            rr_diag=[q for q in diag_scores if q['name'].startswith(rank['kind'])]
            best_diag=min(rr_diag,key=lambda q:(q['score'],q['index']))
            chosen_diag=next(q for q in rr_diag if q['name']==rank['selected'])
            full_diag.append(dict(kind=rank['kind'],chosen=chosen_diag['name'],reference=best_diag['name'],
                                  match=chosen_diag['name']==best_diag['name'],
                                  regret=max(0.,chosen_diag['score']-best_diag['score'])))
'''

def instrument(c,steps):
    src=inspect.getsource(c.pairwise)
    replacements=[
        ('ids=torch.randperm(n,generator=g.g3.generator(s))[:B];return x[ids],y[ids],a.draws(s+1,S),torch.rand((S,L),generator=g.g3.generator(s+2),dtype=bm.dtype)',
         'rx,ry,rp,rm=SIC_SELECT(x,y,seed,s,B);return rx,ry,a.draws(s+1,S),torch.rand((S,L),generator=g.g3.generator(s+2),dtype=bm.dtype),rp,rm'),
        ('xx,yy,weights,u=c','xx,yy,weights,u,rp,rm=c'),
        (";z=a.logits(xx,ds,weights);loss=F.binary_cross_entropy_with_logits(z,yy.expand_as(z),reduction='none').mean(1)",
         ';loss=SIC_LOSS(a,xx,yy,ds,weights,rp)'),
        ('ids=torch.randperm(n,generator=g.g3.generator(sid))[:128];xx,yy=x[ids],y[ids]',
         'xx,yy,screen_prob,screen_meta=SIC_SELECT(x,y,seed,sid,128)'),
        ("z=a.logits(xx,ds,weights);return F.binary_cross_entropy_with_logits(z,yy.expand_as(z),reduction='none').mean(1)",
         'return SIC_LOSS(a,xx,yy,ds,weights,screen_prob)'),
        ('    audit_seconds=',DIAGNOSTIC+'\n    audit_seconds='),
        ('work+=(1+len(finalists))*min(n,512)*64*unit(w)','work+=(1+len(finalists))*len(c[1])*64*unit(w)'),
        ('len(vals)*min(n,128)*24+(1+len(finalists))*min(n,512)*64','len(vals)*B*24+(1+len(finalists))*len(c[1])*64'),
        ('return dict(step=t,','return dict(sic_screen=screen_meta,sic_confirmation=c[5],sic_full_reference=full_diag,step=t,'),
    ]
    for old,new in replacements:
        if src.count(old)!=1: raise RuntimeError('Stable source changed: '+old)
        src=src.replace(old,new)
    c.SIC_SELECT=select;c.SIC_LOSS=loss;c.SIC_DIAG_STEPS={800,4000,max(800,steps-400)}
    exec(compile(src,'<sic_live_pairwise>','exec'),c.__dict__)
    # Evaluate original held-out split once, only after training ends.
    run_src=inspect.getsource(c.g.run)
    old='tr,va,_,hashes=g3.data(task,seed)'
    if run_src.count(old)!=1: raise RuntimeError('training split marker changed')
    run_src=run_src.replace(old,'tr,va,te,hashes=g3.data(task,seed)')
    old=' r=dict(predictive_constraint='
    if run_src.count(old)!=1: raise RuntimeError('result marker changed')
    run_src=run_src.replace(old," heldout=g3.evaluate(m,te,901001+seed,'DIVA-current',128)\n r=dict(heldout_test=heldout,predictive_constraint=")
    exec(compile(run_src,'<sic_heldout_report>','exec'),c.g.__dict__)

def main():
    global POLICY
    p=argparse.ArgumentParser();p.add_argument('--policy',choices=POLICIES,required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--steps',type=int,default=8000);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    POLICY=args.policy;out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    import certified_screening as c
    torch.set_num_threads(1)
    instrument(c,args.steps)
    c.ROOT=out/'smoke';c.check()
    CACHE.clear();BUILD.clear()
    c.ROOT=out/'runs'
    # Audit the nonnegative-weight screen against the same-representation exhaustive
    # reference; report its overhead separately from the policy's work.
    t=time.perf_counter();c.run((args.seed,args.steps,True,.15));elapsed=time.perf_counter()-t
    paths=list(c.ROOT.rglob(f'SpiralHard_{args.seed}_no_rb_{args.steps}.json'))
    assert len(paths)==1
    d=json.loads(paths[0].read_text());last=d['trace'][-1];proposals=d['proposals']
    diag=[v for p in proposals for v in p['sic_full_reference']]
    assert d['violations']==0 and d['step_violations']==0 and d['max_risk']<=.01+1e-12
    assert all(r['regret']<=1e-10 for p in proposals for r in p['ranks'])
    assert proposals
    summary=dict(policy=POLICY,seed=args.seed,steps=args.steps,train=d['train'],validation=last['validation'],
                 test=d['heldout_test'],widths=last['widths'],expected_connections=last['expected_connections'],
                 physical_connections=last['physical_connections'],joint_kl=sum(last['kl']),
                 constraint_met=d['train']['conditional_nll']<=.15,
                 risk_violations=d['step_violations'],max_risk=d['max_risk'],
                 accepted=sum(p['accepted'] for p in proposals),proposals=len(proposals),
                 proposal_work=d['proposal_work'],training_work=d['work'],
                 wall_seconds=elapsed,audit_seconds=sum(p['audit_seconds'] for p in proposals),
                 screening_seconds=sum(p['screen_seconds'] for p in proposals),
                 build=BUILD,screen_points=proposals[0]['sic_screen']['points'],
                 screen_bytes=proposals[0]['sic_screen']['bytes'],
                 confirmation_points=proposals[0]['sic_confirmation']['points'],
                 confirmation_bytes=proposals[0]['sic_confirmation']['bytes'],
                 full_reference_ranks=len(diag),full_reference_matches=sum(v['match'] for v in diag),
                 full_reference_mean_regret=float(np.mean([v['regret'] for v in diag])) if diag else None)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('SIC_S3_SUMMARY',json.dumps(summary,allow_nan=False),flush=True)
if __name__=='__main__': main()

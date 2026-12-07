"""D2: empirical information of common-cap architecture distributions. No training."""
import argparse, hashlib, json, math, pathlib, zipfile
import numpy as np
from scipy.special import xlogy, ndtr
TASKS=['Linear','Parity4','Teacher','Sparse2','Sparse8','Redundant']
ARMS=['full','uniform','shuffled','decoupled','size']
PATHS=['gradient','joint']
SEEDS=list(range(12001,12011))
EPS=1e-10

def read_records(manifest, directory):
    m=json.loads(pathlib.Path(manifest).read_text()); records={}; verified=[]
    for a in m['core']:
        p=pathlib.Path(directory)/f"github-actions-artifact-{a['id']}.zip"
        digest=hashlib.sha256(p.read_bytes()).hexdigest(); assert digest==a['digest'].removeprefix('sha256:')
        with zipfile.ZipFile(p) as z:
            for f in z.namelist():
                if not f.endswith('.json') or f=='manifest.json' or f.endswith('_partial.json'): continue
                b=z.read(f);r=json.loads(b);k=(r['task'],int(r['seed']),r['pathway'],r['arm']); assert k not in records
                assert a['name']==f'd1-v2-records-{k[0]}-{k[1]}-{k[2]}'
                row={'status':r['status'],'sha256':hashlib.sha256(b).hexdigest(),'artifact_id':a['id']}
                if r['status']=='complete':
                    law=np.array(r['terminal_common_cap_law'],float); assert law.shape==(3,96) and np.isfinite(law).all() and (law>=0).all() and np.allclose(law.sum(1),1,atol=1e-10,rtol=0)
                    row.update(law=law,hashes=r['hashes'],data_seed=int(r['data_seed']),train=float(r['train']['conditional_nll']),test=float(r['test']['nll']),risk=float(r['max_risk']))
                records[k]=row
        verified.append(a['id'])
    assert len(verified)==120 and len(records)==600 and set(records)=={(t,s,p,a) for t in TASKS for s in SEEDS for p in PATHS for a in ARMS}
    for t in TASKS:
        for s in SEEDS:
            rows=[records[t,s,p,a] for p in PATHS for a in ARMS if records[t,s,p,a]['status']=='complete'];assert len({json.dumps(r['hashes'],sort_keys=True) for r in rows})==1 and len({r['data_seed'] for r in rows})==1
    assert len({records[t,s,'joint','full']['data_seed'] for t in TASKS for s in SEEDS})==60
    return records

def entropy(p,axis=None): return -np.sum(xlogy(p,p),axis=axis)
def prior_law():
    # D=ceil(log(10)/softplus(eta)); last bin contains overflow.
    c=np.log(np.expm1(np.log(10)/np.arange(1,96)))
    tail=ndtr(c+.7);return np.r_[1-tail[0],tail[:-1]-tail[1:],tail[-1]]
def coarsen(laws,cut):
    return [np.concatenate([laws[:,l,:k-1],laws[:,l,k-1:].sum(1,keepdims=True)],axis=1) for l,k in enumerate(cut)]
def joint(m): return np.einsum('ni,nj,nk->nijk',*m,optimize=True).reshape(len(m[0]),-1)
def kl(p,q): return float(np.sum(xlogy(p,p)-xlogy(p,q)))
def kernel_test(laws,labels,seeds,perms=1999):
    # label-permutation within model-seed blocks; excludes same-block pairs.
    kernel=np.ones((len(laws),len(laws)))
    for layer in range(3):
        root=np.sqrt(laws[:,layer,:]);kernel*=root@root.T
    mask=seeds[:,None]!=seeds[None,:]; kernel=kernel[mask]
    def stat(y):
        same=(y[:,None]==y[None,:])[mask];return float(kernel[same].mean()-kernel[~same].mean())
    obs=stat(labels); rng=np.random.default_rng(62027); ge=0
    for _ in range(perms):
        y=labels.copy()
        for s in np.unique(seeds):
            idx=np.flatnonzero(seeds==s);y[idx]=rng.permutation(y[idx])
        ge+=stat(y)>=obs-1e-14
    return {'affinity_separation':obs,'permutation_p':(1+ge)/(1+perms),'permutations':perms}
def panel(records,tasks,arms,path,complete_all=False):
    # primary uses complete rectangular blocks. For all-arm sensitivity retain whole seed blocks across all tasks.
    seeds=[s for s in SEEDS if all(records[t,s,path,a]['status']=='complete' for t in tasks for a in arms)]
    if len(seeds)<2:return {'seeds':seeds,'reason':'insufficient balanced complete blocks'}
    all_laws=np.array([records[t,s,path,a]['law'] for t in tasks for s in seeds for a in arms]);cut=(np.argmax(np.cumsum(all_laws,axis=-1)>=1-EPS,axis=-1)+1).max(0);cut=np.maximum(cut,2)
    # coarsening final tail bin loses at most 3 EPS probability of an event beyond cutoff, report conditional bound.
    tail=max(float(sum(r[l,k:].sum() for l,k in enumerate(cut))) for r in all_laws)
    # Information loss <= tail*log(K): label independent of tail? use safe h(tail)+tail log(K) bound for conditional entropy.
    bound=float(entropy(np.array([tail,1-tail]))+tail*math.log(len(tasks)*len(seeds)))
    prior=coarsen(np.tile(prior_law(),(1,3,1)),cut);pp=joint(prior)[0]; results={}; labels=np.repeat(np.arange(len(tasks)),len(seeds)); ss=np.tile(seeds,len(tasks))
    for a in arms:
        rr=[records[t,s,path,a] for t in tasks for s in seeds];laws=np.array([r['law'] for r in rr]);q=joint(coarsen(laws,cut));q/=q.sum(1,keepdims=True)
        K=len(tasks);B=len(seeds); group=q.reshape(K,B,-1).mean(1); agg=group.mean(0);h0=float(entropy(agg));hz=float(entropy(group,axis=1).mean());hi=float(entropy(q,axis=1).mean());iz=h0-hz;ij=h0-hi;within=hz-hi
        # Prior-KL decomposition, same coarsened support. Full joint of layer-width law, not product of averaged marginals.
        avg_prior=float(np.mean([kl(x,pp) for x in q])); agg_prior=kl(agg,pp);assert abs(avg_prior-agg_prior-ij)<1e-8
        # Leave one seed label out across tasks. 1% uniform label smoothing, no fitted hyperparameters.
        gains=[];acc=[]
        for b in range(B):
            held=q.reshape(K,B,-1)[:,b,:];fit=(group*B-held)/(B-1);fit=np.maximum(fit,0);total=fit.sum(0); post=np.divide(fit,total,out=np.full_like(fit,1/K),where=total>0);post=.99*post+.01/K
            ties=np.isclose(post,post.max(0),rtol=0,atol=1e-14);decision=ties/ties.sum(0)
            gains.append(float(np.sum(held*np.log(K*post))/K));acc.append(float(np.sum(held*decision)/K))
        feasible=sum(r['train']<=.15 for r in rr); both=sum(r['train']<=.15 and r['test']<=.165 for r in rr)
        results[a]={'n':len(rr),'I_task_nats':iz,'I_run_identity_nats':ij,'I_within_task_run_identity_nats':within,'I_task_fraction':iz/math.log(K),'mean_width_prior_kl_nats':avg_prior,'aggregate_width_prior_kl_nats':agg_prior,'prior_identity_error':avg_prior-agg_prior-ij,'heldout_log_gain_nats':float(np.mean(gains)),'heldout_expected_accuracy':float(np.mean(acc)),'heldout_by_seed_gain':gains,'heldout_by_seed_accuracy':acc,'train_feasible':feasible,'train_and_test_feasible':both,**kernel_test(laws,labels,ss)}
    return {'tasks':tasks,'seeds':seeds,'cutoff':cut.tolist(),'max_collapsed_tail_probability':tail,'information_loss_bound_nats':bound,'chance_accuracy':1/len(tasks),'results':results}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);ap.add_argument('--artifacts',required=True);ap.add_argument('--out',required=True);a=ap.parse_args();r=read_records(a.manifest,a.artifacts);out={'source':'D1 run 47808024288 attempt 1; six-condition retrospective analysis','new_training_runs':0,'record_count':len(r),'complete':sum(x['status']=='complete' for x in r.values()),'panels':{}}
    for p in PATHS:
        for name,tasks,arms in [('primary',TASKS,ARMS[:3]),('same_input_16d',TASKS[2:],ARMS[:3]),('sparse_pair',['Sparse2','Sparse8'],ARMS[:3]),('all_arm_sensitivity',TASKS,ARMS)]:
            out['panels'][p+'_'+name]=panel(r,tasks,arms,p)
    pathlib.Path(a.out).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()

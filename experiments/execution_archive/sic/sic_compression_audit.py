"""S2: fixed-state evidence compression, no changes to Stable decisions.
All competitors use <= original sample count AND <= nominal float64 payload.
The Gaussian SIC formula is not used: scores are actual BCE + exact KL.
"""
import argparse, inspect, json, os, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'code'/'src')]
import numpy as np
import torch
from torch.nn import functional as F
from numpy.polynomial.chebyshev import chebvander2d
import sic_audit as s0
CACHE={}

def groups(z,y,k):
    key=np.column_stack((np.clip(((z+1)*k/2).astype(int),0,k-1),y.astype(int)))
    _,inv=np.unique(key,axis=0,return_inverse=True)
    return [np.flatnonzero(inv==i) for i in range(inv.max()+1)]

def grid(z,y,cap,q):
    best=groups(z,y,1)
    for k in range(2,33):
        gs=groups(z,y,k)
        if sum(min(q,len(g)) for g in gs)<=cap: best=gs
    return best

def strat(z,y,cap,rng):
    gs=grid(z,y,cap,1); counts=np.array([len(g) for g in gs]); a=np.ones(len(gs),int)
    for _ in range(cap-len(gs)):
        a[np.argmax(np.where(a<counts,cap*counts/len(y)-a,-np.inf))]+=1
    ix=np.concatenate([rng.choice(g,k,replace=False) for g,k in zip(gs,a)])
    p=np.concatenate([np.full(k,len(g)/len(y)/k) for g,k in zip(gs,a)])
    return ix,p

def moments(z):
    a,b=z.T
    return np.column_stack((np.ones(len(z)),a,b,a*a,a*b,b*b))

def local(z,y,cap,rng):
    idx=[]; weights=[]
    for g in grid(z,y,cap,6):
        zg=z[g]; lo=zg.min(0); span=np.maximum(np.ptp(zg,axis=0),1e-12)
        V=moments((zg-lo)/span)
        active=[]; w=np.empty(0)
        for j in range(len(g)):
            active.append(j); w=np.r_[w,1.]
            if len(w)<=6: continue
            v=np.linalg.svd(V[active].T,full_matrices=True)[2][-1]
            pos=v>1e-14; neg=v<-1e-14
            a=np.min(w[neg]/(-v[neg])); b=np.min(w[pos]/v[pos])
            w=w+a*v if rng.random()<b/(a+b) else w-b*v
            rem=int(np.argmin(w)); w=np.delete(w,rem); active.pop(rem)
        assert np.max(np.abs(w@V[active]-V.sum(0)))<1e-7
        idx.extend(g[active]); weights.extend(w/len(y))
    return np.array(idx),np.array(weights)

def giga(V,M):
    target=V.mean(0); norm=np.linalg.norm(V,axis=1); A=V/np.maximum(norm[:,None],1e-30)
    t=target/np.linalg.norm(target); v=A@t
    j=int(v.argmax()); w=np.zeros(len(V)); w[j]=1.; u=A[j].copy()
    for _ in range(1,M):
        c=A@u; a=u@t; den=np.sqrt(np.maximum(1-c*c,0))
        score=np.divide(v-a*c,den,out=np.full_like(c,-np.inf),where=den>1e-10)
        j=int(score.argmax()); b=v[j]; z=c[j]; num=b-a*z; denom=num+a-b*z
        if num<=1e-13 or denom<=0: break
        g=np.clip(num/denom,0,1); u=(1-g)*u+g*A[j]; scale=np.linalg.norm(u); u/=scale
        w*=(1-g)/scale; w[j]+=g/scale
    w*=np.linalg.norm(target)*(u@t)/np.maximum(norm,1e-30)
    ix=np.flatnonzero(w>0); return ix,w[ix]/w[ix].sum()

def cheb(z,p):
    return chebvander2d(z[:,0],z[:,1],[p,p]).reshape(len(z),-1)[:,[i*(p+1)+j for i in range(p+1) for j in range(p+1-i)]]

def build(x,y,seed,B):
    key=(seed,B)
    if key in CACHE: return CACHE[key]
    start=time.perf_counter(); X=x.detach().cpu().numpy(); Y=y.detach().cpu().numpy().reshape(-1)
    assert X.shape[1]==2 and set(np.unique(Y))<= {0.,1.}
    lo=X.min(0); hi=X.max(0); span=np.maximum(hi-lo,1e-12); z=2*(X-lo)/span-1
    # Raw float64 x,y records: 24 B each. Weighted x,y,p: 32 B each.
    cap=min(len(Y),B*3//4); methods={}
    def put(name,xx,yy,p,bytes_,elapsed,nonnegative=True):
        assert len(p)<=B and bytes_<=24*B and abs(p.sum()-1)<1e-8
        if nonnegative: assert p.min()>=-1e-10
        methods[name]=(torch.as_tensor(xx,dtype=x.dtype),torch.as_tensor(yy,dtype=y.dtype).reshape(-1),
                       torch.as_tensor(p,dtype=x.dtype),dict(points=len(p),bytes=int(bytes_),build_seconds=elapsed,weight_l1=float(abs(p).sum())))
    for name,fun,offset in [('stratified',strat,11),('local_moments',local,12)]:
        t=time.perf_counter(); ix,p=fun(z,Y,cap,np.random.default_rng(seed+offset))
        put(name,X[ix],Y[ix],p,32*len(p),time.perf_counter()-t)
    t=time.perf_counter(); rng=np.random.default_rng(1941+seed)
    W=rng.normal(size=(2,64)); W/=np.linalg.norm(W,axis=0)
    f=np.maximum(z@W+rng.uniform(-.8,.8,64),0)
    V=np.column_stack([np.ones(len(Y)),f,Y[:,None]*f,f*f,f[:,:32]*f[:,32:]])
    V/=np.maximum(np.sqrt(np.mean(V*V,axis=0)),1e-8)
    ix,p=giga(V,cap)
    put('giga_moments',X[ix],Y[ix],p,32*len(p),time.perf_counter()-t)
    # Adapt packed polynomial to BCE by integrating a fitted loss polynomial.
    # Public Chebyshev nodes, per-label empirical moments; signed quadrature allowed.
    t=time.perf_counter(); k=int(np.sqrt(B//2)); degree=k-2
    a=np.cos(np.pi*(np.arange(k)+.5)/k); A=np.array(np.meshgrid(a,a)).reshape(2,-1).T
    T=cheb(A,degree); Z=cheb(z,degree); P=np.linalg.pinv(T)
    p=np.concatenate([(Z[Y==v].sum(0)/len(Y))@P for v in (0.,1.)])
    xx=np.tile((A+1)*span/2+lo,(2,1)); yy=np.repeat([0.,1.],len(A))
    payload=8*(2*Z.shape[1]+4+2) # moments, domain bounds and public degree/count
    put('packed_polynomial',xx,yy,p,payload,time.perf_counter()-t,False)
    CACHE[key]=methods
    return methods

def wloss(model,ds,weights,rep):
    xx,yy,p,_=rep
    z=model.logits(xx,ds,weights)
    return F.binary_cross_entropy_with_logits(z,yy.expand_as(z),reduction='none')@p

SCREEN=r'''
    reps=SIC_BUILD(x,y,seed,128)
    sic_s2={}
    for name,rep in reps.items():
        vals=[]
        for r in rows:
            v=float(SIC_WLOSS(full,r['ds'],global_weights(),rep).mean())+r['kl']
            vals.append(dict(name=r['name'],index=r['index'],score=v))
        out=[]
        for rank in sic_ranks:
            group=[v for v in vals if v['name'].startswith(rank['kind'])]
            chosen=min(group,key=lambda v:(v['score'],v['index']))
            ref=next(v for v in oracle_rows if v['name']==chosen['name'])
            oracle_best=next(v for v in oracle_rows if v['name']==rank['full'])
            out.append(dict(kind=rank['kind'],chosen=chosen['name'],full=rank['full'],
                            match=chosen['name']==rank['full'],regret=max(0.,ref['full']-oracle_best['full'])))
        sic_s2[name]=dict(ranks=out,screen_meta=rep[3],scores=vals)
'''
CONFIRM=r'''
    # Evaluate the same S0 finalists on the same 64 draws and support.
    # This isolates evidence in confirmation, not the joint end-to-end policy.
    for name,rep in SIC_BUILD(x,y,seed,512).items():
        def sev(mu,rho):
            a.rate_mu.copy_(mu);a.rate_rho.copy_(rho);q=a.laws()
            ds=torch.stack([torch.searchsorted(v.cumsum(0),c[3][:,i].contiguous()).clamp_max(len(v)-1)+1 for i,v in enumerate(q)],1)
            return SIC_WLOSS(a,ds,c[2],rep),float(sum(a.costs()))
        bl,bkl=sev(bm,br); rr=[]
        for _,nm,mu,rho,_ in finalists:
            ll,kl=sev(mu,rho); gain=bl-ll+(bkl-kl)/scale
            rr.append(dict(name=nm,gain=float(gain.mean()),se=float(gain.std()/math.sqrt(len(gain)))))
        wn=max(rr,key=lambda v:v['gain']) if rr else None
        ac=bool(apply and wn and base_risk<=.01+1e-12 and next(v for v in rs if v['name']==wn['name'])['evaluation_risk']<=.01+1e-12 and wn['gain']>max(.001,2*wn['se']))
        sic_s2[name].update(confirm=rr,accepted=ac,winner=wn['name'] if wn else None,confirm_meta=rep[3])
    with open(SIC_S2_OUT,'a',encoding='utf-8') as f:
        f.write(json.dumps(dict(seed=seed,step=t,apply=apply,oracle_accept=faccepted,oracle_winner=fwinner['name'] if fwinner else None,
                                baseline_ranks=sic_ranks,baseline_accept=accepted,baseline_winner=win['name'] if win else None,methods=sic_s2),allow_nan=False)+'\n')
'''

def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[42,123,456]);p.add_argument('--steps',type=int,default=2400);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=False)
    import certified_screening as c
    src=inspect.getsource(c.pairwise)
    for marker,extra in [('    audit_seconds=',s0.SCREEN+SCREEN),('    if accepted:',s0.CONFIRM+CONFIRM)]:
        assert src.count(marker)==1
        src=src.replace(marker,extra+'\n'+marker)
    c.SIC_BUILD=build;c.SIC_WLOSS=wloss;c.SIC_S2_OUT=str(args.out/'s2.jsonl');c.SIC_OUTPUT=str(args.out/'s0.jsonl')
    exec(compile(src,'<sic_s2_instrumentation>','exec'),c.__dict__)
    c.ROOT=args.out/'stable_runs'
    for seed in args.seeds: c.run((seed,args.steps,True,.15))
    records=[json.loads(line) for line in Path(c.SIC_S2_OUT).read_text().splitlines()]
    summary={}
    for name in ['uniform','stratified','local_moments','giga_moments','packed_polynomial']:
        r=[v for e in records for v in (e['baseline_ranks'] if name=='uniform' else e['methods'][name]['ranks'])]
        a=[e for e in records if e['apply']]
        s=dict(events=len(records),ranks=len(r),matches=sum(v['match'] for v in r),mean_regret=float(np.mean([v['regret'] for v in r])),max_regret=max(v['regret'] for v in r),
               applicable=len(a),accept_changes=sum((e['baseline_accept'] if name=='uniform' else e['methods'][name]['accepted'])!=e['oracle_accept'] for e in a),
               winner_changes=sum((e['baseline_winner'] if name=='uniform' else e['methods'][name]['winner'])!=e['oracle_winner'] for e in records))
        for stage,B in [('screen',128),('confirm',512)]:
            s[stage+'_points']=B if name=='uniform' else float(np.mean([e['methods'][name][stage+'_meta']['points'] for e in records]))
            s[stage+'_bytes']=24*B if name=='uniform' else float(np.mean([e['methods'][name][stage+'_meta']['bytes'] for e in records]))
        summary[name]=s
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2))
    print('SIC_S2_SUMMARY',json.dumps(summary),flush=True)

if __name__=='__main__': main()

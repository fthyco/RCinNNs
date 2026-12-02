"""E11 paired timing: frozen candidate pool and final confirmation."""
import argparse,inspect,json,os,sys,time
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[1]
if not (ROOT/'code').exists():ROOT=ROOT.parent
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'code'/'src')]
import torch
from torch.nn import functional as F
import certified_screening as c
from diva.multilayer import FLOOR

def exhaustive():
    src=inspect.getsource(c.pairwise)
    a=src.index('    for w,pool in groups.items():\n        a=realization(w)');b=src.index('    screenwork=work;',a)
    src=src[:a]+'''    for w,pool in groups.items():
        for name,mu,rho in pool:
            full.rate_mu.copy_(mu);full.rate_rho.copy_(rho);q=full.laws();kl=float(sum(full.costs()))/scale
            ds=torch.stack([torch.searchsorted(v.cumsum(0),u[:,i].contiguous()).clamp_max(len(v)-1)+1 for i,v in enumerate(q)],1)
            score=float(losses(full,ds,global_weights()).mean())+kl
            mask=(ds>torch.tensor(w)).any(1);rr=max(risk(mu,rho,w),risk(bm,br,w));maxrisk=max(maxrisk,rr)
            work+=B*S*unit(globalw)
            rows.append(dict(name=name,mu=mu,rho=rho,w=w,ds=ds,mask=mask,kl=kl,low=score,score=score,index=len(rows),risk=rr))
    localwork=work;finalists=[];ranks=[];eps=1e-10
    for kind in ['single','joint']:
        cand=[r for r in rows if r['name'].startswith(kind)]
        if cand:
            best=min(cand,key=lambda r:(r['score'],r['index']))
            finalists.append((-best['score'],best['name'],best['mu'],best['rho'],best['w']));ranks.append(dict(kind=kind,selected=best['name'],resolved=len(cand),pruned_overflow=0))
'''+src[b:]
    ns=dict(c.__dict__);exec(compile(src,'<E11 exhaustive same pool>','exec'),ns);ns['AUDIT']=False;return ns['pairwise']

def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=8000);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);c.AUDIT=False;c.o.install('fused');c.g.AblationModel=c.RefModel;c.RefModel.formulation='latent';counters=c.monte_carlo_gradients.install(c.g,8,8,True);full=exhaustive();states=[];pairs=[]
    c.ROOT=a.out/'warmup';c.ROOT.mkdir();c.check()
    def proposal(m,opt,dual,x,y,seed,t,apply,mode):
        states.append(dict(step=t,mu=m.rate_mu.tolist(),sigma=(F.softplus(m.rate_rho)+FLOOR).tolist(),widths=m.widths,cuts=m.cuts_cache))
        order=[('screened',c.pairwise),('exhaustive',full)] if (t//400)%2==0 else [('exhaustive',full),('screened',c.pairwise)]
        res={};before=[p.detach().clone() for p in m.parameters()]
        for name,fn in order:
            start=time.perf_counter();r=fn(m,opt,dual,x,y,seed,t,False,mode);res[name]=dict(result=r,elapsed=time.perf_counter()-start)
        s,e=[res[k]['result'] for k in ('screened','exhaustive')]
        assert all(torch.equal(p,v) for p,v in zip(m.parameters(),before));assert [v['selected'] for v in s['ranks']]==[v['selected'] for v in e['ranks']];assert s['winner']==e['winner'];assert [v['name'] for v in s['screen']]==[v['name'] for v in e['screen']]
        pairs.append(dict(step=t,order=[k for k,_ in order],screened=res['screened']['elapsed'],exhaustive=res['exhaustive']['elapsed'],screened_rank=s['screen_seconds'],exhaustive_rank=e['screen_seconds'],screened_work=s['screen_work'],exhaustive_work=e['screen_work'],screened_proposal_work=s['proposal_work'],exhaustive_proposal_work=e['proposal_work'],rank_count=len(s['ranks']),gain_diff=max((abs(u['gain']-v['gain']) for u,v in zip(s['candidates'],e['candidates'])),default=0),screened_result=s,exhaustive_result=e));print('PAIR',t,pairs[-1]['screened'],pairs[-1]['exhaustive'],flush=True)
        (a.out/'pairs_partial.json').write_text(json.dumps(dict(states=states,pairs=pairs),indent=2))
        return c.pairwise(m,opt,dual,x,y,seed,t,apply,mode)
    c.g.proposal=proposal;c.g.ROOT=a.out;start=time.perf_counter();cpu=time.process_time();c.g.run(('SpiralHard',42,'400',a.steps,'after','no_rb',.15));elapsed=time.perf_counter()-start
    (a.out/'timing.json').write_text(json.dumps(dict(steps=a.steps,wall_with_duplicate_calls=elapsed,cpu=time.process_time()-cpu,states=states,pairs=pairs,mc_counters=counters),indent=2));(a.out/'pairs_partial.json').unlink();print('DONE',elapsed,flush=True)
if __name__=='__main__':main()

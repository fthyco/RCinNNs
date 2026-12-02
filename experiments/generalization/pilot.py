"""G1-v1 development-only pilot. Stable source unchanged; one process per cell."""
import argparse, hashlib, inspect, json, math, os, sys, time, traceback, resource
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'code'/'src')]
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_breast_cancer,load_wine,load_digits,fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,average_precision_score
from diva.data import dataset_fingerprint
from diva.multilayer import generator,FLOOR,DualConstraint
from diva.model import normal_kl
import certified_screening as c
import fixed_bayesian as fixed
from predictive_evaluation import metrics

PIN='c42ca65d3586e04faf03a45e808c56c40e09fa56'
TASKS=('BreastCancer','WineCultivarBinary','Digits9Rare','Spambase')
METHODS=('diva','bayes','mlp')
def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def data(task,split):
    if task=='BreastCancer':
        a=load_breast_cancer(); x=a.data;y=a.target==0;shape=(569,30)
    elif task=='WineCultivarBinary':
        a=load_wine();x=a.data;y=a.target==0;shape=(178,13)
    elif task=='Digits9Rare':
        a=load_digits();x=a.data;y=a.target==9;shape=(1797,64)
    elif task=='Spambase':
        from urllib.request import urlopen
        from io import BytesIO
        from zipfile import ZipFile
        source='https://archive.ics.uci.edu/static/public/94/spambase.zip'
        with urlopen(source,timeout=60) as response: payload=response.read()
        with ZipFile(BytesIO(payload)) as z:
            members=[n for n in z.namelist() if n.split('/')[-1]=='spambase.data']
            assert len(members)==1
            raw=np.loadtxt(BytesIO(z.read(members[0])),delimiter=',')
        assert raw.shape==(4601,58) and set(raw[:,-1])=={0.,1.} and int(raw[:,-1].sum())==1813
        x=raw[:,:57];y=raw[:,-1].astype(np.int64);shape=(4601,57)
    else: raise ValueError(task)
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.int64)
    assert x.shape==shape and np.isfinite(x).all() and set(y)=={0,1}
    ids=np.arange(len(y))
    dev,te=train_test_split(ids,test_size=.20,random_state=split,stratify=y)
    tr,va=train_test_split(dev,test_size=.20,random_state=split+1,stratify=y[dev])
    assert len(set(tr)|set(va)|set(te))==len(y)
    assert not (set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
    scaler=StandardScaler().fit(x[tr])
    def xy(i):return torch.from_numpy(scaler.transform(x[i])),torch.from_numpy(y[i]).double()
    train,val=xy(tr),xy(va)
    hashes={'train_sha256':dataset_fingerprint(*train),'validation_sha256':dataset_fingerprint(*val)}
    meta={'shape':list(shape),'counts':{'train':len(tr),'validation':len(va),'reserved_test':len(te)},
          'positive_counts':{'train':int(y[tr].sum()),'validation':int(y[va].sum())},
          'raw_sha256':dataset_fingerprint(torch.from_numpy(x),torch.from_numpy(y)),
          'split_indices':{'train':tr.tolist(),'validation':va.tolist(),'reserved_test':te.tolist()},
          'source':'UCI 94 original spambase.data' if task=='Spambase' else 'scikit-learn bundled data','preprocessing':'StandardScaler fit on train only','split_seed':split}
    return train,val,hashes,meta
def replace(src,old,new):
    assert src.count(old)==1,(old,src.count(old))
    return src.replace(old,new)
@torch.no_grad()
def evaluate(m,xy,seed,method,samples=128):
    x,y=xy
    if method=='mlp':
        z=m(x).squeeze(-1);p=z.sigmoid();cond=float(F.binary_cross_entropy_with_logits(z,y))
    else:
        ds=m.sample(m.laws(),samples,seed+13859) if method=='diva' else torch.tensor(m.widths).expand(samples,-1)
        p=torch.zeros_like(y);cond=0.
        for i in range(0,samples,32):
            k=min(32,samples-i);w=m.draws(seed+i,k)
            for j in range(0,len(y),256):
                xx,yy=x[j:j+256],y[j:j+256]
                z=m.logits(xx,ds[i:i+k],w)
                p[j:j+len(yy)]+=z.sigmoid().sum(0)/samples
                cond+=float(F.binary_cross_entropy_with_logits(z,yy.expand_as(z),reduction='sum'))/(samples*len(y))
    r=metrics(p,y,cond)
    r.update(auroc=float(roc_auc_score(y.numpy(),p.numpy())),average_precision=float(average_precision_score(y.numpy(),p.numpy())))
    return r
def run_adaptive(a,tr,va,h):
    c.AUDIT=True;c.o.install('fused');c.g.AblationModel=c.RefModel;c.RefModel.formulation='latent';c.g.proposal=c.pairwise;c.g.ROOT=a.out
    src=replace(inspect.getsource(c.g.run),'m=AblationModel(seed,2,96);','m=AblationModel(seed,2,96,input_dim=x.shape[1]);')
    exec(compile(src,'<G1 input adapter>','exec'),c.g.__dict__)
    src=replace(inspect.getsource(c.monte_carlo_gradients.install),'(2 if binary else m.input_dim)','m.input_dim')
    exec(compile(src,'<G1 work adapter>','exec'),c.monte_carlo_gradients.__dict__)
    c.g.g3.data=lambda task,seed:(tr,va,None,dict(h))
    c.g.g3.evaluate=lambda m,xy,seed,method,samples=128:evaluate(m,xy,seed,'diva',samples)
    counters=c.monte_carlo_gradients.install(c.g,8,8,True)
    c.g.run((a.task,a.seed,'400',a.steps,'after','no_rb',a.epsilon))
    raw=a.out/f'{a.task}_{a.seed}_no_rb_{a.steps}.json'
    r=json.loads(raw.read_text());r['mc_counters']=counters;write(raw,r)
    last=r['trace'][-1];kl=last['kl']
    return dict(train=r['train'],validation=last['validation'],joint_kl=sum(kl),structural_kl=kl[0],parameter_kl=sum(kl[1:]),expected_connections=last['expected_connections'],physical_connections=last['physical_connections'],widths=last['widths'],expected_widths=last['expected_widths'],work_proxy=r['work'],proposal_work=r['proposal_work'],boundary_checks=r['step_checks'],boundary_violations=r['step_violations'],max_risk=r['max_risk'],accepted_proposals=sum(p['accepted'] for p in r['proposals']),raw=raw.name)
def run_fixed(a,tr,va,h):
    x,y=tr;n=len(y);d=x.shape[1];w=a.width;connections=d*w+2*w*w+w
    torch.manual_seed(a.seed)
    if a.method=='bayes':
        m=fixed.Model(a.seed,w,w,input_dim=d)
        opt=torch.optim.Adam([dict(params=m.mu,lr=.005),dict(params=m.rho,lr=.003)])
        dual=DualConstraint(target=a.epsilon);ds=torch.tensor(m.widths).expand(24,-1)
    else:
        m=nn.Sequential(nn.Linear(d,w),nn.ReLU(),nn.Linear(w,w),nn.ReLU(),nn.Linear(w,w),nn.ReLU(),nn.Linear(w,1)).double()
        opt=torch.optim.Adam(m.parameters(),lr=.003);dual=None
    trace=[];work=0
    def cost():return sum(normal_kl(p,F.softplus(r)+FLOOR).sum() for p,r in zip(m.mu,m.rho))
    for t in range(1,a.steps+1):
        ids=torch.randperm(n,generator=generator(a.seed+300000+t))[:32];opt.zero_grad(set_to_none=True)
        if dual:
            z=m.logits(x[ids],ds,m.draws(8000000+a.seed+t,24));loss=F.binary_cross_entropy_with_logits(z,y[ids].expand_as(z));obj=dual.multiplier*n*loss+cost();work+=len(ids)*24*connections
        else:
            loss=F.binary_cross_entropy_with_logits(m(x[ids]).squeeze(-1),y[ids]);obj=loss;work+=len(ids)*connections
        obj.backward();opt.step()
        if dual:dual.observe_train_nll(float(loss.detach()))
        if t%400==0 or t==a.steps:
            trace.append(dict(step=t,validation=evaluate(m,va,919191+a.seed,a.method),work=work,parameter_kl=float(cost().detach()) if dual else None))
    kl=float(cost().detach()) if dual else None
    train=evaluate(m,tr,555+a.seed,a.method)
    raw=a.out/'development.json'
    write(raw,dict(trace=trace,train=train,hashes=h))
    return dict(train=train,validation=trace[-1]['validation'],joint_kl=kl,parameter_kl=kl,structural_kl=None,expected_connections=connections,physical_connections=connections,widths=[w]*3,work_proxy=work,proposal_work=None,raw=raw.name)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--task',choices=TASKS,required=True);p.add_argument('--method',choices=METHODS,required=True);p.add_argument('--seed',type=int,default=123);p.add_argument('--split',type=int,default=20261202);p.add_argument('--steps',type=int,default=8000);p.add_argument('--epsilon',type=float,default=.30);p.add_argument('--width',type=int,default=24);p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.steps<=0 or a.width<=0 or not math.isfinite(a.epsilon) or a.epsilon<=0:p.error('positive steps, width and epsilon required')
    if a.smoke:a.steps=20
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(a.seed)
    meta=dict(protocol='G1-v1',stable_pin=PIN,task=a.task,method=a.method,seed=a.seed,split=a.split,steps=a.steps,epsilon=a.epsilon,width=a.width if a.method!='diva' else None,smoke=a.smoke,test_scored=False,torch_version=str(torch.__version__),numpy_version=np.__version__)
    started=time.perf_counter()
    try:
        tr,va,h,dm=data(a.task,a.split);write(a.out/'data_manifest.json',dict(hashes=h,**dm))
        meta.update(hashes=h)
        r=run_adaptive(a,tr,va,h) if a.method=='diva' else run_fixed(a,tr,va,h)
        meta.update(r,status='completed',train_target_met=r['train']['conditional_nll']<=a.epsilon,wall_seconds=time.perf_counter()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        write(a.out/'result.json',meta)
        print(json.dumps(meta,allow_nan=False),flush=True)
    except Exception as exc:
        write(a.out/'failure.json',dict(meta,status='failed',error=repr(exc),traceback=traceback.format_exc()))
        raise
if __name__=='__main__':main()

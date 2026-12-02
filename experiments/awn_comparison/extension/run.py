"""Tss extension: validation-only tuning, independent confirmation after lock."""
import argparse, copy, hashlib, json, math, os, sys, time, traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pilot as p
import torch
import numpy as np

TARGETS=(.15,.30,.50)
CONFIGS={
 'r10':('rcl',.10,None),'r15':('rcl',.15,None),'r30':('rcl',.30,None),'r50':('rcl',.50,None),
 'a100_relu6':('awn',100.,'relu6'),'a100_relu':('awn',100.,'relu'),
 'a100_leaky_relu':('awn',100.,'leaky_relu'),'a1_relu6':('awn',1.,'relu6')
}
def initialize_from(campaign,activation):
    for name,digest in p.SOURCES.items():
        if hashlib.sha256((campaign/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Reference source differs: {name}')
    sys.path.insert(0,str(campaign/'source'))
    path=campaign/'source/upstream_awn.py'
    src=path.read_text()
    old='activation="torch.nn.functional.relu6"'
    assert src.count(old)==1 and activation in ('relu6','relu','leaky_relu')
    src=src.replace(old,f'activation="torch.nn.functional.{activation}"')
    env={'__name__':'tss_configured_adapter','__file__':str(path)}
    exec(compile(src,str(path),'exec'),env)
    return env['initialize']

def train_rcl(splits,hashes,seed,steps,target,out,keep):
    engine=p.stable.g.g3;original_snap=engine.snap
    checkpoints=[]
    def snapshot(model,opt,method):
        state=original_snap(model,opt,method)
        if keep:checkpoints.append(copy.deepcopy(model))
        return state
    train,val,_=splits
    with patch.object(p.stable,'ROOT',out),patch.object(engine,'snap',snapshot),patch.object(engine,'data',return_value=(train,val,None,hashes)):
        p.stable.run((seed,steps,True,target))
    trace_path,=out.rglob(f'SpiralHard_{seed}_no_rb_{steps}.json')
    run=json.loads(trace_path.read_text())
    assert run['hashes']==hashes and run['predictive_constraint']==target
    rows=[dict(step=v['step'],nll=v['validation']['nll'],widths=v['widths'],connections=v['physical_connections']) for v in run['trace']]
    risk={k:run[k] for k in ('step_checks','step_violations','max_risk')}
    assert risk['step_violations']==0
    return rows,checkpoints,risk

def train_awn(splits,seed,steps,scale,activation,campaign,keep):
    initialize=initialize_from(campaign,activation)
    (x,y),val,_=splits
    model,opt,loss_fn,cfg=initialize(seed)
    assert cfg['n_observations']==len(y)
    with torch.no_grad():model.theta_prior_scale.fill_(scale)
    rows=[];checkpoints=[]
    for step in range(1,steps+1):
        idx=torch.randperm(len(y),generator=p.generator(seed+300000+step))[:32]
        opt.zero_grad(set_to_none=True)
        pred,target=loss_fn.get_predictions_and_targets(y[idx,None].long(),*model(x[idx].float()))
        loss=loss_fn.compute_metric(target,pred)
        if not torch.isfinite(loss):raise FloatingPointError(f'nonfinite AWN loss at {step}')
        loss.backward();opt.step()
        if step%400==0:
            with torch.random.fork_rng(devices=[]):
                model.qW_probs=[q.detach() for q in model.qW_probs]
                frozen=copy.deepcopy(model)
                score=p.score_awn(frozen,val)
            widths=[len(q) for q in frozen.qW_probs]
            dims=[2,*widths,2]
            rows.append(dict(step=step,nll=score['nll'],widths=widths,connections=sum(a*b for a,b in zip(dims,dims[1:]))))
            if keep:checkpoints.append(frozen)
    return rows,checkpoints,None

def select(rows,target):
    eligible=[r for r in rows if r['nll']<=target]
    return min(eligible,key=lambda r:(r['connections'],r['nll'],r['step'])) if eligible else None

def run_config(config,splits,hashes,seed,steps,campaign,out,keep):
    method,value,activation=CONFIGS[config]
    t=time.perf_counter()
    if method=='rcl':rows,models,risk=train_rcl(splits,hashes,seed,steps,value,out/'native',keep)
    else:rows,models,risk=train_awn(splits,seed,steps,value,activation,campaign,keep)
    assert [r['step'] for r in rows]==list(range(400,steps+1,400))
    for r in rows:
        assert math.isfinite(r['nll'])
        w=r['widths'];assert len(w)==3
        r['hidden_connections']=2*w[0]+w[0]*w[1]+w[1]*w[2]
        assert r['connections']==r['hidden_connections']+(1 if method=='rcl' else 2)*w[2]
    return dict(config=config,method=method,value=value,activation=activation,rows=rows,risk=risk,wall_seconds=time.perf_counter()-t),models

def score(method,model,test,seed):
    if method=='rcl':return p.stable.g.g3.evaluate(model,test,970000+seed,'DIVA-current',256)
    return p.score_awn(model,test)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--campaign',required=True,type=Path)
    a.add_argument('--out',required=True,type=Path)
    a.add_argument('--config',choices=CONFIGS)
    a.add_argument('--lock',type=Path)
    a.add_argument('--data-seed',required=True,type=int)
    a.add_argument('--model-seed',required=True,type=int)
    a.add_argument('--steps',type=int,default=8000)
    args=a.parse_args()
    assert bool(args.config)!=bool(args.lock) and args.steps in (400,8000,32000)
    args.campaign=args.campaign.resolve();args.out=args.out.resolve()
    args.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    confirm=args.lock is not None
    if confirm:assert args.steps in (8000,32000) and 14003001<=args.data_seed<=14003010 and args.model_seed==8101+args.data_seed-14003001
    elif args.steps in (8000,32000):assert (args.data_seed,args.model_seed) in ((14002001,314),(14002002,2718))
    splits=p.spiral_block(args.data_seed)
    hashes={key:p.dataset_fingerprint(*xy) for key,xy in zip(('train_sha256','validation_sha256','evaluation_sha256'),splits)}
    protocol=dict(phase='confirm' if confirm else ('smoke' if args.steps==400 else 'development'),data_seed=args.data_seed,model_seed=args.model_seed,steps=args.steps,hashes=hashes,stable_pin=p.STABLE_PIN,awn_pin=p.AWN_PIN,torch=str(torch.__version__),numpy=np.__version__)
    p.write_json(args.out/'protocol.json',protocol)
    try:
        if not confirm:
            record,_=run_config(args.config,splits,hashes,args.model_seed,args.steps,args.campaign,args.out,False)
            record.update(protocol=protocol,test_scored=False,status='completed')
            p.write_json(args.out/'development.json',record)
            print('TSS_DEVELOPMENT '+json.dumps(record,allow_nan=False),flush=True)
            return
        lock=json.loads(args.lock.read_text())
        assert lock['protocol']=='Tss-extension-v1' and lock['development_complete'] and lock['test_scored']==False and lock['ready_for_confirmation'] and lock.get('steps',8000)==args.steps
        choices=lock['choices'];configs=sorted({c for t in choices.values() for c in t.values() if c is not None})
        records={};models={}
        for config in configs:
            records[config],models[config]=run_config(config,splits,hashes,args.model_seed,args.steps,args.campaign,args.out/config,True)
        selections={}
        for target in TARGETS:
            choice=choices[str(target)]
            selections[str(target)]={}
            for method in ('rcl','awn'):
                cfg=choice[method]
                selections[str(target)][method]=dict(config=cfg,checkpoint=select(records[cfg]['rows'],target) if cfg else None)
            rc,ac=choice['rcl'],choice['awn']
            selections[str(target)]['strict']=next(x for x in p.select_pairs(records[rc]['rows'],records[ac]['rows']) if x['target']==target) if rc and ac else dict(target=target,validation_matched=False)
        p.write_json(args.out/'selection.json',dict(protocol=protocol,lock_sha256=hashlib.sha256(args.lock.read_bytes()).hexdigest(),selections=selections,records=records))
        test=splits[2];cache={}
        def scored(cfg,step):
            k=(cfg,step)
            if k not in cache:cache[k]=score(records[cfg]['method'],models[cfg][step//400-1],test,args.model_seed)
            return cache[k]
        results={}
        for target in TARGETS:
            s=selections[str(target)];result={}
            for method in ('rcl','awn'):
                v=s[method];r=v['checkpoint'];result[method]=dict(v,test=scored(v['config'],r['step']) if r else None)
            d,b=result['rcl'],result['awn']
            result['success']=bool(d['test'] and b['test'] and max(d['test']['nll'],b['test']['nll'])<=target+.015 and d['test']['nll']-b['test']['nll']<=.015 and d['checkpoint']['connections']<b['checkpoint']['connections'])
            strict=dict(s['strict'])
            if strict['validation_matched']:
                rc,ac=d['config'],b['config'];i,j=strict['diva_step'],strict['awn_step']
                ds,bs=scored(rc,i),scored(ac,j)
                strict.update(rcl_test=ds,awn_test=bs,rcl_connections=records[rc]['rows'][i//400-1]['connections'],awn_connections=records[ac]['rows'][j//400-1]['connections'],test_matched=max(abs(ds['nll']-target),abs(bs['nll']-target),abs(ds['nll']-bs['nll']))<=.015)
            result['strict']=strict;results[str(target)]=result
        endpoints={cfg:dict(checkpoint=records[cfg]['rows'][-1],test=scored(cfg,args.steps)) for cfg in configs}
        result=dict(protocol=protocol,status='completed',results=results,endpoints=endpoints)
        p.write_json(args.out/'confirmation.json',result);print('TSS_CONFIRMATION '+json.dumps(result,allow_nan=False),flush=True)
    except Exception as e:
        p.write_json(args.out/'failure.json',dict(protocol=protocol,config=args.config,error=repr(e),traceback=traceback.format_exc()))
        raise
if __name__=='__main__':main()

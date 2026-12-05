"""Paired inference latency: frozen AWN, fresh MC and cached MC RCinNNs."""
import argparse, copy, hashlib, json, math, os, platform, random, statistics, sys, time
from pathlib import Path
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'awn_comparison'/'extension'))
import run as tss
import pilot as p
import numpy as np
import torch

COUNTS=(1,8,16,32,64,256)
def make_bank(model,n,seed):
    ds=model.sample(model.laws(),n,seed+13859)
    return [(ds[i:i+32],model.draws(seed+i,min(32,n-i))) for i in range(0,n,32)]

def predict_bank(model,x,bank,n):
    x=x.double()
    pred=torch.zeros(len(x),dtype=x.dtype,device=x.device)
    for ds,w in bank:pred+=model.logits(x,ds,w).sigmoid().sum(0)/n
    return pred

def fresh(model,x,n,seed):
    return predict_bank(model,x,make_bank(model,n,seed),n)

def binary_metrics(pr,y):
    pr=pr.double().clamp(1e-12,1-1e-12)
    return dict(nll=float(torch.nn.functional.binary_cross_entropy(pr,y.double())),accuracy=float(((pr>=.5)==(y==1)).double().mean()))

def average_metrics(rows):
    return {k:statistics.mean(r[k] for r in rows) for k in rows[0]}

def quality_ok(a,b):
    return a['nll']<=b['nll']+.005 and a['accuracy']>=b['accuracy']-.01

def count_bytes(tensors):
    return sum(t.numel()*t.element_size() for t in tensors)

def time_paths(paths,x,seed,smoke):
    reps=5 if smoke else 100
    warmup=2 if smoke else 10
    order=list(paths)
    rng=random.Random(seed)
    for i in range(warmup):
        rng.shuffle(order)
        for name in order:paths[name](x,seed+10000+i)
    times={k:[] for k in paths}
    for i in range(reps):
        rng.shuffle(order)
        for name in order:
            start=time.perf_counter_ns()
            pred=paths[name](x,seed+20000+i)
            stop=time.perf_counter_ns()
            assert pred.shape==(len(x),)
            times[name].append((stop-start)/1000.)
    return {k:dict(samples_us=v,median_us=statistics.median(v),p95_us=float(np.percentile(v,95)),samples_per_second=len(x)*1e6/statistics.median(v)) for k,v in times.items()}

@torch.no_grad()
def measure(rcl,awn,rrow,arow,val,test,seed,smoke):
    # Freeze width distribution and architecture after native scoring.
    awn.eval();a=copy.deepcopy(awn)
    xv,yv=val;xt,yt=test
    xv=xv.float();xt=xt.float()
    logits=a(xv[:128])[0]
    probs=[q.detach().clone() for q in a.qW_probs]
    widths=[len(q) for q in probs]
    assert widths==arow['widths'],(widths,arow['widths'])
    def predict_awn(x,s):
        return a.dyn_model(x.float(),probs)[0].softmax(-1)[:,1]
    parity=(predict_awn(xv[:128],0)-logits.softmax(-1)[:,1]).abs().max().item()
    assert parity<=1e-6
    # Verify the native posterior predictive reduction and RNG path.
    ref=tss.p.stable.g.g3.evaluate(rcl,(xv.double(),yv),seed,'DIVA-current',256)
    ours=binary_metrics(fresh(rcl,xv,256,seed),yv)
    assert abs(ref['nll']-ours['nll'])<1e-7 and abs(ref['accuracy']-ours['accuracy'])<1e-7,(ref,ours)
    def native_metrics(x,y,n,seeds):
        return average_metrics([binary_metrics(fresh(rcl,x,n,s),y) for s in seeds])
    validation={};banks={};cache_meta={}
    for n in COUNTS:
        start=time.perf_counter_ns()
        banks[n]=make_bank(rcl,n,seed+777)
        cache_meta[n]=dict(build_us=(time.perf_counter_ns()-start)/1000,bytes=sum(count_bytes([ds,*w]) for ds,w in banks[n]))
        validation[n]=dict(fresh=native_metrics(xv,yv,n,[seed+j*7919 for j in range(3)]),cached=binary_metrics(predict_bank(rcl,xv,banks[n],n),yv))
    selected={k:next(n for n in COUNTS if quality_ok(validation[n][k],validation[256][k])) for k in ('fresh','cached')}
    # No test metrics before the inference policy choice is frozen.
    quality={}
    paths={'AWN':predict_awn}
    for k in ('fresh','cached'):
        for n in sorted({256,selected[k]}):
            name=f'{k}_MC{n}'
            if k=='fresh':
                paths[name]=lambda x,s,n=n:fresh(rcl,x,n,s)
                metric=native_metrics(xt,yt,n,[seed+900001+j*7919 for j in range(3)])
            else:
                paths[name]=lambda x,s,n=n:predict_bank(rcl,x,banks[n],n)
                metric=binary_metrics(predict_bank(rcl,xt,banks[n],n),yt)
            quality[name]=metric
    quality['AWN']=binary_metrics(predict_awn(xt,0),yt)
    gates={};matches={}
    for k,n in selected.items():
        name=f'{k}_MC{n}';d=quality[name];b=quality['AWN']
        gates[k]=quality_ok(d,quality[f'{k}_MC256'])
        matches[k]=max(abs(d['nll']-.15),abs(b['nll']-.15),abs(d['nll']-b['nll']))<=.015
    timing={}
    for batch in (1,128):
        ids=torch.randperm(len(xt),generator=p.generator(seed+batch))[:batch]
        timing[str(batch)]=time_paths(paths,xt[ids],seed+batch,smoke)
    # Guard that inference does not alter physical support.
    assert list(rcl.widths)==rrow['widths'] and [len(q) for q in a.qW_probs]==widths
    return dict(rcl_checkpoint=rrow,awn_checkpoint=arow,selected_mc=selected,validation=validation,test=quality,test_mc_quality=gates,test_nll_match=matches,timing=timing,cache=cache_meta,parity=dict(awn_max_abs=parity,rcl_reference_nll_diff=ours['nll']-ref['nll']),model_parameter_bytes=dict(rcl=count_bytes(rcl.parameters()),awn=count_bytes(a.parameters())))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--campaign',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--block',required=True,type=int);ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    assert 1<=args.block<=5
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=False)
    seed=999 if args.smoke else 8200+args.block;data_seed=14004999 if args.smoke else 14004000+args.block;steps=400 if args.smoke else 32000
    splits=p.spiral_block(data_seed);hashes={key:p.dataset_fingerprint(*xy) for key,xy in zip(('train_sha256','validation_sha256','evaluation_sha256'),splits)}
    records={};models={}
    for c in ('r15','a100_leaky_relu'):
        records[c],models[c]=tss.run_config(c,splits,hashes,seed,steps,args.campaign.resolve(),args.out/c,True)
    dr,ar=records['r15']['rows'],records['a100_leaky_relu']['rows']
    match=next(s for s in p.select_pairs(dr,ar) if s['target']==.15)
    selection=dict(terminal=dict(rcl=steps,awn=steps),strict=match)
    p.write_json(args.out/'selection.json',dict(selection=selection,records=records,hashes=hashes))
    cpu=next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'unknown') if Path('/proc/cpuinfo').exists() else platform.processor()
    result=dict(block=args.block,seed=seed,data_seed=data_seed,steps=steps,hashes=hashes,cpu=cpu,platform=platform.platform(),torch=str(torch.__version__),threads=torch.get_num_threads(),smoke=args.smoke,selection=selection,results={})
    pairs={'terminal':(steps,steps)}
    if match['validation_matched']:pairs['strict']=(match['diva_step'],match['awn_step'])
    for key,(d,a) in pairs.items():
        i=d//400-1;j=a//400-1
        result['results'][key]=measure(models['r15'][i],models['a100_leaky_relu'][j],dr[i],ar[j],splits[1],splits[2],970000+seed,args.smoke)
    p.write_json(args.out/'result.json',result)
    # Print full aggregate and preserve raw timings in artifacts.
    compact=copy.deepcopy(result)
    for v in compact['results'].values():
        for batch in v['timing'].values():
            for row in batch.values():row.pop('samples_us')
    print('INFERENCE_RESULT '+json.dumps(compact,allow_nan=False),flush=True)
if __name__=='__main__':main()

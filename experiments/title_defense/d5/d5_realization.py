"""Retrospective frozen-law allocation audit. No training or weight replay."""
import argparse, json, hashlib, zipfile
from pathlib import Path
import numpy as np
from scipy.special import ndtr, xlogy

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def clip(q,m):return np.r_[q[:m-1],q[m-1:].sum()]
def prob_union(t):return float(-np.expm1(np.log1p(-np.asarray(t)).sum()))
def conn(w,d):return float(d*w[0]+w[0]*w[1]+w[1]*w[2]+w[2])
def stats(x):
    return dict(min=float(np.min(x)),median=float(np.median(x)),max=float(np.max(x)))
def main():
    p=argparse.ArgumentParser();p.add_argument('audit',type=Path);p.add_argument('out',type=Path);p.add_argument('--artifacts',type=Path,help='Read original D1 ZIPs using the repository core-artifacts.json instead of a previous endpoint audit');a=p.parse_args()
    src=json.loads(a.audit.read_text());
    if a.artifacts is not None:
        records=[]; identities=set(); digests=[]
        for v in src['core']:
            path=a.artifacts/f"github-actions-artifact-{v['id']}.zip"
            h=sha(path);assert h==v['digest'].removeprefix('sha256:');digests.append((v['id'],h))
            with zipfile.ZipFile(path) as z:
                for n in z.namelist():
                    if not n.endswith('.json') or n.endswith('manifest.json') or n.endswith('_partial.json'):continue
                    b=z.read(n);r=json.loads(b);k=tuple(r[k] for k in ['task','seed','pathway','arm']);assert k not in identities;identities.add(k)
                    assert v['name']==f"d1-v2-records-{k[0]}-{k[1]}-{k[2]}" and r['steps']==32000
                    row={k:r[k] for k in ['task','seed','pathway','arm','status']};row.update(artifact_id=v['id'],raw_sha256=hashlib.sha256(b).hexdigest())
                    if r['status']=='complete':
                        x=r['trace'][-1];assert x['step']==32000 and r['step_violations']==r['violations']==0
                        row.update(law=r['terminal_common_cap_law'],rate_mu=x['rate_mu'],rate_sigma=x['rate_sigma'],widths=x['widths'],physical=x['physical_connections'],expected=x['expected_connections'],kl_parts=r['terminal_true_kl'],train_nll=r['train']['conditional_nll'],test_nll=r['test']['nll'])
                    records.append(row)
        assert len(digests)==120 and len(records)==600
        fingerprint=14695981039346656037
        for c in '\n'.join(f'{i}:{h}' for i,h in sorted(digests)).encode():fingerprint=((fingerprint^c)*1099511628211)&((1<<64)-1)
        assert f'{fingerprint:016x}'=='ee3121924c80cbb0'
        src={'rows':records}
    rows=[];prior_tail=ndtr(np.log(np.expm1(np.log(10)/np.arange(1,96)))+.7);prior=np.r_[1-prior_tail[0],prior_tail[:-1]-prior_tail[1:],prior_tail[-1]]
    assert len(src['rows'])==600
    for r in src['rows']:
        if r['status']!='complete':continue
        q=np.array(r['law']);mu=np.array(r['rate_mu']);sig=np.array(r['rate_sigma']);m=np.array(r['widths']);d={'Linear':2,'Parity4':4,'Teacher':16,'Sparse2':16,'Sparse8':16,'Redundant':16}[r['task']]
        assert q.shape==(3,96) and np.all(q>=0) and np.allclose(q.sum(1),1,atol=1e-8,rtol=0)
        latent=float(np.sum(.5*(sig**2+(mu+.7)**2-1-2*np.log(sig))));assert abs(latent-r['kl_parts'][0])<1e-8
        def at(c):
            laws=[clip(x,int(k)) for x,k in zip(q,c)];ps=[clip(prior,int(k)) for k in c];means=np.array([np.dot(x,np.arange(1,len(x)+1)) for x in laws]);kl=float(sum(np.sum(xlogy(x,x)-xlogy(x,y)) for x,y in zip(laws,ps)))
            risk=prob_union(ndtr((np.log(np.expm1(np.log(10)/c))-mu)/sig))
            return dict(cap=list(map(int,c)),risk=risk,physical=conn(c,d),expected=conn(means,d),width_kl=kl)
        base=at(m);assert base['risk']<=.010000000001 and base['physical']==r['physical'] and abs(base['expected']-r['expected'])<1e-7*max(1,r['expected'])
        alt=[]
        for name,c in [('plus1',np.minimum(m+1,96)),('cap96',np.full(3,96))]:
            z=at(c);tv=prob_union([x[k:].sum() if l>k else 0. for x,k,l in zip(q,m,c)])
            assert tv<=base['risk']+1e-10 and z['risk']<=base['risk']+1e-10 and z['width_kl']>=base['width_kl']-1e-9 and z['width_kl']<=latent+1e-8
            alt.append(dict(name=name,**z,joint_tv=tv,physical_ratio=z['physical']/base['physical'],expected_change=z['expected']-base['expected'],width_kl_change=z['width_kl']-base['width_kl']))
        rows.append(dict(task=r['task'],seed=r['seed'],arm=r['arm'],pathway=r['pathway'],train_feasible=r['train_nll']<=.15,test_ceiling=r['test_nll']<=.165,raw_sha256=r['raw_sha256'],artifact_id=r['artifact_id'],latent_kl=latent,base=base,alternatives=alt))
    assert len(rows)==587
    groups={}
    for name,rr in [('all',rows),('full',[r for r in rows if r['arm']=='full']),('full_feasible',[r for r in rows if r['arm']=='full' and r['train_feasible'] and r['test_ceiling']])]:
        groups[name]={'n':len(rr),'base_risk':stats([r['base']['risk'] for r in rr]),'base_physical':stats([r['base']['physical'] for r in rr]),'latent_kl':stats([r['latent_kl'] for r in rr]),'base_width_kl':stats([r['base']['width_kl'] for r in rr]),'alternatives':{}}
        for i,n in enumerate(['plus1','cap96']):
            z=[r['alternatives'][i] for r in rr];groups[name]['alternatives'][n]={k:stats([v[k] for v in z]) for k in ['joint_tv','physical_ratio','expected_change','width_kl_change','risk']};groups[name]['alternatives'][n]['strictly_larger']=sum(v['physical_ratio']>1 for v in z)
    result=dict(scope='D1 revised six-condition terminal laws; frozen latent parameters only',source_sha256=sha(a.audit),registered=600,complete=587,excluded_representation_infeasible=13,new_training=0,groups=groups,rows=rows)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(groups,indent=2));print('result SHA256',sha(a.out))
if __name__=='__main__':main()

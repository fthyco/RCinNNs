"""Recompute checkpoint KL and risk; verify data provenance without retraining."""
import json,math,csv,sys,hashlib,copy
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent;sys.path[:0]=[str(ROOT/'experiments'/'representational_complexity'),str(ROOT/'experiments'/'priority_investigations'),str(ROOT/'experiments'/'priority_investigations'/'round6')]
import corrective as c,t123_extended,quality
from reference_solver import load_model
from coordinate_identity import Model
from diva.model import normal_kl
from diva.multilayer import FLOOR
from torch.nn import functional as F
import torch

def main():
    torch.set_num_threads(1);c.c.o.install('fused');c.c.RefModel.formulation='latent';rows=[]
    manifests=sum([json.loads((ROOT/name).read_text()) for name in ('development_manifest.json','extension_manifest.json','confirm_t3_manifest.json')],[])
    for j in manifests:
        d=ROOT/'runs'/j['id'];s=json.loads((d/'summary.json').read_text()) if (d/'summary.json').exists() else None;seq=json.loads((d/'sequential_summary.json').read_text()) if (d/'sequential_summary.json').exists() else None
        if not s and not seq:continue
        configs=json.loads((d/'config.json').read_text()) if (d/'config.json').exists() else j['config'];a=SimpleNamespace(**configs)
        files=[(d/f"stage_{st['step']}_checkpoint.pt",st) for st in seq['stages']] if seq else [(d/'checkpoint.pt',None)]
        for p,st in files:
            r=dict(id=j['id'],checkpoint=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            try:
                ck=torch.load(p,weights_only=False);cfg=SimpleNamespace(**ck['config']) if 'config' in ck else a
                if st:
                    b=copy.copy(a);b.n=st['N'];h=c.make(b)[0][3];assert h==st['hashes'];assert ck.get('stage_hashes',ck['hashes'])==h
                else:
                    if j['script'].endswith('t123_extended.py'):data=t123_extended.data(a)
                    elif j['script'].endswith('quality.py'):data=quality.quality_make(a)
                    else:data=c.make(a)
                    assert ck['hashes']==data[0][3]
                if st and st.get('parameter_kl') is not None:
                    m=Model(a.seed,int(a.initial),96);m.load_state_dict(ck['model']);v=float(sum(normal_kl(mu,F.softplus(rho)+FLOOR).sum() for mu,rho in zip(m.mu,m.rho)).detach());expected=st['parameter_kl'];risk=None
                else:
                    m=load_model(ck,cfg);v=float(sum(m.costs()).detach());expected=st['joint_kl'] if st else sum(s['final']['kl']);risk=m.risk();assert risk<=.01+1e-12
                    if st:assert math.isclose(risk,st['risk'],rel_tol=1e-7,abs_tol=1e-7)
                assert math.isclose(v,expected,rel_tol=1e-7,abs_tol=1e-7),(v,expected);r.update(status='pass',kl=v,risk=risk)
            except Exception as e:r.update(status='fail',error=repr(e))
            rows.append(r)
    fields=list(dict.fromkeys(k for r in rows for k in r));out=ROOT/'reports'/'executed_checkpoint_audit.csv'
    with out.open('w',newline='') as f:w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
    print('checkpoint audit',sum(r['status']=='pass' for r in rows),'/',len(rows));print([r for r in rows if r['status']=='fail'][:10])
if __name__=='__main__':main()

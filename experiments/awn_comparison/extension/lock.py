"""Freeze configurations from all 16 development cells, without any test outcomes."""
import argparse,json,statistics
from pathlib import Path
CONFIGS={'rcl':['r10','r15','r30','r50'],'awn':['a100_relu6','a100_relu','a100_leaky_relu','a1_relu6']}
BLOCKS={14002001:314,14002002:2718}
TARGETS=(.15,.30,.50)
def read(f):return json.loads(f.read_text())
def main():
    p=argparse.ArgumentParser();p.add_argument('--artifacts',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    records={}
    for f in sorted(a.artifacts.rglob('development.json')):
        r=read(f);proto=r['protocol'];k=(proto['data_seed'],r['config'])
        assert k not in records and proto['phase']=='development' and proto['steps']==8000 and proto['model_seed']==BLOCKS[k[0]] and r['test_scored']==False and r['status']=='completed'
        assert len(r['rows'])==20
        records[k]=r
    expected={(b,c) for b in BLOCKS for cs in CONFIGS.values() for c in cs}
    assert set(records)==expected,('incomplete development',sorted(expected-set(records)))
    for b in BLOCKS:
        assert len({json.dumps(r['protocol']['hashes'],sort_keys=True) for (bb,c),r in records.items() if bb==b})==1
    choices={};tables={}
    for t in TARGETS:
        choices[str(t)]={};tables[str(t)]={}
        for method,configs in CONFIGS.items():
            scores=[]
            for c in configs:
                rows=[]
                for b in BLOCKS:
                    eligible=[r for r in records[b,c]['rows'] if r['nll']<=t]
                    if eligible:rows.append(min(eligible,key=lambda r:(r['connections'],r['nll'],r['step'])))
                scores.append(dict(config=c,feasible=len(rows),median_connections=statistics.median(r['connections'] for r in rows) if rows else None,mean_nll=statistics.mean(r['nll'] for r in rows) if rows else None,selected=rows))
            ranked=sorted(scores,key=lambda r:(-r['feasible'],r['median_connections'] if r['feasible'] else float('inf'),r['mean_nll'] if r['feasible'] else float('inf'),r['config']))
            choices[str(t)][method]=ranked[0]['config'] if ranked[0]['feasible'] else None
            tables[str(t)][method]=ranked
    ready=all(tables['0.15'][m][0]['feasible']==2 for m in CONFIGS)
    result=dict(protocol='Tss-extension-v1',development_complete=True,test_scored=False,ready_for_confirmation=ready,choices=choices,tables=tables,development_cells=len(records),blocks=list(BLOCKS))
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('TSS_LOCK '+json.dumps(result,allow_nan=False),flush=True)
if __name__=='__main__':main()

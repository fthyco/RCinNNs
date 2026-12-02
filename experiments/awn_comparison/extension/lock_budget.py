"""Lock the two preselected configurations after the one longer-budget audit."""
import argparse,json,statistics
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('--artifacts',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    blocks={14002001:314,14002002:2718};configs={'rcl':'r15','awn':'a100_leaky_relu'}
    records={}
    for f in sorted(a.artifacts.rglob('development.json')):
        r=json.loads(f.read_text());q=r['protocol'];k=(q['data_seed'],r['config'])
        assert k not in records and q['phase']=='development' and q['steps']==32000 and q['model_seed']==blocks[k[0]] and r['test_scored']==False and r['status']=='completed'
        assert len(r['rows'])==80
        records[k]=r
    assert set(records)=={(b,c) for b in blocks for c in configs.values()}
    for b in blocks:assert records[b,configs['rcl']]['protocol']['hashes']==records[b,configs['awn']]['protocol']['hashes']
    choices={};tables={}
    for t in (.15,.30,.50):
        choices[str(t)]=configs.copy();tables[str(t)]={}
        for method,c in configs.items():
            selected=[]
            for b in blocks:
                eligible=[r for r in records[b,c]['rows'] if r['nll']<=t]
                selected.append(dict(block=b,checkpoint=min(eligible,key=lambda r:(r['connections'],r['nll'],r['step'])) if eligible else None))
            rows=[r['checkpoint'] for r in selected if r['checkpoint'] is not None]
            tables[str(t)][method]=dict(config=c,feasible=len(rows),median_connections=statistics.median(r['connections'] for r in rows) if rows else None,mean_nll=statistics.mean(r['nll'] for r in rows) if rows else None,selected=selected)
    ready=all(tables['0.15'][m]['feasible']==2 for m in configs)
    result=dict(protocol='Tss-extension-v1',steps=32000,development_complete=True,test_scored=False,ready_for_confirmation=ready,choices=choices,tables=tables,development_cells=len(records),blocks=list(blocks))
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('TSS_LOCK '+json.dumps(result,allow_nan=False),flush=True)
if __name__=='__main__':main()

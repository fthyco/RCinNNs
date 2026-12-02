import json,sys,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];base=Path(sys.argv[1]);base.mkdir(exist_ok=False,parents=True)
def run(name,*args):
    subprocess.run([sys.executable,str(ROOT/'corrective.py'),'--out',str(base/name),'--steps','1200','--mc','32',*args],check=True)
    return base/name
def read(p):return json.loads((p/'corrective_42_no_rb_1200.json').read_text())
a=run('native');b=run('fixed','--scale','2048');pause=run('pause','--stop-after','800');d=run('resumed','--resume',str(pause/'checkpoint.pt'))
fields=['trace','train','state_hash','optimizer_hash','archive_hash','hashes','work','proposal_work','constraint_trace','risk_repairs','step_checks','step_violations','events','trials']
res={name:{k:read(a)[k]==read(v)[k] for k in fields} for name,v in [('N_equals_scale',b),('resume_same_horizon',d)]}
for name,v in [('N_equals_scale',b),('resume_same_horizon',d)]:
    res[name]['proposal_decisions']=[(r['step'],r['winner'],r['accepted']) for r in read(a)['proposals']]==[(r['step'],r['winner'],r['accepted']) for r in read(v)['proposals']]
    res[name]['instrumentation']=json.loads((a/'instrumentation.json').read_text())==json.loads((v/'instrumentation.json').read_text())
    res[name]['mc_counters']=json.loads((a/'summary.json').read_text())['mc_counters']==json.loads((v/'summary.json').read_text())['mc_counters']
subprocess.run([sys.executable,str(ROOT/'preflight.py'),'--out',str(base/'old_adapter'),'--steps','1200','--mc','32'],check=True)
old=json.loads((base/'old_adapter'/'oscillatory_42_no_rb_1200.json').read_text());res['instrumentation_parity']={k:read(a)[k]==old[k] for k in fields};res['instrumentation_parity']['proposal_decisions']=[(r['step'],r['winner'],r['accepted']) for r in read(a)['proposals']]==[(r['step'],r['winner'],r['accepted']) for r in old['proposals']]
(base/'parity.json').write_text(json.dumps(res,indent=2));print(res);assert all(all(r.values()) for r in res.values())

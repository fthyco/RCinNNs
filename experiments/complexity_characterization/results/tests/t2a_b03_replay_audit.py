import json, pathlib, hashlib, torch
R=pathlib.Path(__file__).resolve().parent
A=R/'t23_runs/I2_b03_m2_boundary'; B=R/'validation/t2a_b03_boundary_clean_replay'; S=next((R/'interrupted_runs').glob('I2_b03_m2_boundary_*'))
assert json.loads((S/'config.json').read_text())==json.loads((A/'config.json').read_text())
ck=torch.load(S/'checkpoint.pt',weights_only=False,map_location='cpu'); assert ck['step']==6000

def eq(a,b):
 if isinstance(a,torch.Tensor): return isinstance(b,torch.Tensor) and torch.equal(a,b)
 if isinstance(a,dict): return isinstance(b,dict) and a.keys()==b.keys() and all(eq(v,b[k]) for k,v in a.items())
 if isinstance(a,(tuple,list)): return isinstance(b,type(a)) and len(a)==len(b) and all(eq(x,y) for x,y in zip(a,b))
 return a==b
x=json.loads((A/'summary.json').read_text()); y=json.loads((B/'summary.json').read_text()); summary={k:eq(v,y[k]) for k,v in x.items() if k not in ('wall_seconds','peak_rss_kib')}
ca=torch.load(A/'checkpoint.pt',weights_only=False,map_location='cpu'); cb=torch.load(B/'checkpoint.pt',weights_only=False,map_location='cpu'); c={k:eq(v,cb[k]) for k,v in ca.items() if k in cb};
trace={f: eq(json.loads((A/f).read_text()),json.loads((B/f).read_text())) for f in ('instrumentation.json','resize_events.json','corrective_456_no_rb_8000.json')};pred=eq(torch.load(A/'predictions.pt',weights_only=False,map_location='cpu'),torch.load(B/'predictions.pt',weights_only=False,map_location='cpu'))
r=dict(incident='Concurrent scheduler resumed a still-active run at step 6000; both processes wrote into original output path. Isolated replay from retained step-6000 checkpoint used to verify results. Replay is not independent evidence and not counted twice.',summary_comparison=summary,checkpoint_comparison=c,trace_comparison=trace,predictions_equal=pred,original_wall_seconds=x['wall_seconds'],clean_replay_wall_seconds=y['wall_seconds'],wall_time_valid=False)
(R/'t2a_b03_replay_audit.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2));

"""P21.D sequential evidence acquisition, stable kernel and explicitly isolated schedule.
2000 steps per stage, one planned 8000-step horizon. Retain vs restart, original prior.
"""
import sys,inspect,hashlib,copy,json,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'representational_complexity'))
import corrective as c
from quality import validate_pin
import torch
from diva.data import dataset_fingerprint
STAGES=(128,512,2048,8192)

def main():
    p=c.parser();p.add_argument('--sequential-arm',choices=['retain','restart','optimizer_reset','controller_reset','frozen_structure','structure_reset'],required=True);a=p.parse_args();validate_pin();assert a.n==8192 and a.steps%4==0 and a.steps>=80 and a.scale in (None,2048) and a.initial=='2'; stage_steps=a.steps//4; torch.set_num_threads(1); torch.manual_seed(a.seed)
    native_initialize=c.c.g.initialize; original_make=c.make;dataset=original_make(a);full=dataset[0];stage_data={}
    for n in STAGES:
        b=copy.copy(a);b.n=n;d=original_make(b)[0];assert all(torch.equal(v,z[:n]) for v,z in zip(d[0],full[0]));assert d[3]['validation_sha256']==full[3]['validation_sha256'];stage_data[n]=d
    resume_step=torch.load(a.resume,weights_only=False)['step'] if a.resume else 0
    def setup(tr,va,hashes):
        n=STAGES[max(0,(resume_step-1)//stage_steps)];return stage_data[n][0],va,stage_data[n][3]
    transitions=[]
    def switch(L):
        t=L['t'];n=STAGES[(t-1)//stage_steps];tr=stage_data[n][0];x,y=tr;m=L['m'];opt=L['opt'];dual=L['dual'];prev=L['prev'];trial=L['trial'];release=L['release'];front=L['front'];mandatory=L['mandatory_events']
        before=dict(widths=list(m.widths),optimizer_entries=len(opt.state),dual=dict(vars(dual)),mu=m.rate_mu.detach().tolist(),rho=m.rate_rho.detach().tolist());
        if a.sequential_arm=='restart':
            m=c.c.g.AblationModel(a.seed,2,96);m.ablation=L['variant'];m.mode='scheduled';m.allocation_cap=96;c.c.g.initialize(m,'scheduled');opt=m.optimizer();dual=c.c.g.DualConstraint(target=a.epsilon);m.risk_seed=a.seed;m.risk_step=t;old=m.widths;opt=m.enforce(opt);mandatory+=int(m.widths!=old);prev=None;trial=None;release=None;front=[2]*3
        elif a.sequential_arm=='optimizer_reset':opt=m.optimizer()
        elif a.sequential_arm=='controller_reset':dual=c.c.g.DualConstraint(target=a.epsilon)
        elif a.sequential_arm=='structure_reset':
            from coordinate_identity import keys
            def weight_state(model):
                rows=[]
                for j,(mu,rho) in enumerate(zip(model.mu,model.rho)):
                    rk,rv=model.retired[j]
                    rows.append({int(k):tuple(v) for k,v in zip(torch.cat([keys(mu.shape),rk]).tolist(),torch.cat([torch.stack([mu.detach().flatten(),rho.detach().flatten()],1),rv]).tolist())})
                return rows
            def opt_state(model,optimizer):
                return [[{int(k):tuple(v) for k,v in zip(keys(param.shape).tolist(),torch.stack([val.detach().flatten() for val in optimizer.state.get(param,{}).values()],1).tolist())} if optimizer.state.get(param,{}) else {} for param in ps] for ps in (model.mu,model.rho)]
            prior_weights=weight_state(m); prior_opt=opt_state(m,opt); old_dual=dict(vars(dual)); prior_widths=tuple(m.widths)
            ref=c.c.RefModel(a.seed,2,96); native_initialize(ref,'scheduled')
            with torch.no_grad():m.rate_mu.copy_(ref.rate_mu);m.rate_rho.copy_(ref.rate_rho)
            opt.state.pop(m.rate_mu,None);opt.state.pop(m.rate_rho,None);prev=trial=release=None;front=list(m.widths);old=m.widths;opt=m.enforce(opt);mandatory+=int(m.widths!=old)
            new_weights=weight_state(m); new_opt=opt_state(m,opt)
            assert all(k in j and j[k]==v for i,j in zip(prior_weights,new_weights) for k,v in i.items()),'weight coordinate changed'
            assert all(k in j and j[k]==v for group1,group2 in zip(prior_opt,new_opt) for i,j in zip(group1,group2) for k,v in i.items()),'weight optimizer coordinate changed'
            assert vars(dual)==old_dual and m.risk()<=.01+1e-12
            assert torch.equal(m.rate_mu,ref.rate_mu) and torch.equal(m.rate_rho,ref.rate_rho)
            c.atomic_json(a.out/f'reset_audit_{t}.json',dict(step=t,old_widths=list(prior_widths),new_widths=list(m.widths),retained_weight_coordinates=sum(map(len,prior_weights)),new_weight_coordinates=sum(map(len,new_weights))-sum(map(len,prior_weights)),weight_optimizer_preserved=True,structural_optimizer_reset=True,dual_preserved=True,structural_local_state_reset=True,risk=m.risk()))
        transitions.append(dict(step=t,arm=a.sequential_arm,before=before,after=dict(widths=list(m.widths),optimizer_entries=len(opt.state),dual=dict(vars(dual)),mu=m.rate_mu.detach().tolist(),rho=m.rate_rho.detach().tolist())))
        if a.sequential_arm=='optimizer_reset':assert len(opt.state)==0 and vars(dual)==before['dual']
        if a.sequential_arm=='controller_reset':assert dual.ema is None and dual.updates==0 and len(opt.state)==before['optimizer_entries']
        return m,opt,dual,tr,x,y,n,stage_data[n][3],prev,trial,release,front,mandatory
    def stage_record(L):
        t=L['t']
        if t%stage_steps:return
        n=STAGES[(t-1)//stage_steps];m=L['m'];tr=L['tr'];assert len(tr[1])==n;ck=a.out/'checkpoint.pt';target=a.out/f'stage_{t}_checkpoint.pt';obj=torch.load(ck,weights_only=False);obj['stage_hashes']=stage_data[n][3];obj['stage_n']=n;torch.save(obj,target)
        pop,_=c.evaluate(m,full[2],dataset[1],dataset[2],a.mc,a.eval_seed);train,_=c.evaluate(m,tr,tr[1],tr[1],a.mc,a.eval_seed+500000);r=dict(step=t,N=n,scale=n if a.scale is None else a.scale,hashes=stage_data[n][3],train=train,population=pop,joint_kl=float(sum(m.costs()).detach()),risk=m.risk(),widths=m.widths,multiplier=L['dual'].multiplier,work=L['work'],proposal_work=L['pw'],status='completed_feasible' if max(train['conditional_nll'],pop['conditional_nll'])<=a.epsilon else 'predictively_infeasible');c.atomic_json(a.out/f'stage_{t}.json',r)
    def patch_loop(src):
        src=c.replace(src,"x,y=tr;n=len(y);m=AblationModel(seed,2,96);", "tr,va,hashes=SEQ_SETUP(tr,va,hashes);x,y=tr;n=len(y);m=AblationModel(seed,2,96);")
        src=c.replace(src,'  m.risk_step=t\n',f'  if t>1 and (t-1)%{stage_steps}==0:\n   m,opt,dual,tr,x,y,n,hashes,prev,trial,release,front,mandatory_events=SEQ_SWITCH(locals())\n  m.risk_step=t\n')
        if a.sequential_arm=='frozen_structure':src=c.replace(src,'if t%400==0 and t>=800 and variant!="no_search":',f'if t%400==0 and t>=800 and variant!="no_search" and t<={stage_steps}:')
        return src
    c.c.g.__dict__.update(SEQ_SETUP=setup,SEQ_SWITCH=switch)
    src=inspect.getsource(c.run);src=c.replace(src,'src=inspect.getsource(c.g.run);','src=PATCH_LOOP(inspect.getsource(c.g.run));');src=c.replace(src,'return prior_step(m,opt,dual,x,y,scale,seed,t)','return prior_step(m,opt,dual,x,y,n if a.scale is None else scale,seed,t)');src=c.replace(src,'likelihood_scale=scale,effective_scale=dual.multiplier*scale','likelihood_scale=L["n"] if a.scale is None else scale,effective_scale=dual.multiplier*(L["n"] if a.scale is None else scale)');src=c.replace(src,'if t==a.steps or t==a.stop_after or t%1000==0:',f'if t==a.steps or t==a.stop_after or t%1000==0 or t%{stage_steps}==0:');src=c.replace(src,'if t==a.stop_after:raise InterruptedError','STAGE_RECORD(L)\n        if t==a.stop_after:raise InterruptedError');c.__dict__.update(PATCH_LOOP=patch_loop,STAGE_RECORD=stage_record);exec(compile(src,'<sequential evidence diagnostic>','exec'),c.__dict__)
    if a.sequential_arm=='frozen_structure':
        def step_preserve(prior_step,m,opt,dual,x,y,n,seed,t):
            if t<=stage_steps:return prior_step(m,opt,dual,x,y,n,seed,t)
            before=[v.detach().clone() for v in (m.rate_mu,m.rate_rho)];work=prior_step(m,opt,dual,x,y,n,seed,t)
            with torch.no_grad():
                for v,b in zip((m.rate_mu,m.rate_rho),before):v.copy_(b);opt.state.pop(v,None)
            return work
        # recompile function from the original source with the earlier substitutions plus the freeze hook
        # c.run already generated above, so inject into its globals via wrapper around monte_carlo_gradients.install.
        install=c.c.monte_carlo_gradients.install
        def install_frozen(*args,**kw):
            counters=install(*args,**kw);orig=c.c.g.ablated_step
            c.c.g.ablated_step=lambda m,opt,dual,x,y,n,seed,t:step_preserve(orig,m,opt,dual,x,y,n,seed,t)
            return counters
        c.c.monte_carlo_gradients.install=install_frozen
    c.run(a)
    c.atomic_json(a.out/'transitions.json',transitions)
    if a.resume:
        for t in range(stage_steps,resume_step+1,stage_steps):
            for suffix in ('.json','_checkpoint.pt'):
                old=a.resume.parent/f'stage_{t}{suffix}';new=a.out/f'stage_{t}{suffix}'
                if not new.exists():shutil.copy2(old,new)
    if not (a.out/'summary.json').exists():return
    stages=[json.loads((a.out/f'stage_{t}.json').read_text()) for t in range(stage_steps,a.steps+1,stage_steps)];c.atomic_json(a.out/'sequential_summary.json',dict(arm=a.sequential_arm,stages=stages,warning='stage checkpoints retain full source hash and actual stage fingerprint; resume requires original matching configuration and prior stage artifacts; restart retains global step RNG and cumulative work'))
if __name__=='__main__':main()

"""Verify stable source, risk-repair cases, screening and optional 8000-step parity."""
import argparse, hashlib, json, math, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent

def require(ok, message):
    if not ok:
        raise AssertionError(message)

def blob(path):
    b = path.read_bytes()
    return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--screen', type=Path)
    p.add_argument('--result', type=Path)
    p.add_argument('--strict-bits', action='store_true')
    args = p.parse_args()
    manifest = json.loads((ROOT/'source_manifest.json').read_text())
    actual = {str(f.relative_to(ROOT/'code')):blob(f) for f in sorted((ROOT/'code').rglob('*.py'))}
    require(actual == manifest, 'source manifest mismatch')
    print('SOURCE PASS', len(actual))
    sys.path.insert(0,str(ROOT/'code'))
    from risk_repair import repair
    cuts = [math.log(math.expm1(-math.log(.1)/w)) for w in range(1,97)]
    mu = [-3.0086137070510097,-.5268808284755515,-.5268808284755515]
    sigma = [.3]*3
    r = repair(mu,sigma,cuts,(96,10,10))
    require(r.status=='repaired' and r.risk<=.01+1e-12 and all(a>=b for a,b in zip(r.widths,(96,10,10))), 'repair case failed')
    require(repair(mu,sigma,cuts,r.widths).status=='unchanged','unchanged case failed')
    require(repair([-20.]*3,sigma,cuts,(96,96,96)).status=='infeasible','infeasible case failed')
    print('RISK PASS 3/3')
    if args.screen:
        s=json.loads(args.screen.read_text())
        require(s['max_screen_risk']<=.01+1e-12 and len(s['ranks'])>0 and all(r['exact_name'] and r['regret']==0 for r in s['ranks']),'screen audit failed')
        print('SCREEN PASS',len(s['ranks']))
    if args.result:
        ref=json.loads((ROOT/'reference.json').read_text())
        r=json.loads(args.result.read_text())
        require(r['seed']==ref['seed'] and r['steps']==ref['steps'] and r['predictive_constraint']==ref['epsilon'],'wrong parity protocol')
        mismatches=[k for k,v in ref['field_sha256'].items() if digest(r[k])!=v]
        print('HISTORICAL BITWISE',len(ref['field_sha256'])-len(mismatches),'/',len(ref['field_sha256']), 'mismatches:',mismatches)
        if args.strict_bits:
            require(not mismatches,'bitwise parity mismatches: '+str(mismatches))
        require(not set(mismatches).intersection({'hashes','work','proposal_work','mc_counters'}),'exact invariant mismatch')
        close=lambda a,b: math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-7)
        trace=[[x['step'],x['validation']['nll'],x['validation']['accuracy'],x['widths'],sum(x['kl']),x['expected_connections'],x['physical_connections']] for x in r['trace']]
        require(len(trace)==len(ref['trace_summary']),'wrong trace length')
        for actual,expected in zip(trace,ref['trace_summary']):
            require(all(actual[i]==expected[i] for i in (0,2,3,6)) and all(close(actual[i],expected[i]) for i in (1,4,5)), 'checkpoint mismatch: '+str(actual[0]))
        require(r['train'].keys()==ref['train'].keys() and all(close(r['train'][k],v) for k,v in ref['train'].items()),'train metric mismatch')
        require([[x['step'],x['winner'],x['accepted']] for x in r['proposals']]==ref['proposal_decisions'],'proposal decision mismatch')
        ranks=[a for p in r['proposals'] for a in p['ranks']]
        require(r['step_violations']==0 and r['violations']==0 and r['max_risk']<=.01+1e-12 and len(ranks)>0 and all(a['exact_name'] and a['regret']==0 for a in ranks),'runtime audit failed')
        require(r['train']['conditional_nll']<=ref['epsilon'],'predictive constraint not met')
        print('NUMERICAL PARITY PASS',len(trace),'CHECKPOINTS; RISK CHECKS',r['step_checks'],'RANKS',len(ranks))

if __name__ == '__main__':
    main()

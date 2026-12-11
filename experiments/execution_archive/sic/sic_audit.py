"""SIC S0/S1 audit. Stable training is unchanged; extra evaluations only."""
import argparse
import inspect
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "code" / "src")]

SCREEN = r'''
    # SIC audit: same candidate widths, full realization, exact same 24 MC draws.
    # Only the training observations change from the original sample to all data.
    oracle_rows = []
    for r in rows:
        total = 0.0
        for off in range(0, n, 256):
            xx_full = x[off:off+256]
            yy_full = y[off:off+256]
            z = full.logits(xx_full, r['ds'], global_weights())
            total += float(F.binary_cross_entropy_with_logits(z, yy_full.expand_as(z), reduction='sum'))
        oracle_rows.append(dict(name=r['name'], index=r['index'], sampled=r['reference'], full=total/(S*n)+r['kl']))
    sic_ranks = []
    for rank in ranks:
        pool = [v for v in oracle_rows if v['name'].startswith(rank['kind'])]
        chosen = next(v for v in pool if v['name']==rank['selected'])
        best_full = min(pool, key=lambda v:(v['full'],v['index']))
        sic_ranks.append(dict(kind=rank['kind'], sampled=chosen['name'], full=best_full['name'],
                              regret=max(0.,chosen['full']-best_full['full']),
                              match=chosen['name']==best_full['name']))
'''
CONFIRM = r'''
    # Conditional confirmation audit, preserving Stable's sampled finalists/support.
    cf = (x, y, c[2], c[3])
    bf, bkf, _ = ev(a, bm, br, cf)
    sic_confirm = []
    for _, name, mu, rho, _ in finalists:
        lf, kf, _ = ev(a, mu, rho, cf)
        gain = bf-lf+(bkf-kf)/scale
        sic_confirm.append(dict(name=name, gain=float(gain.mean()), se=float(gain.std()/math.sqrt(len(gain)))))
    fwinner = max(sic_confirm, key=lambda v:v['gain']) if sic_confirm else None
    faccepted = bool(apply and fwinner and base_risk<=.01+1e-12
                     and next(v for v in rs if v['name']==fwinner['name'])['evaluation_risk']<=.01+1e-12
                     and fwinner['gain']>max(.001,2*fwinner['se']))
    sic_record = dict(seed=seed, step=t, n=n, widths=list(old), candidates=oracle_rows,
                      ranks=sic_ranks, sampled_confirm=rs, full_confirm=sic_confirm,
                      sampled_winner=win['name'] if win else None, full_winner=fwinner['name'] if fwinner else None,
                      sampled_accepted=accepted, full_accepted=faccepted, apply=apply)
    with open(SIC_OUTPUT, 'a', encoding='utf-8') as sic_f:
        sic_f.write(json.dumps(sic_record, allow_nan=False)+'\n')
    print('SIC_AUDIT', json.dumps({k:v for k,v in sic_record.items() if k not in ('candidates','sampled_confirm','full_confirm')}), flush=True)
'''

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', nargs='+', type=int, default=[42,123,456])
    p.add_argument('--steps', type=int, default=2400)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    import certified_screening as c
    source = inspect.getsource(c.pairwise)
    for marker, addition in [('    audit_seconds=', SCREEN), ('    if accepted:', CONFIRM)]:
        if source.count(marker) != 1:
            raise RuntimeError('Stable implementation changed: '+marker)
        source = source.replace(marker, addition+'\n'+marker)
    c.SIC_OUTPUT = str(args.out / 'decisions.jsonl')
    exec(compile(source, '<sic_instrumentation>', 'exec'), c.__dict__)
    c.ROOT = args.out / 'stable_runs'
    for seed in args.seeds:
        c.run((seed,args.steps,True,.15))
    records = [json.loads(line) for line in Path(c.SIC_OUTPUT).read_text().splitlines()]
    ranks = [r for e in records for r in e['ranks']]
    applied = [e for e in records if e['apply']]
    summary = dict(events=len(records), ranks=len(ranks), ranking_matches=sum(r['match'] for r in ranks),
                   mean_regret=sum(r['regret'] for r in ranks)/max(1,len(ranks)),
                   max_regret=max((r['regret'] for r in ranks),default=0.),
                   confirmation_winner_changes=sum(e['sampled_winner']!=e['full_winner'] for e in records),
                   applicable_events=len(applied), confirmation_accept_changes=sum(e['sampled_accepted']!=e['full_accepted'] for e in applied))
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('SIC_SUMMARY',json.dumps(summary),flush=True)

if __name__ == '__main__':
    main()

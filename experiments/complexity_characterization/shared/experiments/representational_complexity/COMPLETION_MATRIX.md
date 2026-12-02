# Corrective T1–T5 completion matrix — development only

The requested protocol is preserved verbatim in the evidence bundle. Stable source manifest passes 73/73. Full corrective DIVA runs: 17 (15 × 8000, 2 × 16000), 152000 updates, 12 jointly feasible, 5 predictively infeasible, zero observed risk violations across 152363 checks. One independent fixed Bayesian 8000-update run failed the predictive constraint. Seven new feature smoke cases, one earlier corrective smoke and two parity suites are separately recorded. No independent data replication or statistical confirmation. Old evidence retained, not overwritten.

| Requirement | Status | Remaining |
|---|---|---|
| Stage 1 nested generators | Partial | Explicit 8192 prefixes, checkerboard, teacher, hetero implemented; teacher effective regions/units, nuisance coordinate and informativeness not complete |
| Initialization adapters | Partial | Uniform/asym and low/medium/high posterior; only selected full runs, remaining full matrix |
| Checkpoints and resume | Verified on one case | 17/17 exact fields at 800->1200 same horizon; broad failure/horizon cases and per-checkpoint manifest digest pending |
| Fixed scaling parity | Verified on one case | Actual substitution N=s=2048, 17/17 fields; different N and sequential acquisition broader audit pending |
| Independent evaluation | Partial | 1024 MC with particle SE, 4096 sensitivity m2; local hetero evaluation and cross-data CI pending |
| Source parity | Verified | 73/73 source, 15/15 instrumented vs old adapter, 3/3 risk tests |
| T1 | Partial | Full 1D levels, two 16k failures, one checkerboard, one fixed reference. More 2D/teacher/nuisance/30k/reference coverage |
| T2 | Partial | rho30 oracle05 feasible, rho30 oracle15 blocked; full symmetric/crossed/hetero/excess-matched references pending |
| T3 | Partial | Matched s=2048 N=128,2048,8192, still single seed; native grid, factorial, equal-pass/compute and informative/sequential pending |
| T4 | Partial | Uniform 2/4/8 and asymmetric (2,16,32) on m4, other posterior/asym starts smoke or registered only; equivalence pending |
| T5 | Partial | Low-task thresholds .05,.10,.15,.20,.30,.50 (some historical), one fixed reference; no independent full frontier |
| Stage 3 | Partial | m8/m16 independent 16k diagnostics completed; 30k and adequate fixed reference pending |
| Stage 4 | Not executed | Five model seeds, >=3 independent data realizations, predeclared equivalence margins and CI |
| Stage 5 | Provisional | No final positive scientific confirmation until coverage and replication complete |

The finite implemented registry (163 configurations) is not the complete requested protocol. `results/registry_status.json` records exact corrected config matches, blocked condition and unexecuted rows. It intentionally does not silently credit historical runs whose evaluation protocol differs. Raw outputs, state checkpoints, parity logs and SHA256 manifest are in the separate evidence bundle. All processes from this session ended.

Registry matches after normalization of defaults: 21 entries match executed corrective configurations, 1 blocked, 141 not executed. Entries can share a normalized configuration; these are not 21 independent runs.

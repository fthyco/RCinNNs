# T3 — continuation, partial

20 verified new full-budget arms (160,000 updates), plus 70 archived runs. Fixed restart 10/10; optimizer reset 10/10. 20/20 feasible at final stage, 20/20 all stages feasible. 80/80 stage checkpoint audits pass for included new arms. 80,190 DIVA risk checks, 0 violations.

| Block | m | Arm | NLL | Joint KL | Parameter KL | Work M | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | fixed_restart | 0.053459 | — | 244.334 | 311.296 | completed_feasible |
| 1 | 1 | optimizer_reset | 0.013657 | 80.293 | — | 243.354 | completed_feasible |
| 2 | 2 | fixed_restart | 0.080473 | — | 904.356 | 1146.880 | completed_feasible |
| 2 | 2 | optimizer_reset | 0.033379 | 168.913 | — | 653.030 | completed_feasible |
| 3 | 1 | fixed_restart | 0.050919 | — | 260.081 | 311.296 | completed_feasible |
| 3 | 1 | optimizer_reset | 0.016685 | 76.663 | — | 197.806 | completed_feasible |
| 4 | 2 | fixed_restart | 0.079790 | — | 1019.487 | 1146.880 | completed_feasible |
| 4 | 2 | optimizer_reset | 0.049110 | 239.680 | — | 683.769 | completed_feasible |
| 5 | 1 | fixed_restart | 0.046271 | — | 216.538 | 311.296 | completed_feasible |
| 5 | 1 | optimizer_reset | 0.015977 | 80.279 | — | 390.153 | completed_feasible |
| 6 | 2 | fixed_restart | 0.080821 | — | 1025.062 | 1146.880 | completed_feasible |
| 6 | 2 | optimizer_reset | 0.045067 | 240.619 | — | 901.739 | completed_feasible |
| 7 | 1 | fixed_restart | 0.051433 | — | 249.056 | 311.296 | completed_feasible |
| 7 | 1 | optimizer_reset | 0.014227 | 79.325 | — | 214.006 | completed_feasible |
| 8 | 2 | fixed_restart | 0.070886 | — | 968.051 | 1146.880 | completed_feasible |
| 8 | 2 | optimizer_reset | 0.042944 | 226.545 | — | 885.952 | completed_feasible |
| 9 | 1 | fixed_restart | 0.057942 | — | 259.407 | 311.296 | completed_feasible |
| 9 | 1 | optimizer_reset | 0.013829 | 75.497 | — | 188.390 | completed_feasible |
| 10 | 2 | fixed_restart | 0.082877 | — | 916.506 | 1146.880 | completed_feasible |
| 10 | 2 | optimizer_reset | 0.044540 | 201.158 | — | 1057.965 | completed_feasible |

| Contrast (A vs B) | Pairs | Both feasible | A lower NLL | Mean NLL A−B | Geometric work A/B | Mean same-definition joint KL difference |
| --- | --- | --- | --- | --- | --- | --- |
| fixed_warm_vs_fixed_restart | 10 | 10 | 5 | -0.012202 | 1.0000 | — |
| retain_vs_optimizer_reset | 10 | 10 | 0 | +0.011876 | 1.0291 | +26.525 |
| retain_vs_restart | 10 | 10 | 10 | -0.015165 | 0.6486 | -160.025 |
| retain_vs_fixed_warm | 10 | 10 | 7 | -0.012468 | 0.7616 | — |
| retain_vs_frozen | 10 | 10 | 7 | -0.000841 | 1.7820 | -12.836 |

New arms use original archived paired data blocks; no independent data replication. Partial cohorts are descriptive. Work proxy includes proposals where applicable; no direct KL comparison across incompatible definitions. No structural-reset or AWN execution. No evidence-quality replication.


# T3 evidence-quality and structural-information reset increment

8/80 evidence-quality runs; 10/10 structural reset runs.

| m | quality | unique | Multiplicity ESS | Occupied bins /64 | Joint KL | NLL | Final effective scale | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | representative | 2048 | 2048.00 | 64 | 82.05774 | 0.01969 | 2048.00 | completed_feasible |
| 1 | redundant | 128 | 127.95 | 58 | 81.13536 | 0.01953 | 2048.00 | completed_feasible |
| 1 | undercovered | 2048 | 2048.00 | 20 | 54.04211 | 0.11883 | 2048.00 | completed_feasible |
| 1 | informative | 2048 | 2048.00 | 18 | 108.17087 | 0.01008 | 2048.00 | completed_feasible |
| 2 | representative | 2048 | 2048.00 | 64 | 228.69739 | 0.05819 | 2048.00 | completed_feasible |
| 2 | redundant | 128 | 127.77 | 59 | 229.81487 | 0.10359 | 2048.00 | completed_feasible |
| 2 | undercovered | 2048 | 2048.00 | 24 | 172.75000 | 0.20287 | 2048.00 | predictively_infeasible |
| 2 | informative | 2048 | 2048.00 | 20 | 369.52668 | 0.02537 | 2048.00 | completed_feasible |

Coverage and empirical weighting remain inseparable without the registered sampling-weight control. Nominal N and scale fixed; effective likelihood scale recorded over training. Partial descriptive cohort.

## Structural reset

Native reset wrapper resets structural posterior and associated optimizer/local allocation state, preserves active and archived weight coordinates, weight optimizer state and dual, and enforces risk. Counterfactual preflight 30/30 archived stages valid; no immediate resize. First-stage replay is reported separately at atol 1e-12; block 8 exceeds the strict criterion (1.43e-10 max rho difference) despite matched stage NLL/work. Exact bitwise equality is not claimed; sensitivity excluding block 8 is reported. Actual intervention retains weights bitwise, with assertions at every transition. Physical width and structural local-state retention are not equivalent; this is a bundled structural-information intervention.

| block | m | reset NLL | retain NLL | reset Joint KL | retain Joint KL | reset work | retain work | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 0.02975 | 0.01848 | 75.32004 | 80.65297 | 176822016 | 222327680 | completed_feasible |
| 2 | 2 | 0.03624 | 0.05575 | 326.55858 | 235.38855 | 914623744 | 778704512 | completed_feasible |
| 3 | 1 | 0.02084 | 0.02103 | 72.41191 | 75.84075 | 162901760 | 179291648 | completed_feasible |
| 4 | 2 | 0.03752 | 0.06815 | 484.55183 | 290.63811 | 1076673792 | 783869312 | completed_feasible |
| 5 | 1 | 0.03342 | 0.02048 | 75.42217 | 89.06011 | 295847808 | 401634432 | completed_feasible |
| 6 | 2 | 0.03354 | 0.05849 | 376.45621 | 279.97996 | 1158139520 | 875431808 | completed_feasible |
| 7 | 1 | 0.02325 | 0.02326 | 79.77059 | 79.52682 | 205870976 | 196407552 | completed_feasible |
| 8 | 2 | 0.03148 | 0.05981 | 416.96565 | 290.35255 | 1381175552 | 1013132288 | completed_feasible |
| 9 | 1 | 0.01941 | 0.01993 | 69.95204 | 75.18263 | 165008512 | 204363264 | completed_feasible |
| 10 | 2 | 0.03637 | 0.06280 | 408.34640 | 237.60489 | 1683835136 | 1094146944 | completed_feasible |

Exploratory paired summary, reset minus retain: `t3_reset_summary.json`. No confirmatory p-value because analysis detailed after early outcomes.

## Existing paired sequential reanalysis

DIVA gain over restart minus fixed warm-start gain = 0.002963 NLL (exploratory 95% paired bootstrap CI -0.007033 to 0.013006). No demonstrated additional predictive benefit over ordinary warm start. Frozen structure work ratio mean .563182, frozen-minus-retain NLL .000841; 10/10 within .01 margin. 160 existing DIVA stage KL decompositions verified from checkpoints. First observed sufficient stage is 2000 updates for all six existing arms; exact crossing time not recoverable. Work proxy includes structural proposals; no FLOPs claim. AWN not executed.



# T3.A — Independent evidence quality

Identical historical section consolidated into [the canonical report](../../evidence_content/results/RESULTS.md). [Original complete snapshot](https://github.com/fthyco/RCinNNs/blob/9f7fa71812886413872044fddb299fafa56c91e1/experiments/complexity_characterization/sequential_adaptation/results/RESULTS.md).


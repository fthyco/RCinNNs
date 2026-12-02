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

80/80 primary runs audited, 20/20 supplemental weighting controls audited; 92 new full-budget runs; 550 cumulative. Stable 73/73 exact. Eight previous primary runs reused. Fixed N and nominal likelihood scale 2048, 8000 updates, epsilon .15, paired class counts and validation/population samples. All outcomes retained.

| m | Evidence | n | Joint KL | Conditional NLL | Marginal NLL | Feasible | Unique | Multiplicity ESS | Occupied bins /64 | Effective scale |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | representative | 10 | 82.0510 | 0.02471 | 0.02126 | 10 | 2048.00 | 2048.00 | 64.00 | 2048.000 |
| 1 | redundant | 10 | 81.9840 | 0.02920 | 0.02476 | 10 | 128.00 | 127.91 | 57.20 | 2048.000 |
| 1 | undercovered | 10 | 52.5860 | 0.12397 | 0.06709 | 10 | 2048.00 | 2048.00 | 18.00 | 2048.000 |
| 1 | informative | 10 | 121.9097 | 0.01151 | 0.01030 | 10 | 2048.00 | 2048.00 | 18.40 | 2048.000 |
| 2 | representative | 10 | 255.7792 | 0.06617 | 0.05573 | 10 | 2048.00 | 2048.00 | 64.00 | 2048.000 |
| 2 | redundant | 10 | 269.1136 | 0.12060 | 0.10526 | 9 | 128.00 | 127.88 | 56.40 | 22323.200 |
| 2 | undercovered | 10 | 169.8996 | 0.19973 | 0.10908 | 0 | 2048.00 | 2048.00 | 19.80 | 2048.000 |
| 2 | informative | 10 | 394.3917 | 0.07260 | 0.07148 | 9 | 2048.00 | 2048.00 | 20.80 | 22323.200 |

Complete blocks: {'1': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], '2': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}. Primary statistical results (only complete 10-block levels): [{"m": 1, "statistic": 27.47999999999999, "p": 4.669409820165777e-06, "kendall_w": 0.9159999999999997, "holm_p": 9.338819640331554e-06}, {"m": 2, "statistic": 23.519999999999982, "p": 3.1460475581458465e-05, "kendall_w": 0.7839999999999994, "holm_p": 3.1460475581458465e-05}]. Additional summaries and confidence intervals are exploratory.

Same-support weighting control: {"n_audited": 20, "n_paired": 20, "n_audit_failed": 0, "complete": true, "feasible": 19, "risk_checks": 160380, "risk_violations": 0, "effects": [{"m": 1, "metric": "joint_kl", "n": 10, "mean": 10.457870181917142, "ci95_low": 7.279719380359898, "ci95_high": 13.39056742554641}, {"m": 1, "metric": "nll", "n": 10, "mean": -0.0027928479764844473, "ci95_low": -0.009464675416417568, "ci95_high": 0.0024727383154320316}, {"m": 1, "metric": "marginal_nll", "n": 10, "mean": -0.0029205825685743006, "ci95_low": -0.009021734146594818, "ci95_high": 0.002248362220508988}, {"m": 1, "metric": "multiplicity_ess", "n": 10, "mean": -27.4172819817897, "ci95_low": -28.165958330555718, "ci95_high": -26.80542686783362}, {"m": 1, "metric": "mean_boundary_distance", "n": 10, "mean": -0.03645591112513204, "ci95_low": -0.037544283092046216, "ci95_high": -0.03545382265310258}, {"m": 1, "metric": "effective_scale", "n": 10, "mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}, {"m": 1, "metric": "physical_connections", "n": 10, "mean": 0.0, "ci95_low": -10.0, "ci95_high": 10.702499999999963}, {"m": 1, "metric": "work", "n": 10, "mean": -7241702.4, "ci95_low": -55357489.599999994, "ci95_high": 41962927.99999999}, {"m": 2, "metric": "joint_kl", "n": 10, "mean": 31.114761381186696, "ci95_low": -18.620844874481495, "ci95_high": 85.06607105892863}, {"m": 2, "metric": "nll", "n": 10, "mean": -0.00984441735041908, "ci95_low": -0.1327841937463783, "ci95_high": 0.10760710330615395}, {"m": 2, "metric": "marginal_nll", "n": 10, "mean": -0.006233997531834415, "ci95_low": -0.13370066930568705, "ci95_high": 0.11680703386025697}, {"m": 2, "metric": "multiplicity_ess", "n": 10, "mean": -26.80508835155597, "ci95_low": -27.52658992129684, "ci95_high": -26.047711179482455}, {"m": 2, "metric": "mean_boundary_distance", "n": 10, "mean": -0.017551215301848215, "ci95_low": -0.018216320595537946, "ci95_high": -0.01694645469133603}, {"m": 2, "metric": "effective_scale", "n": 10, "mean": 0.0, "ci95_low": -60825.60000000002, "ci95_high": 60825.60000000002}, {"m": 2, "metric": "physical_connections", "n": 10, "mean": 10.3, "ci95_low": -24.6, "ci95_high": 45.7}, {"m": 2, "metric": "work", "n": 10, "mean": 140450035.2, "ci95_low": -31578378.88, "ci95_high": 336436955.52}], "interpretation": "Exploratory paired weighting-only intervention at fixed 128-point support, not causal decomposition of the hard support interventions or control of adaptive likelihood multiplier."}. Hard support interventions violate positivity; no claim of causal coverage isolation. Adaptive multiplier is an endogenous response, not held fixed. Multiplicity ESS is a proxy, not statistical ESS.

Interrupted/failed: [].

See t3a_runs.csv, t3a_profile_summary.csv, t3a_paired_effects.csv, t3a_weight_audit.csv (if executed), and t3a_summary.json.


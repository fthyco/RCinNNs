# Baseline comparisons

| Contrast (A vs B) | Pairs | Both feasible | A lower NLL | Mean NLL A−B | Geometric work A/B | Mean same-definition joint KL difference |
| --- | --- | --- | --- | --- | --- | --- |
| fixed_warm_vs_fixed_restart | 10 | 10 | 5 | -0.012202 | 1.0000 | — |
| retain_vs_optimizer_reset | 10 | 10 | 0 | +0.011876 | 1.0291 | +26.525 |
| retain_vs_restart | 10 | 10 | 10 | -0.015165 | 0.6486 | -160.025 |
| retain_vs_fixed_warm | 10 | 10 | 7 | -0.012468 | 0.7616 | — |
| retain_vs_frozen | 10 | 10 | 7 | -0.000841 | 1.7820 | -12.836 |

Fixed Bayesian KL is parameter KL only; it is never subtracted from DIVA joint KL. Fixed restart uses identical architecture, prior, update budget and stage data as fixed warm. Ordinary warm-start benefit cannot be attributed to structural information. Interrupted-run total elapsed time is unavailable.


## T1.C — Fixed Bayesian reference, 16 units per hidden layer

60/60 new full-budget verified runs, 210 cumulative full-budget runs. Both task families use exactly paired train/validation/population fingerprints, 8,000 updates, N=2048, predictive threshold .15, MC8 training/MC256 population, three hidden layers. Fixed width 16 chosen prospectively without tuning. All audits recompute parameter KL from checkpoints and match dataset hashes. Structural KL is absent in fixed reference; no numerical subtraction of the two KL definitions. Stable source: 73/73 exact Git-blob SHA1 matches. AWN original repository identified at https://github.com/nec-research/Adaptive-Width-Neural-Networks ; container git fetch failed with DNS resolution and no compatible native executable was recovered from archived source; AWN not executed. No claim about AWN.

### oscillatory

10/10 complete paired blocks; fixed parameter KL strictly increasing in 10/10, fixed composite success 3/10. Prespecified trend tests in t1c_summary.json.

| m | Pairs | Fixed feasible | DIVA feasible | Fixed parameter KL | DIVA joint KL (separate definition) | Fixed NLL | DIVA NLL | Fixed work | DIVA work incl. proposals | Fixed connections | DIVA connections |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 10 | 10 | 10 | 157.70205 | 83.62652 | 0.02109 | 0.02120 | 1146880000.00000 | 292364748.80000 | 560.00000 | 44.10000 |
| 2 | 10 | 10 | 10 | 494.69831 | 294.02749 | 0.08614 | 0.06154 | 1146880000.00000 | 1229661260.80000 | 560.00000 | 183.10000 |
| 4 | 10 | 3 | 6 | 1076.35417 | 719.09587 | 0.23268 | 0.21619 | 1146880000.00000 | 4176732748.80000 | 560.00000 | 675.60000 |

### teacher

10/10 complete paired blocks; fixed parameter KL strictly increasing in 5/10, fixed composite success 4/10. Prespecified trend tests in t1c_summary.json.

| m | Pairs | Fixed feasible | DIVA feasible | Fixed parameter KL | DIVA joint KL (separate definition) | Fixed NLL | DIVA NLL | Fixed work | DIVA work incl. proposals | Fixed connections | DIVA connections |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 10 | 10 | 10 | 411.35348 | 206.61991 | 0.08677 | 0.06389 | 1146880000.00000 | 709459148.80000 | 560.00000 | 97.00000 |
| 2 | 10 | 10 | 8 | 768.17201 | 513.08420 | 0.10273 | 0.13293 | 1146880000.00000 | 2188082240.00000 | 560.00000 | 330.00000 |
| 4 | 10 | 9 | 6 | 811.73363 | 817.67360 | 0.12961 | 0.17838 | 1146880000.00000 | 3330527104.00000 | 560.00000 | 780.30000 |

Per-pair raw metrics, including conditional/marginal NLL, accuracy, wall time, work and checkpoint hashes, are in t1c_audit.csv. Means above include complete blocks only. Work is a proxy, not measured FLOPs; concurrency makes wall-clock comparisons imperfect. Fixed width is not a tuned frontier. DIVA physical connections need not imply lower total work.

| Run | Fixed NLL | DIVA NLL | Fixed feasible | DIVA feasible |
| --- | --- | --- | --- | --- |
| F_I1B_b01_m2 | 0.10360 | 0.19102 | True | False |
| F_I1_b01_m4 | 0.17868 | 0.08268 | False | True |
| F_I1B_b02_m4 | 0.11944 | 0.32663 | True | False |
| F_I1B_b03_m2 | 0.10426 | 0.31274 | True | False |
| F_I1_b03_m4 | 0.25952 | 0.09416 | False | True |
| F_I1B_b03_m4 | 0.27662 | 0.19049 | False | False |
| F_I1_b04_m4 | 0.51147 | 0.10004 | False | True |
| F_I1_b05_m4 | 0.30170 | 0.12132 | False | True |
| F_I1B_b05_m4 | 0.10439 | 0.44011 | True | False |
| F_I1_b06_m4 | 0.28906 | 0.61179 | False | False |
| F_I1_b07_m4 | 0.07127 | 0.28165 | True | False |
| F_I1_b08_m4 | 0.09422 | 0.32840 | True | False |
| F_I1_b09_m4 | 0.26475 | 0.10266 | False | True |
| F_I1B_b09_m4 | 0.11489 | 0.17536 | True | False |
| F_I1_b10_m4 | 0.26307 | 0.33374 | False | False |

T1.C is partial unless all 60 fixed runs have been audited; no broader novelty claim is justified from a single fixed width or before AWN comparison. T2 and remaining T3 experiments are outside this execution increment.


# T2 independent confirmation increment

10/100 matched-entropy DIVA runs; 3/30 estimator runs; 5/100 registered fixed-reference runs. First block only: descriptive, no claim of independent statistical confirmation. Theoretical entropy .15, actual population entropy recorded rather than assumed equal. Validation matching tolerance .01 frozen before first new training; single predictive requirement, empirical validation NLL with sample entropy subtracted. No matched-quality frontier, no population-based selection.

| m | profile | Joint KL | Population NLL | Empirical entropy | Excess NLL | Validation excess | Feasible |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | homogeneous | 112.92381 | 0.17656 | 0.15000 | 0.02656 | 0.01418 | completed_feasible |
| 1 | heterogeneous | 114.20531 | 0.17676 | 0.15190 | 0.02486 | 0.02383 | completed_feasible |
| 1 | localized | 145.94868 | 0.18818 | 0.15806 | 0.03012 | 0.03763 | completed_feasible |
| 1 | boundary | 100.94371 | 0.18968 | 0.14854 | 0.04115 | 0.03900 | completed_feasible |
| 1 | away | 319.59718 | 0.16922 | 0.15146 | 0.01775 | 0.02808 | completed_feasible |
| 2 | homogeneous | 297.39349 | 0.20924 | 0.15000 | 0.05924 | 0.04995 | predictively_infeasible |
| 2 | heterogeneous | 349.93403 | 0.18520 | 0.15190 | 0.03329 | 0.03591 | completed_feasible |
| 2 | localized | 264.41034 | 0.19551 | 0.15806 | 0.03745 | 0.04155 | completed_feasible |
| 2 | boundary | 451.07554 | 0.18690 | 0.14993 | 0.03697 | 0.03720 | completed_feasible |
| 2 | away | 319.15620 | 0.54035 | 0.15007 | 0.39027 | 0.40146 | predictively_infeasible |

8/20 within-block pairs met the validation-only tolerance; 7 also both predictively feasible. Population excess differences are not constrained by that selection.

| policy | Joint KL | NLL | epsilon | estimated flip | true flip | status |
| --- | --- | --- | --- | --- | --- | --- |
| raw | 390.55125 | 0.34034 | 0.15000 | 0.08927 | 0.1 | predictively_infeasible |
| oracle | 61.54490 | 0.39829 | 0.47508 | 0.08927 | 0.1 | completed_feasible |
| estimated | 61.28949 | 0.39830 | 0.45084 | 0.08927 | 0.1 | completed_feasible |
The estimator uses training-only two-fold nearest-neighbor disagreement and assumes homogeneous independent symmetric flips and local clean-label constancy. Raw constraint is below the theoretical entropy floor. No general autonomous uncertainty inference claim.

## Fixed Bayesian reference (width 16 each layer)

| m | profile | Parameter KL | NLL | Work | status |
| --- | --- | --- | --- | --- | --- |
| 1 | homogeneous | 176.50378 | 0.19094 | 1146880000 | completed_feasible |
| 1 | heterogeneous | 182.81075 | 0.18153 | 1146880000 | completed_feasible |
| 1 | localized | 390.00271 | 0.20488 | 1146880000 | predictively_infeasible |
| 1 | boundary | 188.95460 | 0.22053 | 1146880000 | predictively_infeasible |
| 1 | away | 526.96524 | 0.17776 | 1146880000 | completed_feasible |
Parameter KL and DIVA Joint KL are distinct definitions; compare predictive performance/work, not numerical KL subtraction. First-block reference only.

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



# T2.D — Fixed Bayesian reference

100/100 paired audited reference runs; 95 new full-budget runs; 458 cumulative. Stable 73/73 exact. Existing five fixed results reused, no completed runs rerun. Frozen 8000-update protocol, same dataset hashes, 16/16/16 widths, entropy target .15 and epsilon .20. All outcomes included. No direct comparison of incompatible KL definitions. Reference risk not applicable.

| m | Profile | n | Fixed KL | Fixed NLL | DIVA NLL | Fixed feasible | DIVA feasible |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | homogeneous | 10 | 192.89656 | 0.180565 | 0.173064 | 10 | 10 |
| 1 | heterogeneous | 10 | 159.88658 | 0.174541 | 0.171091 | 10 | 10 |
| 1 | localized | 10 | 314.16359 | 0.194348 | 0.178554 | 6 | 10 |
| 1 | boundary | 10 | 296.74801 | 0.199913 | 0.188844 | 4 | 9 |
| 1 | away | 10 | 370.48378 | 0.195240 | 0.187208 | 5 | 9 |
| 2 | homogeneous | 10 | 805.82306 | 0.186382 | 0.185238 | 6 | 9 |
| 2 | heterogeneous | 10 | 746.62356 | 0.190408 | 0.185621 | 7 | 10 |
| 2 | localized | 10 | 684.73517 | 0.187242 | 0.184996 | 9 | 9 |
| 2 | boundary | 10 | 965.91743 | 0.196412 | 0.197940 | 4 | 4 |
| 2 | away | 10 | 1182.90231 | 0.204264 | 0.236046 | 3 | 2 |

Complete blocks: {'1': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], '2': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}. Inference exploratory; Friedman/Holm for reference parameter KL only when both m levels have all 10 blocks. Within-block bootstrap treats shared data as clustered. Fixed width chosen before T1.C, no width sweep. T2.B remains partial; same-threshold validation matching does not establish predictive equivalence. AWN remains unexecuted. Interrupted/failed: [].

Statistics: [{"m": 1, "n_blocks": 10, "statistic": 33.52000000000001, "p": 9.346896737923134e-07, "kendall_w": 0.8380000000000003, "holm_p": 1.8693793475846268e-06}, {"m": 2, "n_blocks": 10, "statistic": 26.879999999999995, "p": 2.1020805627540904e-05, "kendall_w": 0.6719999999999999, "holm_p": 2.1020805627540904e-05}]

See t2d_pairs.csv, t2d_subset_summary.csv, t2d_paired_effects.csv, t2d_summary.json.


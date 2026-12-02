# Negative evidence / unresolved comparisons

- Six developmental jobs failed predictive sufficiency (not execution failures): T1 checkerboard m2/m4, 1-D teacher m2/m4, two T2 raw 10% noise conditions. Infeasible T1 KL cannot be interpreted as sufficient complexity. Full T1 m8/m16 reruns are not done.
- T3 Full Retain achieved 0/10 registered composite successes against Frozen Structure. A lower native KL is not equivalent to greater computational efficiency. Conventional fixed Bayesian warm start comparison is inconclusive after Holm correction (8/10, p=.109375).
- All 70 jobs completed, but completed is not the same as feasible. No historical failure omitted; see HISTORICAL_EVIDENCE_V6.md and the preceding audit package.
- Initial sequential resume test: all compared functional state fields matched but global RNG differed. Corrected development-only adapter seeds global RNG explicitly; 12/12 subsequent equality checks passed. This was not retroactively applied to the frozen confirmation code. Full 8k resume parity and all ablation/resume combinations remain unvalidated.
- T2 estimator is not a general aleatoric-uncertainty estimator, and the raw infeasible constraint is not a valid optimality reference. Equal theoretical entropy is not precisely equal realized sample entropy, nor matched realized predictive loss.
- Full candidate plan has 2,980 unique jobs (24 million planned updates); only 70 jobs in separate executed manifests were actually run in this turn. No AWN or broad resource-matched conclusion.


Continuation (all outcomes):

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

Incomplete arms and their partial artifacts are explicitly recorded. T1/T2 confirmation, evidence quality, structural reset and AWN not executed. No modifications to Stable.


T1 independent continuation: 30/30 new T1.A full-budget runs verified; historical results not counted. Independent full paired blocks: 10/10.

| Block | m | Status | Joint KL | Conditional NLL | Risk |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | completed_feasible | 84.489 | 0.015991 | 0.0009949693614879074 |
| 1 | 2 | completed_feasible | 284.472 | 0.057259 | 0.00263554851454717 |
| 1 | 4 | completed_feasible | 592.381 | 0.082683 | 0.0008955721034588082 |
| 2 | 1 | completed_feasible | 71.815 | 0.023312 | 4.4922272646852335e-05 |
| 2 | 2 | completed_feasible | 294.010 | 0.062055 | 0.0016151620951692092 |
| 2 | 4 | completed_feasible | 729.062 | 0.105471 | 6.028041706462872e-06 |
| 3 | 1 | completed_feasible | 84.671 | 0.024045 | 5.95402075804774e-05 |
| 3 | 2 | completed_feasible | 229.174 | 0.059275 | 9.944102750680806e-06 |
| 3 | 4 | completed_feasible | 722.807 | 0.094158 | 0.0002934370481434412 |
| 4 | 1 | completed_feasible | 79.925 | 0.019737 | 0.00015699872869967546 |
| 4 | 2 | completed_feasible | 313.430 | 0.063449 | 0.0020600283507301587 |
| 4 | 4 | completed_feasible | 756.263 | 0.100040 | 2.8067982943635883e-05 |
| 5 | 1 | completed_feasible | 83.184 | 0.022511 | 0.0019966398925068685 |
| 5 | 2 | completed_feasible | 259.954 | 0.061470 | 0.0003494436498835407 |
| 5 | 4 | completed_feasible | 922.628 | 0.121320 | 0.0037909564106465288 |
| 6 | 1 | completed_feasible | 80.601 | 0.019985 | 0.0043893888925180535 |
| 6 | 2 | completed_feasible | 295.178 | 0.039516 | 0.0006975820613178696 |
| 6 | 4 | predictively_infeasible | 212.820 | 0.611785 | 5.218048215738236e-15 |
| 7 | 1 | completed_feasible | 90.234 | 0.019382 | 0.00011663365410463644 |
| 7 | 2 | completed_feasible | 312.971 | 0.068303 | 0.00027937189379134697 |
| 7 | 4 | predictively_infeasible | 779.180 | 0.281652 | 0.0 |
| 8 | 1 | completed_feasible | 89.802 | 0.018897 | 0.001288237411212867 |
| 8 | 2 | completed_feasible | 268.104 | 0.066075 | 0.0009260249496283457 |
| 8 | 4 | predictively_infeasible | 713.535 | 0.328398 | 6.439293542825908e-15 |
| 9 | 1 | completed_feasible | 78.860 | 0.025883 | 6.237655834573363e-05 |
| 9 | 2 | completed_feasible | 305.795 | 0.069306 | 0.0036121799139592348 |
| 9 | 4 | completed_feasible | 908.035 | 0.102660 | 0.0030409944552433066 |
| 10 | 1 | completed_feasible | 92.684 | 0.022226 | 0.0020666911661785248 |
| 10 | 2 | completed_feasible | 377.187 | 0.068654 | 0.003160319470146611 |
| 10 | 4 | predictively_infeasible | 854.247 | 0.333741 | 3.58224561125553e-12 |


## T1.A follow-up

30/30 verified T1.A runs; 10/10 complete paired blocks. 6/10 complete blocks satisfy predictive feasibility and monotone KL. 9/9 prospective blocks observed; 5/9 observed prospective composite successes.

| m | Runs | Feasible | Mean joint KL (all) | Mean conditional NLL |
| --- | --- | --- | --- | --- |
| 1 | 10 | 10 | 83.627 | 0.021197 |
| 2 | 10 | 10 | 294.027 | 0.061536 |
| 4 | 10 | 6 | 719.096 | 0.216191 |

| Block | Prospective | m1 KL | m2 KL | m4 KL | All feasible | Composite success |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | False | 84.489 | 284.472 | 592.381 | True | True |
| 2 | True | 71.815 | 294.010 | 729.062 | True | True |
| 3 | True | 84.671 | 229.174 | 722.807 | True | True |
| 4 | True | 79.925 | 313.430 | 756.263 | True | True |
| 5 | True | 83.184 | 259.954 | 922.628 | True | True |
| 6 | True | 80.601 | 295.178 | 212.820 | False | False |
| 7 | True | 90.234 | 312.971 | 779.180 | False | False |
| 8 | True | 89.802 | 268.104 | 713.535 | False | False |
| 9 | True | 78.860 | 305.795 | 908.035 | True | True |
| 10 | True | 92.684 | 377.187 | 854.247 | False | False |

Risk checks: 240,570; violations: 0. Verified input pairing and independent train/validation/evaluation x on all ten planned blocks. Stable files: 73/73 SHA-1 git blob matches.

Complete prospective sample: see t1_followup_summary.json for exact binomial test and paired bootstrap analysis. Block 1 was observed before analysis freeze and excluded from prospective inference. The second functional family and compatible baselines remain unexecuted in this follow-up. Neither global optimality nor DIVA-specific novelty follows from this experiment.


## T1.B — independent 2D teacher family

30/30 verified new full-budget runs; 10/10 complete blocks, 5/10 composite successes. 240,570 representation risk checks, 0 violations. 73/73 frozen source files match. All 10 blocks observed; prespecified inference is in t1b_summary.json. 

| m | Completed | Feasible | Mean joint KL | Mean conditional NLL | Feasible mean KL |
| --- | --- | --- | --- | --- | --- |
| 1 | 10 | 10 | 206.61991 | 0.06389 | 206.61991 |
| 2 | 10 | 8 | 513.08420 | 0.13293 | 546.37380 |
| 4 | 10 | 6 | 817.67360 | 0.17838 | 895.70360 |

| Block | m1 KL | m2 KL | m4 KL | All feasible | Monotonic |
| --- | --- | --- | --- | --- | --- |
| 1 | 179.59555 | 585.58671 | 741.90188 | False | True |
| 2 | 178.91776 | 551.09089 | 428.20797 | False | False |
| 3 | 206.49507 | 174.26490 | 1290.11025 | False | False |
| 4 | 309.06453 | 464.72468 | 1115.57218 | True | True |
| 5 | 168.51479 | 545.02088 | 243.01425 | False | False |
| 6 | 209.47598 | 633.94468 | 1106.50521 | True | True |
| 7 | 217.85692 | 416.94728 | 872.76013 | True | True |
| 8 | 224.37030 | 499.76439 | 790.38165 | True | True |
| 9 | 192.96577 | 586.66621 | 841.18197 | False | True |
| 10 | 178.94240 | 672.83140 | 747.10054 | True | True |

| Run | NLL | Joint KL | Status |
| --- | --- | --- | --- |
| I1B_b01_m2 | 0.19102 | 585.58671 | predictively_infeasible |
| I1B_b02_m4 | 0.32663 | 428.20797 | predictively_infeasible |
| I1B_b03_m2 | 0.31274 | 174.26490 | predictively_infeasible |
| I1B_b03_m4 | 0.19049 | 1290.11025 | predictively_infeasible |
| I1B_b05_m4 | 0.44011 | 243.01425 | predictively_infeasible |
| I1B_b09_m4 | 0.17536 | 841.18197 | predictively_infeasible |

All levels preselected with a frozen existing generator. Total positive mass .25; region count and boundary geometry vary. No Stable changes. T1.C, T2 independent confirmation, T3 evidence-quality, structural-reset and AWN controls remain unexecuted. Full T123 campaign remains partial.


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


| id | NLL | status |
| --- | --- | --- |
| I2_b01_m2_homogeneous | 0.20924 | predictively_infeasible |
| I2_b01_m2_away | 0.54035 | predictively_infeasible |
| I2E_b01_raw | 0.34034 | predictively_infeasible |
| I3Q_b01_m2_undercovered | 0.20287 | predictively_infeasible |
| F_I2_b01_m1_localized | 0.20488 | predictively_infeasible |
| F_I2_b01_m1_boundary | 0.22053 | predictively_infeasible |



# Latest negative evidence
- I2E_b02_raw: predictively_infeasible, NLL 0.331684, epsilon 0.150000
- I2E_b03_raw: predictively_infeasible, NLL 0.328843, epsilon 0.150000
- I2E_b04_raw: predictively_infeasible, NLL 0.338899, epsilon 0.150000
- I2E_b05_raw: predictively_infeasible, NLL 0.331539, epsilon 0.150000
- I2E_b06_raw: predictively_infeasible, NLL 0.337550, epsilon 0.150000
- I2E_b07_raw: predictively_infeasible, NLL 0.332369, epsilon 0.150000
- I2E_b08_raw: predictively_infeasible, NLL 0.333697, epsilon 0.150000
- I2E_b09_raw: predictively_infeasible, NLL 0.329756, epsilon 0.150000
- I2E_b10_raw: predictively_infeasible, NLL 0.329761, epsilon 0.150000


# T2.A new negative evidence
- I2_b02_m2_boundary: predictively_infeasible, population NLL 0.203788, train NLL 0.180272
Interrupted, not evaluated: 


# T2.A new negative evidence
- I2_b03_m2_boundary: predictively_infeasible, population NLL 0.203725, train NLL 0.227409
Interrupted, not evaluated: 


# Execution incident — I2_b03_m2_boundary
Two schedulers briefly overlapped on this run and a second worker resumed from the valid step-6000 checkpoint while the original worker was still active. The final output was audited and a clean isolated replay from the retained checkpoint reproduced all predictive metrics, KL, model/optimizer tensors, RNG, counters, predictions and instrumentation exactly. Loop and training trace objects were not identical. Canonical files use the clean isolated replay; overlapping files and the step-6000 checkpoint are retained in tests. Counted once, not as independent confirmation. Wall time for this run is invalid (segment-only plus scheduling overlap); exclude it from total wall-clock comparisons. The complete work proxy and risk counts are for the single canonical trajectory; actual duplicated computation is not counted in the trajectory work proxy. No changes to Stable or the training protocol. No active workers at delivery.



# T2.A new negative evidence
- I2_b04_m2_away: predictively_infeasible, population NLL 0.208214
- I2_b05_m2_away: predictively_infeasible, population NLL 0.205714
- I2_b06_m1_away: predictively_infeasible, population NLL 0.200769
- I2_b06_m2_boundary: predictively_infeasible, population NLL 0.191206
- I2_b06_m2_away: predictively_infeasible, population NLL 0.200625
- I2_b07_m2_localized: predictively_infeasible, population NLL 0.203582
- I2_b07_m2_away: predictively_infeasible, population NLL 0.212347
- I2_b08_m1_boundary: predictively_infeasible, population NLL 0.200291
- I2_b08_m2_boundary: predictively_infeasible, population NLL 0.216893
- I2_b08_m2_away: predictively_infeasible, population NLL 0.203161
- I2_b09_m2_boundary: predictively_infeasible, population NLL 0.205120
- I2_b09_m2_away: predictively_infeasible, population NLL 0.208458
- I2_b10_m2_boundary: predictively_infeasible, population NLL 0.205725
- I2_b10_m2_away: predictively_infeasible, population NLL 0.199609
Interrupted, not evaluated: 


# T2.D reference infeasibility
- F_I2_b01_m2_homogeneous: predictively_infeasible, NLL 0.215052
- F_I2_b01_m2_away: predictively_infeasible, NLL 0.207165
- F_I2_b02_m2_homogeneous: predictively_infeasible, NLL 0.204597
- F_I2_b02_m2_boundary: predictively_infeasible, NLL 0.212520
- F_I2_b03_m1_localized: predictively_infeasible, NLL 0.192165
- F_I2_b03_m1_boundary: predictively_infeasible, NLL 0.207114
- F_I2_b03_m2_homogeneous: predictively_infeasible, NLL 0.173030
- F_I2_b03_m2_boundary: predictively_infeasible, NLL 0.206366
- F_I2_b03_m2_away: predictively_infeasible, NLL 0.212706
- F_I2_b04_m1_localized: predictively_infeasible, NLL 0.199465
- F_I2_b04_m1_boundary: predictively_infeasible, NLL 0.202756
- F_I2_b04_m1_away: predictively_infeasible, NLL 0.201841
- F_I2_b05_m1_boundary: predictively_infeasible, NLL 0.211266
- F_I2_b05_m1_away: predictively_infeasible, NLL 0.206274
- F_I2_b05_m2_heterogeneous: predictively_infeasible, NLL 0.207251
- F_I2_b05_m2_boundary: predictively_infeasible, NLL 0.204632
- F_I2_b05_m2_away: predictively_infeasible, NLL 0.206121
- F_I2_b06_m1_boundary: predictively_infeasible, NLL 0.208339
- F_I2_b06_m1_away: predictively_infeasible, NLL 0.202264
- F_I2_b06_m2_heterogeneous: predictively_infeasible, NLL 0.206028
- F_I2_b06_m2_boundary: predictively_infeasible, NLL 0.199510
- F_I2_b06_m2_away: predictively_infeasible, NLL 0.215162
- F_I2_b07_m1_localized: predictively_infeasible, NLL 0.203595
- F_I2_b07_m1_away: predictively_infeasible, NLL 0.197718
- F_I2_b07_m2_homogeneous: predictively_infeasible, NLL 0.210373
- F_I2_b07_m2_heterogeneous: predictively_infeasible, NLL 0.205787
- F_I2_b07_m2_localized: predictively_infeasible, NLL 0.213245
- F_I2_b07_m2_away: predictively_infeasible, NLL 0.207439
- F_I2_b08_m2_away: predictively_infeasible, NLL 0.205781
- F_I2_b09_m1_away: predictively_infeasible, NLL 0.206365
- F_I2_b09_m2_boundary: predictively_infeasible, NLL 0.184197
- F_I2_b10_m1_boundary: predictively_infeasible, NLL 0.194442
- F_I2_b10_m2_boundary: predictively_infeasible, NLL 0.209954
- F_I2_b10_m2_away: predictively_infeasible, NLL 0.202891
Interrupted/failed: []


# T3.A infeasibility
- I3Q_b02_m2_undercovered: predictively_infeasible, NLL 0.156654
- I3Q_b03_m2_undercovered: predictively_infeasible, NLL 0.186176
- I3Q_b04_m2_undercovered: predictively_infeasible, NLL 0.215156
- I3Q_b05_m2_undercovered: predictively_infeasible, NLL 0.211592
- I3Q_b06_m2_redundant: predictively_infeasible, NLL 0.493402
- I3Q_b06_m2_undercovered: predictively_infeasible, NLL 0.170753
- I3Q_b06_m2_informative: predictively_infeasible, NLL 0.485748
- I3Q_b07_m2_undercovered: predictively_infeasible, NLL 0.208246
- I3Q_b08_m2_undercovered: predictively_infeasible, NLL 0.222328
- I3Q_b09_m2_undercovered: predictively_infeasible, NLL 0.224418
- I3Q_b10_m2_undercovered: predictively_infeasible, NLL 0.199137
- I3Q_b01_m2_redundant_boundary_weighted: predictively_infeasible, NLL 0.484000
Interrupted/failed: []

# T2 — developmental support; incomplete

# T2 — partial development outcomes

| Run | Status | Joint KL | Parameter KL | Population conditional NLL | Work proxy |
|---|---|---:|---:|---:|---:|
| T2_raw10 | predictively_infeasible | 234.007 | — | 0.334739 | 1804056960 |
| T2_oracle10 | completed_feasible | 73.3418 | — | 0.335394 | 153644928 |
| T2_ext_raw | predictively_infeasible | 203.304 | — | 0.332432 | 1026629760 |
| T2_ext_oracle | completed_feasible | 75.4173 | — | 0.33958 | 184997376 |
| T2_ext_estimated | completed_feasible | 75.5649 | — | 0.339191 | 183630208 |
| T2_entropy_homogeneous | completed_feasible | 91.6606 | — | 0.172179 | 461207040 |
| T2_entropy_heterogeneous | completed_feasible | 84.6423 | — | 0.165414 | 289591680 |
| T2_entropy_localized | completed_feasible | 147.778 | — | 0.174297 | 560803200 |
| T2_entropy_boundary | completed_feasible | 108.102 | — | 0.192768 | 546907904 |
| T2_entropy_away | completed_feasible | 144.333 | — | 0.187677 | 517390720 |

No new T2 full-budget repetitions. The five matched theoretical-entropy conditions vary in achieved predictive NLL, so complexity differences cannot yet be attributed independently of achieved quality. Estimator evidence is limited to homogeneous symmetric noise. No matched-quality or baseline confirmation was executed.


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



# T2.C continuation — latest status

30/30 full-budget runs, 10/10 fully paired blocks. 27 new full-budget runs; 273 total. Stable 73/73 exact. 216513 new risk checks; 0 violations.

Training-only preflight over all 10 frozen datasets: flip MAE 0.005148; entropy MAE 0.011263. This is a data/estimator audit, NOT ten completed model-training blocks. Assumptions: homogeneous independent symmetric flips, locally constant clean labels, negligible boundary-crossing nearest-neighbor pairs.

| Block | Estimated flip | Raw NLL | Oracle NLL | Estimated NLL | Oracle KL | Estimated KL | Oracle feasible | Estimated feasible |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 0.089268 | 0.340339 | 0.398288 | 0.398301 | 61.5449 | 61.2895 | True | True |
| 2 | 0.104407 | 0.331684 | 0.339726 | 0.339606 | 65.5203 | 65.4811 | True | True |
| 3 | 0.094954 | 0.328843 | 0.336816 | 0.337087 | 71.9873 | 72.0101 | True | True |
| 4 | 0.097979 | 0.338899 | 0.341905 | 0.341698 | 78.1133 | 77.5919 | True | True |
| 5 | 0.097675 | 0.331539 | 0.346388 | 0.346172 | 64.3902 | 71.3069 | True | True |
| 6 | 0.103482 | 0.337550 | 0.342216 | 0.341789 | 81.1720 | 80.7285 | True | True |
| 7 | 0.096463 | 0.332369 | 0.341853 | 0.341978 | 68.7554 | 68.2982 | True | True |
| 8 | 0.099500 | 0.333697 | 0.342828 | 0.343099 | 69.4206 | 69.4571 | True | True |
| 9 | 0.105024 | 0.329756 | 0.339980 | 0.339789 | 75.2460 | 74.3214 | True | True |
| 10 | 0.114407 | 0.329761 | 0.338958 | 0.337517 | 64.9379 | 65.7103 | True | True |

Frozen paired Wilcoxon differences; bootstrap CIs descriptive and method specified after first outcomes; not equivalence tests. No general autonomous uncertainty-discrimination claim. Raw epsilon=.15 is below population entropy H(.10)=.325083, hence theoretically infeasible. Actual population predictive performance and training feasibility both recorded.

T2.A, T2.B, T2.D, T3.A and AWN remain incomplete unless separately audited; no Stable or frozen-protocol changes. Interrupted runs are explicitly marked.



# T2.A continuation — verified partial evidence

20/100 T2.A runs; 10 new full-budget runs; 283 total. Fully paired blocks: m1 [1, 2], m2 [1, 2]. Stable 73/73 exact; frozen manifest and wrapper hashes verified. 80190 new risk checks, 0 violations.

| Block | m | Profile | Joint KL | NLL | Population entropy | Excess NLL | Status |
|---|---|---|---|---|---|---|---|
| 1 | 1 | homogeneous | 112.923813 | 0.176561 | 0.150000 | 0.026561 | completed_feasible |
| 1 | 1 | heterogeneous | 114.205306 | 0.176764 | 0.151904 | 0.024860 | completed_feasible |
| 1 | 1 | localized | 145.948679 | 0.188176 | 0.158057 | 0.030119 | completed_feasible |
| 1 | 1 | boundary | 100.943706 | 0.189682 | 0.148535 | 0.041147 | completed_feasible |
| 1 | 1 | away | 319.597176 | 0.169217 | 0.151465 | 0.017752 | completed_feasible |
| 1 | 2 | homogeneous | 297.393487 | 0.209241 | 0.150000 | 0.059241 | predictively_infeasible |
| 1 | 2 | heterogeneous | 349.934028 | 0.185195 | 0.151904 | 0.033291 | completed_feasible |
| 1 | 2 | localized | 264.410342 | 0.195511 | 0.158057 | 0.037455 | completed_feasible |
| 1 | 2 | boundary | 451.075540 | 0.186899 | 0.149927 | 0.036972 | completed_feasible |
| 1 | 2 | away | 319.156202 | 0.540345 | 0.150073 | 0.390272 | predictively_infeasible |
| 2 | 1 | homogeneous | 90.709133 | 0.170716 | 0.150000 | 0.020716 | completed_feasible |
| 2 | 1 | heterogeneous | 82.142702 | 0.169582 | 0.152271 | 0.017312 | completed_feasible |
| 2 | 1 | localized | 147.204317 | 0.178713 | 0.148389 | 0.030324 | completed_feasible |
| 2 | 1 | boundary | 121.873059 | 0.180471 | 0.149707 | 0.030764 | completed_feasible |
| 2 | 1 | away | 181.503786 | 0.181923 | 0.150293 | 0.031630 | completed_feasible |
| 2 | 2 | homogeneous | 260.883906 | 0.185145 | 0.150000 | 0.035145 | completed_feasible |
| 2 | 2 | heterogeneous | 351.007729 | 0.187742 | 0.152271 | 0.035472 | completed_feasible |
| 2 | 2 | localized | 320.829154 | 0.186578 | 0.148389 | 0.038189 | completed_feasible |
| 2 | 2 | boundary | 235.556874 | 0.203788 | 0.153516 | 0.050273 | predictively_infeasible |
| 2 | 2 | away | 643.414513 | 0.191237 | 0.146484 | 0.044753 | completed_feasible |

Validation-only comparison: 14/40 available pairs are within frozen 0.01 validation excess tolerance; 11 are also jointly feasible. Population excess and KL differences are reported separately. One predictive requirement only; this is not completion of T2.B. No p-values until all ten independent blocks are completed. Interrupted run IDs: none. No completed runs were rerun. T2.D, T3.A, AWN and additional controls remain incomplete.



# T2.A continuation — verified partial evidence

30/100 T2.A runs; 10 new full-budget runs; 293 total. Fully paired blocks: m1 [1, 2, 3], m2 [1, 2, 3]. Stable 73/73 exact; frozen manifest and wrapper hashes verified. 80190 new risk checks, 0 violations.

| Block | m | Profile | Joint KL | NLL | Population entropy | Excess NLL | Status |
|---|---|---|---|---|---|---|---|
| 1 | 1 | homogeneous | 112.923813 | 0.176561 | 0.150000 | 0.026561 | completed_feasible |
| 1 | 1 | heterogeneous | 114.205306 | 0.176764 | 0.151904 | 0.024860 | completed_feasible |
| 1 | 1 | localized | 145.948679 | 0.188176 | 0.158057 | 0.030119 | completed_feasible |
| 1 | 1 | boundary | 100.943706 | 0.189682 | 0.148535 | 0.041147 | completed_feasible |
| 1 | 1 | away | 319.597176 | 0.169217 | 0.151465 | 0.017752 | completed_feasible |
| 1 | 2 | homogeneous | 297.393487 | 0.209241 | 0.150000 | 0.059241 | predictively_infeasible |
| 1 | 2 | heterogeneous | 349.934028 | 0.185195 | 0.151904 | 0.033291 | completed_feasible |
| 1 | 2 | localized | 264.410342 | 0.195511 | 0.158057 | 0.037455 | completed_feasible |
| 1 | 2 | boundary | 451.075540 | 0.186899 | 0.149927 | 0.036972 | completed_feasible |
| 1 | 2 | away | 319.156202 | 0.540345 | 0.150073 | 0.390272 | predictively_infeasible |
| 2 | 1 | homogeneous | 90.709133 | 0.170716 | 0.150000 | 0.020716 | completed_feasible |
| 2 | 1 | heterogeneous | 82.142702 | 0.169582 | 0.152271 | 0.017312 | completed_feasible |
| 2 | 1 | localized | 147.204317 | 0.178713 | 0.148389 | 0.030324 | completed_feasible |
| 2 | 1 | boundary | 121.873059 | 0.180471 | 0.149707 | 0.030764 | completed_feasible |
| 2 | 1 | away | 181.503786 | 0.181923 | 0.150293 | 0.031630 | completed_feasible |
| 2 | 2 | homogeneous | 260.883906 | 0.185145 | 0.150000 | 0.035145 | completed_feasible |
| 2 | 2 | heterogeneous | 351.007729 | 0.187742 | 0.152271 | 0.035472 | completed_feasible |
| 2 | 2 | localized | 320.829154 | 0.186578 | 0.148389 | 0.038189 | completed_feasible |
| 2 | 2 | boundary | 235.556874 | 0.203788 | 0.153516 | 0.050273 | predictively_infeasible |
| 2 | 2 | away | 643.414513 | 0.191237 | 0.146484 | 0.044753 | completed_feasible |
| 3 | 1 | homogeneous | 86.483700 | 0.173550 | 0.150000 | 0.023550 | completed_feasible |
| 3 | 1 | heterogeneous | 78.054121 | 0.168317 | 0.147729 | 0.020588 | completed_feasible |
| 3 | 1 | localized | 134.337731 | 0.169210 | 0.146631 | 0.022579 | completed_feasible |
| 3 | 1 | boundary | 87.161565 | 0.193819 | 0.148608 | 0.045210 | completed_feasible |
| 3 | 1 | away | 360.274574 | 0.177018 | 0.151392 | 0.025626 | completed_feasible |
| 3 | 2 | homogeneous | 548.407065 | 0.171859 | 0.150000 | 0.021859 | completed_feasible |
| 3 | 2 | heterogeneous | 264.000847 | 0.176088 | 0.147729 | 0.028358 | completed_feasible |
| 3 | 2 | localized | 325.103899 | 0.185437 | 0.146631 | 0.038806 | completed_feasible |
| 3 | 2 | boundary | 484.313341 | 0.203725 | 0.148828 | 0.054897 | predictively_infeasible |
| 3 | 2 | away | 506.654428 | 0.190755 | 0.151172 | 0.039583 | completed_feasible |

Validation-only comparison: 20/60 available pairs are within frozen 0.01 validation excess tolerance; 17 are also jointly feasible. Population excess and KL differences are reported separately. One predictive requirement only; this is not completion of T2.B. No p-values until all ten independent blocks are completed. Interrupted run IDs: none. No completed runs were rerun. T2.D, T3.A, AWN and additional controls remain incomplete.



# T2.A — matched-entropy independent confirmation

100/100 audited runs; 70 new full-budget runs; 363 cumulative. Stable 73/73 exact; frozen manifest and wrapper hashes verified. All feasible and infeasible runs retained. 561330 new risk checks, 0 violations. Fully paired blocks: {'1': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], '2': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}.

| m | Profile | n | Feasible | Joint KL | NLL | Entropy | Excess |
|---|---|---|---|---|---|---|---|
| 1 | homogeneous | 10 | 10 | 93.984699 | 0.173064 | 0.150000 | 0.023064 |
| 1 | heterogeneous | 10 | 10 | 83.475241 | 0.171091 | 0.150967 | 0.020124 |
| 1 | localized | 10 | 10 | 136.712235 | 0.178554 | 0.151187 | 0.027367 |
| 1 | boundary | 10 | 9 | 112.662183 | 0.188844 | 0.149736 | 0.039107 |
| 1 | away | 10 | 9 | 187.340504 | 0.187208 | 0.150264 | 0.036945 |
| 2 | homogeneous | 10 | 9 | 449.227653 | 0.185238 | 0.150000 | 0.035238 |
| 2 | heterogeneous | 10 | 10 | 336.196846 | 0.185621 | 0.150967 | 0.034654 |
| 2 | localized | 10 | 9 | 322.894644 | 0.184996 | 0.151187 | 0.033809 |
| 2 | boundary | 10 | 4 | 425.420269 | 0.197940 | 0.149626 | 0.048314 |
| 2 | away | 10 | 2 | 611.266943 | 0.236046 | 0.150374 | 0.085673 |

Primary analysis: frozen Friedman/Holm analysis completed. [{"m": 1, "n_blocks": 10, "statistic": 27.439999999999998, "p": 1.6195244848253428e-05, "kendall_w": 0.6859999999999999, "holm_p": 3.2390489696506855e-05}, {"m": 2, "n_blocks": 10, "statistic": 18.640000000000015, "p": 0.0009248155553589041, "kendall_w": 0.46600000000000036, "holm_p": 0.0009248155553589041}]. Paired bootstrap CIs are exploratory, not simultaneous. Theoretical entropy matched at 0.15; empirical sample entropy is explicitly reported. T2.B validation-only matching: 64/200 pairs within 0.01 excess tolerance, 49 also jointly feasible. This is not a complete predictive-quality-controlled comparison; only one requirement was run. Conditional and marginal NLL retained separately. No novelty claim without baselines. Interrupted: []. Resumed: ['I2_b04_m1_homogeneous', 'I2_b04_m1_heterogeneous', 'I2_b04_m1_localized', 'I2_b04_m1_boundary']. Segment wall time not used as total. No completed runs rerun. T2.D and T3.A remain incomplete.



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


# Stable integrity

Pinned c42ca65d3586e04faf03a45e808c56c40e09fa56. Original frozen source hashes remain unchanged; resume wrappers are outside Stable. 20 verified new full-budget arms (160,000 updates), plus 70 archived runs. Fixed restart 10/10; optimizer reset 10/10. 20/20 feasible at final stage, 20/20 all stages feasible. 80/80 stage checkpoint audits pass for included new arms. 80,190 DIVA risk checks, 0 violations. Fixed Bayesian has no latent structural risk. DIVA resume uses archived validated resume wrapper (short exact replay audit, not full-budget equivalence). Fixed restart resumes at a complete stage boundary and regenerates the next stage from its prescribed seed, independent of prior optimizer state. Resumed wall-clock totals are unavailable; continuation time is kept separately.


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


73/73 Stable Git blob hashes exact; frozen manifest and wrapper hashes verified. 248589 new DIVA risk checks, 0 violations.


# Latest T2.C continuation
{
  "complete_blocks": 10,
  "executed_runs": 30,
  "new_runs": 27,
  "preflight_flip_mae": 0.0051481804757654405,
  "preflight_entropy_mae": 0.011262823045760862,
  "mean_absolute_nll_difference": 0.00032810798601136116,
  "mean_absolute_kl_difference": 1.038956711648504,
  "estimator_feasible": 10,
  "oracle_feasible": 10,
  "raw_feasible": 0,
  "new_risk_checks": 216513,
  "new_risk_violations": 0,
  "cumulative_completed_runs": 273,
  "nll_difference_wilcoxon_two_sided_p": 0.431640625,
  "nll_difference_mean": -0.00019232699507225614,
  "nll_difference_median": -0.00015560177953580223,
  "nll_difference_descriptive_bootstrap_ci95": [
    -0.0005190195858788293,
    5.194516121819077e-05
  ],
  "kl_difference_wilcoxon_two_sided_p": 0.556640625,
  "kl_difference_mean": 0.5107070705926902,
  "kl_difference_median": -0.147295928486038,
  "kl_difference_descriptive_bootstrap_ci95": [
    -0.40417090196396943,
    2.030135766559478
  ],
  "statistical_status": "Frozen paired Wilcoxon differences; bootstrap CIs descriptive and method specified after first outcomes; not equivalence tests."
}
See `T2C_CONTINUATION.md` for limitations.


# T2.A latest increment
{
  "total_t2a_runs": 20,
  "new_full_runs": 10,
  "cumulative_completed": 283,
  "complete_blocks": {
    "1": [
      1,
      2
    ],
    "2": [
      1,
      2
    ]
  },
  "interrupted": [],
  "new_risk_checks": 80190,
  "new_risk_violations": 0,
  "validation_matches": 14,
  "eligible_pairs": 40,
  "matched_both_feasible": 11,
  "status": "descriptive only until all ten paired blocks per m are completed; no confirmatory inference",
  "new_feasible": 9
}
See T2A_CONTINUATION.md.


# T2.A latest increment
{
  "total_t2a_runs": 30,
  "new_full_runs": 10,
  "cumulative_completed": 293,
  "complete_blocks": {
    "1": [
      1,
      2,
      3
    ],
    "2": [
      1,
      2,
      3
    ]
  },
  "interrupted": [],
  "new_risk_checks": 80190,
  "new_risk_violations": 0,
  "validation_matches": 20,
  "eligible_pairs": 60,
  "matched_both_feasible": 17,
  "status": "descriptive only until all ten paired blocks per m are completed; no confirmatory inference",
  "new_feasible": 9
}
See T2A_B03.md.


# T2.A latest increment
{
  "total_t2a_runs": 100,
  "new_full_runs": 70,
  "cumulative_completed": 363,
  "complete_blocks": {
    "1": [
      1,
      2,
      3,
      4,
      5,
      6,
      7,
      8,
      9,
      10
    ],
    "2": [
      1,
      2,
      3,
      4,
      5,
      6,
      7,
      8,
      9,
      10
    ]
  },
  "interrupted": [],
  "resumed": [
    "I2_b04_m1_homogeneous",
    "I2_b04_m1_heterogeneous",
    "I2_b04_m1_localized",
    "I2_b04_m1_boundary"
  ],
  "failed": [],
  "new_risk_checks": 561330,
  "new_risk_violations": 0,
  "validation_matches": 64,
  "eligible_pairs": 200,
  "matched_both_feasible": 49,
  "status": "frozen Friedman/Holm analysis completed",
  "new_feasible": 56,
  "total_feasible": 82,
  "primary_statistics": [
    {
      "m": 1,
      "n_blocks": 10,
      "statistic": 27.439999999999998,
      "p": 1.6195244848253428e-05,
      "kendall_w": 0.6859999999999999,
      "holm_p": 3.2390489696506855e-05
    },
    {
      "m": 2,
      "n_blocks": 10,
      "statistic": 18.640000000000015,
      "p": 0.0009248155553589041,
      "kendall_w": 0.46600000000000036,
      "holm_p": 0.0009248155553589041
    }
  ]
}
See T2A_LATEST.md.


# T2.D increment
100/100 fixed reference runs audited. See T2D_LATEST.md; no claim of unique uncertainty sensitivity without comparative evidence.


# T3.A increment
80/80 primary and 20/20 supplemental controls audited. See T3A_LATEST.md. No inference of unique evidence-content sensitivity or isolation of hard support from weighting.

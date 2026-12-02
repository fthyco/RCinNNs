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

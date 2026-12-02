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

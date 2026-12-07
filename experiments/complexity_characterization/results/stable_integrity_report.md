# Stable integrity

Pinned c42ca65d3586e04faf03a45e808c56c40e09fa56. Original frozen source hashes remain unchanged; resume wrappers are outside Stable. 20 verified new full-budget arms (160,000 updates), plus 70 archived runs. Fixed restart 10/10; optimizer reset 10/10. 20/20 feasible at final stage, 20/20 all stages feasible. 80/80 stage checkpoint audits pass for included new arms. 80,190 DIVA risk checks, 0 violations. Fixed Bayesian has no latent structural risk. DIVA resume uses archived validated resume wrapper (short exact replay audit, not full-budget equivalence). Fixed restart resumes at a complete stage boundary and regenerates the next stage from its prescribed seed, independent of prior optimizer state. Resumed wall-clock totals are unavailable; continuation time is kept separately.


## T1.A follow-up

Identical historical section consolidated into [the canonical report](../functional_complexity/results/RESULTS.md). [Original complete snapshot](https://github.com/fthyco/RCinNNs/blob/9f7fa71812886413872044fddb299fafa56c91e1/experiments/complexity_characterization/results/stable_integrity_report.md).

## T1.B — independent 2D teacher family

Identical historical section consolidated into [the canonical report](../functional_complexity/results/RESULTS.md). [Original complete snapshot](https://github.com/fthyco/RCinNNs/blob/9f7fa71812886413872044fddb299fafa56c91e1/experiments/complexity_characterization/results/stable_integrity_report.md).

## T1.C — Fixed Bayesian reference, 16 units per hidden layer

Identical historical section consolidated into [the canonical report](../functional_complexity/results/RESULTS.md). [Original complete snapshot](https://github.com/fthyco/RCinNNs/blob/9f7fa71812886413872044fddb299fafa56c91e1/experiments/complexity_characterization/results/stable_integrity_report.md).

### oscillatory

Identical historical section consolidated into [the canonical report](../functional_complexity/results/RESULTS.md). [Original complete snapshot](https://github.com/fthyco/RCinNNs/blob/9f7fa71812886413872044fddb299fafa56c91e1/experiments/complexity_characterization/results/stable_integrity_report.md).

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

Identical historical section consolidated into [the canonical report](statistical_confirmation.md). [Original complete snapshot](https://github.com/fthyco/RCinNNs/blob/9f7fa71812886413872044fddb299fafa56c91e1/experiments/complexity_characterization/results/stable_integrity_report.md).

# T2.A latest increment

Identical historical section consolidated into [the canonical report](statistical_confirmation.md). [Original complete snapshot](https://github.com/fthyco/RCinNNs/blob/9f7fa71812886413872044fddb299fafa56c91e1/experiments/complexity_characterization/results/stable_integrity_report.md).

# T2.A latest increment

Identical historical section consolidated into [the canonical report](statistical_confirmation.md). [Original complete snapshot](https://github.com/fthyco/RCinNNs/blob/9f7fa71812886413872044fddb299fafa56c91e1/experiments/complexity_characterization/results/stable_integrity_report.md).

# T2.A latest increment

Identical historical section consolidated into [the canonical report](statistical_confirmation.md). [Original complete snapshot](https://github.com/fthyco/RCinNNs/blob/9f7fa71812886413872044fddb299fafa56c91e1/experiments/complexity_characterization/results/stable_integrity_report.md).

# T2.D increment
100/100 fixed reference runs audited. See T2D_LATEST.md; no claim of unique uncertainty sensitivity without comparative evidence.


# T3.A increment
80/80 primary and 20/20 supplemental controls audited. See T3A_LATEST.md. No inference of unique evidence-content sensitivity or isolation of hard support from weighting.

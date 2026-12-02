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

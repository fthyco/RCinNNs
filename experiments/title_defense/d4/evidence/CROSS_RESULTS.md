# D4 — crossed initialization versus training dynamics (closed)

[Workflow 47851340194](https://github.com/fthyco/RCinNNs/actions/runs/47851340194) succeeded, 12/12 jobs. 50/50 complete and meet the registered train/test ceilings, 40 new trajectories and 10 reused fixed-data D1/D2 diagonals. Ten 400-step parity replays and two crossed smoke runs excluded. Maximum diagonal first-checkpoint law error 8.88e-16. Zero recorded risk violations across 1,603,950 checks (1,283,160 new); maximum observed risk .00968013713.

| Task | I(init;A) | I(train;A) | I(init;A given train) | I(train;A given init) | init CV accuracy | train CV accuracy | init log gain | train log gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sparse2 | 0.7570 | 0.2815 | 1.0306 | 0.5552 | 37.69% | 16.89% | 0.0164 | -1.0106 |
| Sparse8 | 1.0161 | 0.3596 | 1.1097 | 0.4532 | 61.58% | 25.73% | 0.7783 | -0.7584 |

Information units nats, chance identity decoding 20%. Init factor is initial non-output-bias weight means, not initial architecture distribution. Training factor bundles later minibatches, MC/proposal and evaluation RNG; evaluation does not determine width law directly. Data fixed per task. Init MI exceeds training MI in both tasks, ratio 2.69 and 2.83; conditional comparisons agree. Init held-out log gain weakly positive in Sparse2 (three of five folds positive), more clearly positive in Sparse8 (five of five); training held-out log gain negative in both. No claim that initialization is the sole cause or that predictive information is absent.

At every one of 80 recorded checkpoints in both tasks, mean marginal layer TV across pairs differing in initial weights exceeds the corresponding mean for changing subsequent training RNG. Terminal init/train TV: Sparse2 .398078/.238704; Sparse8 .541043/.178744. Divergence already occurs at step 400, prior to proposal evaluation at 800. Minimum gap .049522 and .138055, respectively. Finite uniform crossed ensemble of five seeds per factor on two fixed synthetic datasets, Full joint only; checkpoints and pairs share endpoints and are not independent tests. No population inference or generalization to all tasks. D2 ratios are from a separate dataset/model-seed crossing and cannot be multiplied with D4 ratios. The results do not identify which specific weight coordinates or gradient components mediate the effect; initial structural posterior and allocation were not independently intervened on.

## Verification and archive

Aggregate and smoke ZIP digests verified; all 50 endpoint records and 4,000 checkpoint laws checked, shared data hashes verified, all six MI terms independently recomputed (maximum discrepancy 4.44e-16), and all 160 checkpoint contrasts matched exactly. CV estimates from verified summary, not independently recalculated. Individual new raw ZIPs not independently downloaded. Summary artifact 16075870995 contains full trajectories; manifest includes all 13 artifacts and retention dates. Committed machine-readable summary contains key fields and selected time points, not a permanent complete raw trace archive.

Decision: close D4 for the registered scope. Initial structural-law perturbation and proposal-specific interventions are separate questions; no additional training necessary unless the paper expands its claims. D5 not launched; review with author first. Stable untouched.

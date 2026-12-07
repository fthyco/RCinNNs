# D2 crossed extension — completed

[Run 47839670365](https://github.com/fthyco/RCinNNs/actions/runs/47839670365) succeeded, 42/42 jobs. 40 off-diagonal jobs, 120 new trajectories, 30 verified historical diagonal endpoints reused; 150/150 complete, all meet conditional training NLL <= .15 and test marginal NLL <= .165. No new independent diagonal replication. Zero recorded step violations across 4,811,850 checks (3,849,480 new); max risk .00977806349. Six smoke runs excluded.

## Results (nats; accuracy expected over architecture draws)

| Task | Arm | I(S;A) | I(R;A) | I(S;A|R) | I(R;A|S) | Data CV accuracy | Data log gain | Optimizer CV accuracy | Optimizer log gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sparse2 | full | 0.4867 | 1.1454 | 0.7245 | 1.3832 | 27.13% | -1.6876 | 61.24% | 0.6471 |
| Sparse2 | uniform | 0.7083 | 1.1701 | 0.9216 | 1.3834 | 24.20% | -2.0157 | 54.50% | -0.0877 |
| Sparse2 | shuffled | 0.6996 | 1.2640 | 0.8779 | 1.4423 | 27.58% | -1.7799 | 58.98% | 0.3548 |
| Sparse8 | full | 0.4192 | 1.0329 | 0.6136 | 1.2273 | 17.99% | -1.8777 | 70.22% | 0.7942 |
| Sparse8 | uniform | 0.3800 | 1.0925 | 0.7085 | 1.4210 | 16.47% | -2.1742 | 51.57% | 0.1154 |
| Sparse8 | shuffled | 0.5855 | 1.3553 | 0.6837 | 1.4536 | 20.86% | -1.7036 | 75.22% | 0.5916 |

S denotes five dataset/split identities within a task and R five optimization-seed identities. Uniform independent finite crossed ensemble. A is the sampled three-layer width vector on common cap96, not the full weight representation. R bundles initialization, minibatch/MC/proposal randomness and for shuffled coefficient permutation; no attribution to initialization alone. I(R;A)>I(S;A) in all six panels, including conditional measures; Full ratios 2.35 and 2.46. Held-out nuisance-factor decoding uses fixed smoothing, chance 20%; all six data log gains negative, optimizer identity accuracy 51.57–75.22%, positive log gain 5/6 panels. Full optimizer log gains positive on all five held-out data folds in each task. Full reduces optimizer identity MI relative to both controls in both tasks, but dataset MI is mixed (Sparse8 uniform lower than full). Mean native KL mixed (Sparse2 full slightly larger than both controls; Sparse8 full smaller), mean test marginal NLL similar. No claim that lower identity MI is intrinsically better or that data carry no predictive information. No population MI, general architecture claim or statistically independent six-panel test. Two tasks are both normalized linear targets, five seeds per factor; the design does not isolate individual sources of optimization randomness.

## Verification and scope

Aggregate ZIP SHA256 verified; 150 distinct endpoints and split-hash pairing checked, all laws normalized, six information quantities independently recomputed from the full joint law and matched exactly. Individual raw new trajectory ZIPs not independently downloaded; CV scores from verified aggregate, not independently recomputed. Raw endpoint file and full workflow summary remain in aggregate artifact 16071032936 (digest recorded), individual artifact IDs in manifest. Committed summary records key numerical fields and provenance, not all raw traces. No changes to stable or D1/D2 retrospective evidence. D2 crossed extension complete; D4 requires author review.

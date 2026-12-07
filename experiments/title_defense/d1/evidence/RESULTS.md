# D1 smoke — 2026-12-07

10/10 completed; all gradient, forward-value, coefficient, proposal-cost and completeness gates passed. Zero recorded step/risk violations. Single DoubleMoon seed 42, 1200 steps; no confirmatory trajectories.

| Pathway | Arm | Test NLL | Accuracy | Expected connections |
|---|---|---:|---:|---:|
| joint | uniform | 0.002559218803838801 | 1 | 156.55589704507526 |
| joint | full | 0.002762373541643276 | 1 | 154.71463338174533 |
| joint | size | 0.0026393008541940235 | 1 | 154.15976353290273 |
| joint | decoupled | 0.001966234029469434 | 1 | 172.8519307951793 |
| joint | shuffled | 0.002700627062460291 | 1 | 156.24975997551812 |
| gradient | uniform | 0.20513152996077696 | 0.885 | 22.8726655461364 |
| gradient | full | 0.2051500351137351 | 0.885 | 22.833823800193244 |
| gradient | size | 0.2051178818484012 | 0.885 | 22.836768384607605 |
| gradient | decoupled | 0.2056337407557955 | 0.885 | 22.283653480857062 |
| gradient | shuffled | 0.20436049303607473 | 0.884 | 23.725197143908897 |

Gradient arms are nearly indistinguishable at this budget; joint arms all reach 100% accuracy, with decoupled attaining lower NLL but more expected connections than full. No causal superiority established. Do not select confirmation thresholds from these test outcomes.

[Run](https://github.com/fthyco/RCinNNs/actions/runs/47803498621) · [Artifact](https://github.com/fthyco/RCinNNs/actions/runs/47803498621/artifacts/16053250052). Numeric summary transcribed programmatically from successful completeness-check logs; raw ZIP not independently verified or committed. Prior run 47803008790 attempt 2 failed at Python setup on Ubuntu 26.04; infrastructure only.

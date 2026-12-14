# ICML structural signal replay — 2026-12-14

Run: https://github.com/fthyco/RCinNNs/actions/runs/49393595634
Replay commit: ec85151e32453549ce74961920bf2e6d179ae74e (icml-signal).
Historical D6 run: https://github.com/fthyco/RCinNNs/actions/runs/47858396676
Original summary artifact: https://github.com/fthyco/RCinNNs/actions/runs/49393595634/artifacts/16810039427

## Registered outcome

FAILURE: exact endpoint parity gate failed. Smoke job passed (exact state, optimizer, archive hashes and endpoint checks); all 30 replay jobs completed successfully. All 30 replay artifacts and historical D6 aggregate endpoints were independently compared in a post-run audit. 11/30 exact endpoint matches, 19/30 non-exact. All 30 data hashes and physical widths matched; zero risk violations. Maximum absolute differences: mean width-law TV 6.977488502336487e-9; KL component 8.225568954856044e-7; train conditional NLL 1.990736742119026e-11; test NLL 1.452436781956834e-11. These are descriptive differences, not a retrospectively relaxed acceptance criterion. Cause of non-exactness not isolated.

## Six associations

Spearman rho with historical terminal mean TV; predictors averaged at steps 1,100,200,400. Registered exact-only subset is incomplete; all-block results are explicitly exploratory, not a confirmation. No selective exclusion.

| Dataset | Control | Exact n | Exact signal | Exact dispersion | Exact geometry | All n | All signal | All dispersion | All geometry |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Spambase | uniform | 4 | .4 | -.2 | .6 | 10 | .4303 | .3212 | .6000 |
| Spambase | shuffled | 4 | .2 | .8 | .6 | 10 | .2364 | .5515 | .6848 |
| BreastCancer | uniform | 3 | -1 | .5 | -.5 | 10 | -.3455 | -.5394 | -.4909 |
| BreastCancer | shuffled | 3 | -.5 | 1 | -.5 | 10 | -.6364 | -.1273 | -.7455 |
| Digits9Rare | uniform | 4 | -.2 | -1 | -.8 | 10 | -.5152 | -.2000 | -.5758 |
| Digits9Rare | shuffled | 4 | -.4 | -1 | -1 | 10 | -.4303 | -.4303 | -.5152 |

No consistent positive association or superiority of early signal magnitude.

## Frozen-state interventions

90 registered probes (steps 100,400,8000 across 30 replays). 89 evaluable; one no_positive_amplitude. Visible perturbations changed the immediate width law in 89/89; null perturbations in 0/89. This is a local same-state optimizer diagnostic, not a claim about subsequent training or independent replication. Original exact gate remains failed. All-block diagnostics are exploratory.

Raw artifacts remain linked through the run above. No learner changes, no rerun, no change to stable.

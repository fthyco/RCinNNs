# Contribution isolation (P1) — prospective experiment

**Recorded status:** 50/50 confirmation trajectories completed; see [results](evidence/RESULTS.md). The remaining text preserves the original prospective design and conditions.

The original protocol was prepared prospectively before execution; the executed status is recorded above.

## Question
Does the complete RCinNNs method add value beyond imposing a predictive constraint on the original AWN learner? This is a system-level comparison, not a priority proof or an isolated causal comparison of all architectural differences.

## Arms
- AWN native: exact pinned upstream classification objective and dynamic optimizer.
- AWN constrained: same AWN implementation, same priors, activation, initial state, data and optimizer; only multiply its native minibatch cross-entropy by the RCinNNs bounded feedback multiplier. Keep both upstream regularization terms unchanged. At lambda=1 assert loss AND gradients agree with native metric.
- RCinNNs full: unchanged experiment branch code, including auxiliary exposure, proposals and risk repair.
- RCinNNs no search: existing E03 no_search variant; retain auxiliary exposure, controller and risk repair.
- If the best native AWN configuration differs from the best constrained AWN configuration, add native-best as a separate reference; AWN versus AWN-C at the same settings is the objective-only contrast.

AWN native CE is its probability-forward classification loss; RCinNNs trains using expected conditional NLL. Their numerical training targets are therefore not equivalent predictive objectives. Compare common held-out marginal NLL and allocated dense connections (also hidden-only). Native AWN penalty is NOT RCinNNs joint KL. Do not compare their absolute regularizer values as common information costs.

## Protocol lock
Source: experiment commit 6b0e69a5cc8cb2dd93bbfde7cad32ac485e97cb4; stable code identical for the 22 code blobs at stable 7b5e935293344544c45cb7da4ff1fb8499fbdab7. Use the same AWN upstream commit and checksum-verified adapter as Tss. Do not silently rewrite historic hashes. Reuse the Tss data generator (fresh data blocks, train-only normalization, sizes 2048/1024/4096), minibatch size 32, three hidden layers, checkpoint cadence 400, target .15, 32000 updates. Equal updates are not equal compute. Measure wall duration; report actual/hidden-only connection counts, NLL, accuracy, RCinNNs conditional train feasibility and risk ledger, and AWN native CE and multiplier traces. No test scoring during development.

Development: two fresh pairs (14004001, 9101), (14004002, 9102). Four configurations for each AWN arm: scale 1/ReLU6, scale 100/ReLU6, scale 100/ReLU, scale 100/LeakyReLU; one each for full/no-search RCinNNs. 20 full development trajectories. Select each AWN configuration by maximum number of eligible validation blocks, then lowest median eligible connections, then lowest mean eligible NLL, then config ID. Eligibility: validation marginal NLL <= .15. Select the paired native arm at the same configuration as AWN-C and optionally native-best. Gate: both full RCinNNs and constrained AWN eligible in both development blocks. If gate fails, report failure, stop before confirmation and register any revised protocol separately.

Confirmation: 10 fresh blocks (14005001..14005010, 9201..9210). Lock all configurations before test. 40 or 50 full trajectories. Checkpoints selected exclusively on validation: minimum actual connections meeting ceiling, tie by NLL and step; write selection before test. Always report terminal test metrics. No test-based reselection. Report each failed/unmatched block. Primary full vs AWN-C success requires both selected test marginal NLL <= .165, RCinNNs NLL <= AWN-C NLL + .015, and fewer actual connections. At least 9/10 successes required for the prespecified directional criterion (one-sided exact binomial p <= .010742 vs .5). Also report strict NLL matching (validation and test within .015 of target and of each other; select each arm independently by smallest absolute validation deviation from target, then earliest step; this differs from historical Tss pair search); describe conditional ratios and paired gaps, never equate tolerance with statistical equivalence. Full vs no-search evaluates role of interventions; AWN vs AWN-C matched settings evaluates controller. Analyze all three contrasts, including negative outcomes. Do not pool seeds/checkpoints as independent observations. Secondary analyses descriptive. No guarantee of positive outcomes.

## Execution
Build the checksum-verified campaign directory using the existing awn_comparison README. Run smoke tests first, e.g.:
```bash
python experiments/contribution_isolation/run.py run --phase smoke --arm awn_c --config a100_leaky_relu --campaign "$campaign_dir" --out runs/p1-smoke-c
python experiments/contribution_isolation/run.py run --phase smoke --arm awn --config a100_leaky_relu --campaign "$campaign_dir" --out runs/p1-smoke-a
python experiments/contribution_isolation/run.py run --phase smoke --arm full --campaign "$campaign_dir" --out runs/p1-smoke-full
python experiments/contribution_isolation/run.py run --phase smoke --arm no_search --campaign "$campaign_dir" --out runs/p1-smoke-ablation
```
Smoke runs use 800 steps and are excluded from scientific results. Verify loss/gradient parity, data fingerprints, RCinNNs risk checks and no-search trace. Then run the development matrix using --phase development --block 1 or 2; --config for AWN arms. Lock with `python experiments/contribution_isolation/run.py lock --records runs/p1-development --out runs/p1-lock.json`. Confirmation requires --phase confirmation --lock runs/p1-lock.json --block 1..10, each locked arm, fresh directories. Summarize confirmation using `python experiments/contribution_isolation/run.py summarize --records runs/p1-confirmation --lock runs/p1-lock.json --out runs/p1-summary.json`. Run independent jobs in separate processes; archive all native traces, records, failures and configuration lock. The original protocol required smoke execution before confirmation; the recorded smoke outcome is linked in the results.

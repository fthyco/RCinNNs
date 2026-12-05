# P1 — Independent contribution isolation: results

Executed on 3 December 2026. Protocol P1-v1 unchanged. Smoke: [4/4](https://github.com/fthyco/RCinNNs/actions/runs/47055382218). Development: [20/20 and frozen lock](https://github.com/fthyco/RCinNNs/actions/runs/47056063353). Confirmation: [50/50 and summary](https://github.com/fthyco/RCinNNs/actions/runs/47057350416). Summary archived from the successful summarize job's printed JSON (job 144088565270); the original artifact ID is 15696815874, ZIP SHA256 f7ddf5677ec4d54669ccd4b955bf2024919afe3436668cf044c60a3738c2fe7f. Raw per-run artifacts remain in Actions; they were not independently replayed or copied in this archival step.

## Primary outcome

The prespecified joint criterion succeeds in 9/10 independent blocks, meeting the 9/10 threshold (one-sided exact binomial p=0.0107421875 against 0.5). Block 8 failed because AWN-C had no eligible validation checkpoint under the primary ceiling. This is a directional joint success criterion, not a statistical equivalence test.

Among 9 jointly eligible validation-selected pairs, median physical connections: 488 full vs 1300 AWN-C; median paired reduction 57.7451%; mean held-out marginal NLL difference -0.0159257; mean accuracy difference -1.8826 percentage points. Strict nearest-target audit: 6/10 jointly matched, 5/6 smaller, median paired reduction 66.0365%; mean NLL difference -0.0036090 and accuracy difference -3.1535 pp. Strict matched block 10 uses more full connections (1404 vs 1275). These are conditional subset analyses.

## Terminal means across ten blocks per arm

| Arm | NLL | Accuracy (%) | Median physical connections | Validation-eligible blocks |
|---|---:|---:|---:|---:|
| Full | .136307 | 93.5303 | 579 | 10 |
| No search | .210145 | 87.9077 | 419 | 7 |
| AWN native, paired scale 1/ReLU6 | .693274 | 50.0000 | 108576 | 0 |
| AWN-C, scale 1/ReLU6 | .161285 | 95.7080 | 1135 | 9 |
| AWN best, scale 100/ReLU | .004957 | 99.9243 | 28603.5 | 10 |

AWN-C improves terminal NLL in all ten blocks vs native AWN at matched settings; native-best is a separate validation-selected reference, not the matched control. Full improves terminal NLL vs AWN-C in 10/10 blocks and has fewer terminal connections in 9/10, but lower mean accuracy. Full vs native-best: terminal NLL worse in all ten; fewer terminal connections in all ten. No universal dominance.

## Mechanism

Full vs no-search: final conditional training feasibility 10/10 vs 5/10. Full has lower terminal test NLL in 7/10 (mean paired difference -0.0738376) and +5.6226 pp mean terminal accuracy, but fewer terminal connections in only 3/10. Of 7 jointly eligible selected pairs, full smaller in 1/7. Structural intervention improves reliability in this experiment; not an isolated proof that it minimizes capacity. Observed risk ledger: 0 violations in 640790 checks across full and no-search; checks are not independent trials.

Interpretation: evidence of system-level added value beyond this particular AWN feedback-constraint adaptation under a locked protocol on SpiralHard. The comparison changes multiple structural and probabilistic components; the AWN-native CE and RCinNNs expected conditional loss are different training quantities. Equal updates are not equal compute, connection counts are not total memory or time, and novelty/priority and generalization to real data remain distinct questions.

The archive does not establish global optimality or superiority over all constrained architectural learners.

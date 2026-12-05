# P2 — Real-data validation results

Frozen P2-v1 protocol; stable unchanged. Smoke 20/20: https://github.com/fthyco/RCinNNs/actions/runs/47060158184. Confirmation: https://github.com/fthyco/RCinNNs/actions/runs/47061077564 (454 completed and six pre-training RemoteDisconnected data acquisition failures). Recovery: https://github.com/fthyco/RCinNNs/actions/runs/47091819011 (all six training cells completed; initial merge failed due to incomplete original artifact listing). Final merge: https://github.com/fthyco/RCinNNs/actions/runs/47092340136 (460 unique completed cells, zero missing or failed, raw source and paired split hashes verified). Full endpoint records and recovery audit in final artifact ID 15712530161, ZIP SHA256 e98b7126d8910ed541556b0ee70892cd73bcaeca1ff61a75892c1204d223a721. This directory archives the dataset and paired comparison summary printed by job 144204278761; raw traces remain in Actions artifacts and are not independently replayed.

## Outcomes

RCinNNs conditional training feasibility: 59/60; risk violations 0/481140 checks. Repeated splits and multiple targets are not independent statistical trials.

| Dataset | Feasible targets /15 | Strict-to-loose KL direction with both feasible /5 | Mean KL at .15 | Mean KL at .50 |
|---|---:|---:|---:|---:|
| BreastCancer |15|4|55.6041|54.5402|
| WineCultivarBinary |15|2|35.7728|35.8970|
| Digits9Rare |15|2|134.7109|137.6047|
| Spambase |14|4|584.0219|199.7162|

Spambase shows the strongest response: 65.80% lower mean joint KL and median allocated connections 256 to 136. BreastCancer meets the directional rule with a small magnitude. Wine and Digits9Rare do not meet the preregistered 4/5 rule. No universal monotonicity.

## Paired comparisons (descriptive across repeated split/target cells)

Success means smaller allocated connections and test NLL no worse than reference +.015; for Bayes8 and selected Bayes also require shared conditional training feasibility. Secondary width selection uses validation only. AWN native CE is not RCinNNs conditional NLL. All 60 planned RCinNNs cells remain the denominator.

| Reference | Eligible pairs /60 | Smaller / eligible | Success /60 | Median paired connection reduction | Mean test NLL gap RCinNNs-reference |
|---|---:|---:|---:|---:|---:|
| Fixed Bayes8 |56|56|46|69.41%|+.003580|
| Validation-selected fixed Bayes (2/4/8/24) |58|9|7|-50.75%|-.000099|
| Validation-selected MLP (2/4/8/24) |32|16|11|20.23%|+.002637|
| AWN-C, frozen P1 settings |60|60|52|96.35%|-.089120|
| AWN native-best, frozen P1 settings |60|60|34|99.85%|-.030236|

Negative reduction means RCinNNs uses more connections. Small fixed Bayesian references are frequently more economical at similar predictive quality; do not claim minimum architecture or joint-KL dominance. AWN-C comparison uses settings transferred from P1, not tuned per real dataset. Native-best reference likewise frozen from P1. Aggregate counts are descriptive, not independent significance tests. Joint KL and fixed parameter KL differ in representation. Equal update counts do not imply equal compute. Digits9Rare is binary 9-vs-rest; no claim about multiclass or general architecture transfer.

P2 supports application to four real binary tasks, high empirical feasibility, observed risk control, and conditional target response; it does not establish universal response or structural superiority over small fixed models.

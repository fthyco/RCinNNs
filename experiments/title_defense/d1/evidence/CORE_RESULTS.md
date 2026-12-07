# D1 — revised six-condition closure audit

Run [47808024288](https://github.com/fthyco/RCinNNs/actions/runs/47808024288), attempt 1, source d85b7893048c262dc4c8cc762520ad800f35b35a, cancelled at the author's direction after all six prioritized conditions completed. Original ten-condition lock remains immutable; this is the revised six-condition analysis, not the original confirmatory endpoint. No training was repeated. All 120 core ZIPs downloaded and all 600 registered records read; 587 complete, 13 representation-infeasible. Complete records: zero step/risk violations across 18,807,068 recorded step checks; maximum observed risk .009940104534430505. 476/600 meet the training constraint; full 98/120, full train and test ceiling 89/120. Paired data hashes and common-cap law validity verified. Artifact manifest digest-list fingerprint matches provider metadata. Historical smoke and extra noise artifacts excluded from core analysis.

| Path | Control | TV > .05 /60 | Median TV | Matched quality | Full lower KL / matched | Full fewer expected connections / matched |
|---|---|---:|---:|---:|---:|---:|
| gradient | decoupled | 54/60 | 0.433347 | 41 | 29/41 | 40/41 |
| gradient | uniform | 54/60 | 0.339374 | 41 | 36/41 | 2/41 |
| gradient | shuffled | 53/60 | 0.337222 | 40 | 32/40 | 3/40 |
| gradient | size | 56/60 | 0.339005 | 40 | 35/40 | 2/40 |
| joint | decoupled | 53/60 | 0.605514 | 41 | 30/41 | 41/41 |
| joint | uniform | 60/60 | 0.394936 | 42 | 36/42 | 4/42 |
| joint | shuffled | 58/60 | 0.386766 | 42 | 34/42 | 4/42 |
| joint | size | 59/60 | 0.404712 | 40 | 33/40 | 3/40 |

Uniform and shuffled interventions change learned width laws in most pairs, including all 60 joint uniform comparisons. Within the matched-quality subset, full commonly lowers the native joint information cost, but generally increases expected connections relative to uniform and shuffled. Decoupling yields a different economy pattern. Distinguish information cost from neuron/connection count; do not claim global optimum or universal superiority. Feasibility differs sharply for Parity4 and Teacher; the latter has no primary matched-quality pairs. The structural-law sensitivity includes infeasible predictive outcomes, so it does not by itself establish informative or optimal architectures.

The six-condition reduction was specified before this numeric audit, but after original registration and execution. The nominal binomial and Holm values in the JSON are revised descriptive/inferential diagnostics under their model assumptions, not the original preregistered test. The two pathways differ in proposal availability; no pure gradient-by-proposal interaction estimate. No D2 execution until author reviews. All raw traces remain externally available through the artifact manifest and subject to retention; this commit stores summary and provenance, not all raw trajectories.

[Machine-readable summary](core-summary.json) · [Artifact manifest](../provenance/core-artifacts.json)

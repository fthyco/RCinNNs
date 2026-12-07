# D7 — convolution and attention transfer (closed: primary criterion not met)

[Run 47866424405](https://github.com/fthyco/RCinNNs/actions/runs/47866424405), attempt 1, source 1ef254e8ea3a3f4f4956e1286c627cd6ca3bf0e0. All 22 jobs succeeded. 60/60 novel registered trajectories complete, all meet the train and test ceilings; 39/40 pairs meet matched quality. No reuse counted as new; six development smoke trajectories excluded. Zero recorded risk violations in 481140 checks, max risk .009999864129678904.

| Family | Control | TV > .05 /10 | Median TV | Matched quality | Full lower KL /10 | Full fewer expected parameters /10 |
|---|---|---:|---:|---:|---:|---:|
| CNN | uniform | 0/10 | 0.006501 | 10/10 | 7/10 | 3/10 |
| CNN | shuffled | 0/10 | 0.005144 | 10/10 | 7/10 | 3/10 |
| Attention | uniform | 0/10 | 0.006641 | 10/10 | 5/10 | 1/10 |
| Attention | shuffled | 0/10 | 0.004636 | 9/10 | 4/10 | 0/10 |

All nominal Holm p=1. Max observed TV .01762369. Same finite Digits9Rare blocks as D6: MLP TV threshold 19/20, lower native KL 18/20. CNN 0/20 structural threshold, 14/20 matched-quality lower KL; attention 0/20 threshold, 9/20 matched-quality lower KL. The primary structural transfer criterion is not established. Do not reframe the secondary results as a primary success. Attention mean native KL is higher in Full than either control; CNN mean Full KL modestly lower. No statistical equivalence or cross-family absolute KL comparison.

All 30 attention terminal laws have modal width one, P(one) .989409–.999998 (mean .996417), allocated one head in 28/30. CNN modal widths (2,2) 24/30, (3,2) 6/30. This concentration and limited observed structure are plausible explanations for weak sensitivity, not causal identification of a floor effect. CNN accepted one proposal across 30, attention eleven. Frozen attention bypass worsens held-out marginal NLL in 30/30, median increase .171546 nats (min .113790, max .329956); supports functional use of attention, not necessity of adaptive head count relative to a retrained fixed model.

## Verification
Verified aggregate, smoke and data ZIP SHA-256, 60 unique endpoints, 11 data-cache NPZ digests and 33 partition hashes, exhaustive disjoint index partitions, endpoint data linkage, law normalization, risk totals, and recomputed all 40 TV, KL, NLL, parameter and matched-quality contrasts. Six smoke endpoints complete, no test scored, zero recorded step violations. Individual 20 raw training ZIPs not downloaded or independently replayed.
Aggregate 16081930816; smoke 16081610741; data 16079992845. All 23 artifact IDs, SHA-256 and retention dates in provenance manifest. Full raw records and terminal laws available in original Actions artifacts; this archive stores key numeric summary, not full traces. Original cache source pin and architecture differences in D7_PROTOCOL.md. One finite binary image dataset; shallow selected variants; fixed stream and no FFN or norm in attention. Not a test of all CNNs or full Transformers. Different depth, cap and evaluation batching from MLP; descriptive bridge only. No additional training launched. Stable untouched.

## Decision
D7 technically complete; broad architecture-independent mechanism claim not supported. Implementation transfer demonstrated within the predictive/risk criteria; strong empirical structural sensitivity established for MLP under tested conditions only. Any later diagnosis of width-floor, task complexity, or architecture differences requires a separately justified study; do not tune or rerun to rescue this negative result. Review with author before deciding whether further work is necessary.

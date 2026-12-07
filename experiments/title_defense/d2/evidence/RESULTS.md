# D2 — retrospective architectural information audit

Source: D1 v2 six-condition closure, run 47808024288 attempt 1, immutable source d85b7893048c262dc4c8cc762520ad800f35b35a. Reused all 120 original ZIPs, verified SHA-256 against D1 digest manifest; 600 unique records, 587 complete, 13 representation-infeasible. Zero new training. Historical T1–T3 show functional/evidence dependence but their committed summaries do not contain the complete joint-law ensemble required here.

## Estimands and protocol
A is a sample from the common-cap (96) three-layer width law, whose per-run joint law factors over layers. Mixtures across data/model runs need not factor: calculate entropy of the joint mixture, not a product of mean marginals. Uniform empirical distribution over task Z and run index J in each balanced panel. Compute I(Z;A), I(J;A), and I(J;A|Z). Prior-width KL identity E_J KL(q_J||p)=I(J;A)+KL(qbar||p) on common coarsened support; not the latent KL, conditional weight KL, or intrinsic task information. Coarsening merges only tiny upper tails; worst bound over reported panels <4e-9 nats for information measures. Width-prior KL on coarsened support, not exact uncoarsened prior KL.
Full/uniform/shuffled complete on all 60 task/seed blocks per pathway; no post-treatment predictive eligibility filtering. Decoupled and size failures retain D1 denominator; separate complete-rectangle sensitivity only (gradient seeds 12001,12003,12005,12006,12008; joint 12001,12006,12010). No claim of comparability of the selected subset to full cohort. Each pathway analyzed separately. Same-input 16D panel includes Teacher, Sparse2, Sparse8, Redundant; sparse pair only includes Sparse2/Sparse8. Leave-one-model-seed-label-out expected task-decoding accuracy and log gain over uniform, with 1% label smoothing. Distribution-level Bhattacharyya-affinity contrast: 1999 label permutations within seed blocks; excludes same-block comparisons. All tests retrospective, nominal, multiple comparisons not adjusted; not independent confirmation. No claim that a statistically separable distribution implies useful or generalizable task information.

## Results
| pathway | arm | empirical I(Z;A), nats | I(J;A\|Z) | held-out expected accuracy (chance 16.67%) | held-out log gain |
|---|---|---:|---:|---:|---:|
| gradient | full | .605920 | 1.214355 | .220637 | -.520266 |
| gradient | uniform | .857765 | 1.559095 | .183006 | -1.448810 |
| gradient | shuffled | .790358 | 1.441673 | .215852 | -.853461 |
| joint | full | 1.122526 | 1.734533 | .241522 | -1.196380 |
| joint | uniform | 1.302557 | 1.888463 | .268550 | -1.426438 |
| joint | shuffled | 1.310428 | 1.921058 | .264112 | -1.668037 |

Full has lower empirical task MI than uniform/shuffled in both pathways. Joint Full width prior KL=9.612651, aggregate prior mismatch=6.755593, finite run identity information=2.857058, of which task information=1.122526 and within-task run identity=1.734533. Full reduces width-prior KL but this is not equivalent to more task information. All primary held-out log gains are negative; no reliable probabilistic decoding under this estimator. Full six-task affinity separation is positive (.055410 gradient, .058155 joint; nominal p=.0015 each), but labels include differing input dimensions, difficulty and data distributions. Same-input 16D result is weaker; joint Full held-out accuracy 16.92% below 25% chance. Sparse2/Sparse8 (same input dimension, both train/test feasible in all 20 cells of every primary arm) show no stable separation: joint Full empirical MI .144717 nats, held-out accuracy 41.28% (50% chance), log gain -.350367, nominal affinity p=.7305. Do not conclude that true MI is zero or that weights have no useful information. Full, Uniform and Shuffled share data and seed identities, not independent replications.

## Decision
D2 retrospective audit completed; no claim of separate dataset MI. D1 couples data and model seed indices: J includes both sources, so the within-task component cannot be attributed to dataset alone. A targeted crossed extension is a distinct question; reuse D1 diagonal rather than rerunning. The task-information result and the causal D1 result remain different: an intervention can affect the learned law without increasing task-ID information. More MI is not automatically better. Do not proceed to D3 without author review. Full raw records remain in externally retained D1 artifacts; this archive contains analysis script, rounded numeric table, report and provenance, not all raw traces.

Reproduce from the 120 original ZIP files named github-actions-artifact-<id>.zip:
python experiments/title_defense/d2/d2_analysis.py --manifest experiments/title_defense/d1/provenance/core-artifacts.json --artifacts /path/to/zips --out D2_results.json

Full local results SHA-256: d37f9e173ab4b1d34d74bacabe4b0e1ac0caa6587c792222d6350fc4b07569bc

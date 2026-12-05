# RCinNNs — consolidated experimental results

This is an index of completed evidence, not a new experiment. The underlying protocols, endpoints, failures and historical artifacts remain canonical. See [evidence map](experiments/EVIDENCE_MAP.md) and [counting ledger](experiments/CONFIRMATION_LEDGER.md).

| Study | Registered / completed trajectories | Main outcome | Interpretation |
|---|---:|---|---|
| [P1](experiments/contribution_isolation/evidence/RESULTS.md) | 50 / 50 | 9/10 prespecified composite successes vs constrained AWN; exact one-sided binomial p=.010742; 57.7451% median paired connection reduction among 9 jointly eligible pairs | System-level evidence on SpiralHard; native-best AWN has much better terminal NLL. |
| [P2](experiments/real_data_validation/evidence/RESULTS.md) | 460 / 460 | 59/60 adaptive train targets feasible; consistent target response on 2/4 real binary datasets | 46/60 successes vs fixed Bayes8, but only 7/60 vs validation-selected small Bayes. |
| [P3](experiments/complexity_frontier/evidence/RESULTS.md) | 50 / 50 | 4/5 successes vs union of constrained AWN settings at NLL ceiling .15 and 32k updates; 69.91% median reduction | Attained finite-budget frontier; 0/5 vs native AWN at .15, heterogeneous CPU hardware. |
| [IW1](experiments/inclusion_weighting/) | 30 / 27 | 4/10 primary successes; three unweighted finite-cap failures | Added value of inclusion weighting not established by primary criterion. |
| [BP1](experiments/bayesian_pruning/) | 10 / 10 | 0/5 composite against structured Bayesian pruning | Pruning deployment can be smaller. |
| [RT1](experiments/real_data_tuning/) | 120 / 120 | 47/60 directional successes vs dataset/target-tuned AWN-C; 45/60 with absolute ceiling; 96.99% median paired reduction | Conditional economy against adapted comparator, not native AWN. |
| [CS1](experiments/controller_sweep/) | 20 / 20 | 2/10 primary; adaptive feasibility 7/10 vs constant 9/10 | Superiority of feedback not established. |
| [MC1](experiments/multiclass_validation/) | 45 / 45 | 8/15 adaptive train targets feasible; 1/15 composite vs fixed Bayes, 0/15 vs logistic | Categorical generalization limited; Fashion-MNIST downsampled. |
| **Total** | **785 / 782** | **3 scientific failures retained** | Trajectories, not independent statistical trials. |

See [follow-up results](experiments/FOLLOWUP_EVIDENCE.md) for exact comparators and eligibility.

## Earlier characterization and validation

- [T1 functional complexity](experiments/complexity_characterization/functional_complexity/results/RESULTS.md), [T2 uncertainty and fixed-width comparisons](experiments/complexity_characterization/uncertainty_distribution/results/RESULTS.md), [T3 evidence](experiments/complexity_characterization/evidence_content/results/RESULTS.md), [sequential adaptation](experiments/complexity_characterization/sequential_adaptation/results/RESULTS.md). Historical increments are not added to confirmation counts.
- [Direct AWN comparison](experiments/awn_comparison/EVIDENCE.md), [independent held-out](experiments/independent_heldout/RESULTS.md), [inference benchmark](experiments/inference/).
- [Numerical verification](experiments/validation/README.md): two fresh paired 8,000-update replays matched all ten recorded fields between tested checkouts. Historical bitwise parity was 4/10; all numerical gates passed. This verifies the specific replay, not all experiments.
- [Limitations and mathematical audit](experiments/limitations/).

## Claim boundary

The best-supported empirical claim is conditional structural economy compared with specified constrained AWN learners in locked protocols, alongside feasibility and observed overflow control in tested settings. Native AWN, small fixed Bayesian models, pruning and logistic regression supply negative boundaries. No universal dominance, guaranteed global optimality, population feasibility, or hardware-controlled speedup is established. Selected subsets are not unconditional effects.

[Reproduction](experiments/REPRODUCE.md) · [Evidence registry](experiments/registry.json) · [Artifact availability](experiments/validation/ARTIFACT_AVAILABILITY.md). Some raw artifacts are external and may expire.

# Evidence map and overlap audit

Scope: integrate completed P1–P3 and IW1/BP1/RT1/CS1/MC1 without changing the stable implementation or treating reused results as independent replications. Historical sources, negative findings, and original protocols remain intact. The core tree contains the same 22 stable code blobs at 7b5e935293344544c45cb7da4ff1fb8499fbdab7. Integration base: 6b0e69a5cc8cb2dd93bbfde7cad32ac485e97cb4. P1/P2/P3 final evidence branch pins are in registry.json.

## Primary paper evidence by claim

| Scientific question | Canonical evidence | Complementary evidence / boundary |
|---|---|---|
| Constrained representational complexity | predictive_sufficiency (E01) | optimization_budget (E02) records finite-budget failures; P2 extends to four real binary datasets, target response consistent in only two of four |
| Added value beyond a constrained adaptive baseline | contribution_isolation (P1) | AWN comparison (Tss) original-native primary 0/10 remains distinct; P1 primary 9/10 against constrained AWN, not native AWN |
| Value of structural search | component_ablation (E03), P1 full/no-search | E03 reuses five E01 references; P1 is a fresh paired experiment; search improves reliability, not universally smaller structure |
| Predictive controller | predictive_controller (E04), P1 native/constrained | E04 reuses E01 references, hybrid diagnostic; P1 native paired setting is not native-best |
| Risk-controlled allocation and screening | structural_screening (E11) | P1–P3 observed risk checks; screening work savings are not wall-clock speedup |
| Real-data applicability and comparison | real_data_validation (P2) | generalization (G1) and E07 are development only; P2 small selected Bayes often smaller, no global minimum claim |
| Finite-budget complexity–prediction frontier | complexity_frontier (P3) | Tss and P1 are separate fixed-budget cohorts; P3 time comparison has CPU heterogeneity, native AWN remains stronger at large capacity |
| Evidence content and uncertainty distribution | complexity_characterization/evidence_content and uncertainty_distribution | T3.A and T2.A/B are empirical characterization, not unique to RCinNNs; same-support controls and matched subsets limit causal interpretation |
| Structural economy against fixed and adaptive baselines | T2.D, independent_heldout (E10), P1–P3 | T2.D uses a single fixed width; P2 validation-selected small Bayes supplies stronger negative boundary; E06/E12 are development grids |
| Limits and falsification | limitations, functional_complexity, sequential_adaptation, inference, optimization_budget | Preserve initialization/global-optimality failures, sequential and inference negatives, and strict-target misses; do not promote unsupported claims |

## Overlap / counting rules

- E03 and E04 each reuse the same five E01 reference cells, not ten new independent controls. E06 includes five stable reference records and reused fixed-grid records; its replay is a numerical check, not a separate independent scientific cohort. E12 includes development comparisons; do not count referenced stable results again.
- Ts 550 records includes the original 70. T2 uncertainty profiles and T2.D comparison share conditions, and T2.B matched pairs are subsets. T3 evidence-content and sequential controls are distinct analyses within the same archive; report their own denominators rather than summing archive and sub-study totals.
- Tss 48 trajectories already includes 8 pilot +16 short-budget development +4 extended development +20 confirmation. Different ceilings and matched checkpoints reuse those trajectories. Inference reuses its own training trajectories across benchmark repetitions; do not count repetitions as training runs.
- G1's 92 development cells include the 12 adopted pilots; the 80 added cells are not another 92. E07/G1 and P2 share dataset identities, not the same split/seed pair. P2 uses fresh split seeds 20261301–20261305 and model seeds 9301–9305. Repeated splits of finite datasets overlap at the sample level, so do not claim independent population replications.
- P1: 50 confirmation trajectories on 10 fresh synthetic blocks (data seeds 14005001–14005010, model seeds 9201–9210). Four smoke and 20 development runs excluded from confirmatory count. The selected, strict and terminal checkpoints are repeated views of each trajectory.
- P2: 460 distinct registered confirmation cells (60 RCinNNs, 240 fixed Bayes, 80 MLP, 60 AWN-C, 20 native AWN). Original 454 successful cells plus six pre-training acquisition failures recovered exactly once. The original failures remain in recovery audit; no replacement of successful cells. Twenty smoke cells and the accidental repeat smoke workflow excluded. MLP and native AWN endpoints reused across three target comparisons, not three separate training runs. Bayes8 and selected Bayes comparisons share candidates; do not sum their success counts. Selected comparisons require eligibility and validation-only selection.
- P3: 50 confirmation trajectories on five fresh synthetic blocks (data seeds 14006001–14006005, model seeds 9401–9405), four smoke excluded. All 66 budget/ceiling combinations per block are derived from those same trajectories and checkpoints; not 330 independent experiments. P1 and P3 have disjoint synthetic seeds, and Tss used 14003001–14003010/8101–8110.
- P1–P3 total 560 completed confirmation trajectories. The five follow-ups add 225 registered, 222 completed and three finite-cap failures (IW1 unweighted). The combined count is 785 registered and 782 completed, not independent trials or a sum with historical E/Ts/G1 counts. Allocation checks are repeated deterministic boundary evaluations, not independent Bernoulli observations.

## Provenance and permanent repository scope

| Study | Final run | Summary artifact ID | ZIP SHA256 | Repository evidence |
|---|---|---|---|---|
| P1 | 47057350416 | 15696815874 | f7ddf5677ec4d54669ccd4b955bf2024919afe3436668cf044c60a3738c2fe7f | contribution_isolation/evidence/confirmation_summary.json |
| P2 | 47092340136 | 15712530161 | e98b7126d8910ed541556b0ee70892cd73bcaeca1ff61a75892c1204d223a721 | real_data_validation/evidence/dataset_summary.json |
| P3 | 47093263600 | 15712063558 | 3f2d600a42b3b2bd07e7b1427cce9a0fb15095d2d5d368d06883313efd3613c8 | complexity_frontier/evidence/frontier_summary.json |

The committed P1 summary has block endpoints; P2 has dataset/paired summaries; P3 has aggregate frontier cells. Full P2 endpoint records and P3 block selections remain in the cited summary artifacts; raw traces and acquisition failure logs remain in original Actions artifacts. These external artifacts are subject to retention, and this integration does not independently replay them. Historical workflow run IDs and artifact metadata remain as provenance; obsolete active workflow files were removed from this branch. Use frozen protocols, local runners and reproduction instructions. See each room's RESULTS.md for exact scope and limitations.

## Completed follow-up extension

| Study | Question | Result | Canonical evidence |
|---|---|---|---|
| IW1 | Does inclusion weighting add value? | 4/10 primary; 3 unweighted cap failures; mixed | [summary](inclusion_weighting/evidence/iw1-summary.json) |
| BP1 | Is RCinNNs smaller than structured Bayesian pruning? | 0/5; deployed pruning often smaller | [summary](bayesian_pruning/evidence/bp1-summary.json) |
| RT1 | Does economy survive dataset-specific AWN-C tuning? | 47/60 directional, 45/60 with ceiling; 96.99% median reduction | [summary](real_data_tuning/evidence/rt1-final-summary.json) |
| CS1 | Is feedback better than tuned constant? | 2/10; fixed 20 feasible 9/10 vs adaptive 7/10 | [summary](controller_sweep/evidence/cs1-summary.json) |
| MC1 | Does categorical effectiveness generalize? | 45/45 records; 8/15 feasible; 1/15 vs Bayes, 0/15 vs logistic | [summary](multiclass_validation/evidence/mc1-final-summary.json) |

See [ledger](CONFIRMATION_LEDGER.md), [follow-up evidence](FOLLOWUP_EVIDENCE.md), [manifest](followup_manifest.json), and [overlap audit](confirmation_overlap_audit.json). Distinct registered seed pairs across campaigns; repeated real-data samples may overlap. Archive contains summaries/locks, not all raw per-step traces or checkpoints. No pooled significance tests or hardware-controlled speed claim.

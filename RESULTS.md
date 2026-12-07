# Consolidated experimental evidence

Research thesis: **Neural Architecture as a Learned Realization of Representational Information**. This is the canonical navigation and interpretation of the experiment branch, not an additional experiment. Current empirical scope: fixed-depth Bayesian MLPs on the tested synthetic and real binary tasks. The mathematical formulation is distinguished from its finite optimizer and from particular implementations. Original reports, failure records, protocols, and numeric files remain the sources of record. Read the evidence below newest to oldest by integration date; older studies imported together are grouped by their documented study sequence, not assigned invented dates.

## Current paper evidence

- [D3](experiments/title_defense/d3/REVIEW.md) — mathematical distinction between coordinate information cost and size, and prior-art audit. Joint KL chain rule and inclusion weighting themselves are established mathematical mechanisms, not claimed as individually new.
- [D1](experiments/title_defense/d1/evidence/CORE_RESULTS.md) and [D6](experiments/title_defense/d6/evidence/RESULTS.md) — intervention evidence of architecture sensitivity to the distribution of coordinate-specific KL costs in MLPs, with explicit information-versus-size and predictive feasibility distinctions.
- [D2](experiments/title_defense/d2/evidence/CROSS_RESULTS.md) and [D4](experiments/title_defense/d4/evidence/CROSS_RESULTS.md) — architectural law depends on data identity and learning path; initialization and optimization randomness are material determinants. Do not equate task-ID information with predictive information.
- [D5](experiments/title_defense/d5/evidence/RESULTS.md) — mathematical separation between architecture distribution and physical realization, with a retrospective allocation counterfactual.
- T1–T3 and P1–P3 provide complementary characterization and predictive/structural tradeoffs, not the main causal evidence. Include relevant unfavorable comparators and infeasible outcomes when making those claims. Cross-family development is archived outside the empirical scope of the current manuscript. No claim of universally successful architecture transfer, global optimum or baseline dominance.

## 7 December — latest evidence (archive and current study)

### D7 — architecture-family transfer and development archive (outside current paper scope)

| Most recent first | New training / analysis | Outcome | Canonical report |
|---|---|---|---|
| Repeated demand | 120/120 | Primary .5 TV>.05 counts A 3/10 and 2/10; B 1/10 and 1/10, Holm p=1; 56/120 train+test feasible; 0/962280 risk violations. Local gradient contrast increases but endpoint transfer not confirmed. | [Report](experiments/title_defense/d7/evidence/DEMAND_REPEATED_RESULTS.md) |
| Adaptive demand | 18/18 development | A and B strong endpoint effects on one split; C weak; 9/18 joint feasible. Repeated study above supersedes any generalization inference. | [Report](experiments/title_defense/d7/evidence/ADAPTIVE_DEMAND_RESULTS.md) |
| Fixed demand frontier | 16/16 development | 9/16 joint feasible; width and generalization gaps are not certified minimum capacity. | [Report](experiments/title_defense/d7/evidence/DEMAND_FRONTIER_RESULTS.md) |
| Adaptive birth scales | 12/12 development | All terminal TV<.05; .5 increases local contrast, transient large Attention effects; all feasible on validation. | [Report](experiments/title_defense/d7/evidence/ADAPTIVE_BIRTH_RESULTS.md) |
| Intermediate birth scales | 4 new continuations | .3/.5 compared with reused .1/1/keep; cheaper newborn KL trades off predictive shock. | [Report](experiments/title_defense/d7/evidence/BIRTH_SCALES_RESULTS.md) |
| Birth probe | 6 fixed references +4 continuations | Prior-matched birth removes initial coordinate KL but triggers predictive shock and feedback; no dominance of keep. | [Report](experiments/title_defense/d7/evidence/BIRTH_PROBE_RESULTS.md) |
| Diagnosis | 90 existing trajectories, no training | Concentrated laws, floor and birth granularity; no identified causal collapse mechanism. | [Report](experiments/title_defense/d7/evidence/DIAGNOSIS.md) |
| Original transfer | 60/60 registered | All jointly feasible; 0/40 TV>.05, 39/40 matched quality, 0/481140 risk violations. Primary transfer not supported. | [Report](experiments/title_defense/d7/evidence/RESULTS.md) |

Development microtests and pilots: [CNN](experiments/title_defense/d7/DEVELOPMENT_CHECKS.md), [Attention](experiments/title_defense/d7/ATTENTION_DEVELOPMENT.md), [registration](experiments/title_defense/d7/REGISTRATION.md). Keep all evidence in the archive; do not count reused paths, anchor replays, smoke or microtests as new confirmation.

### D6 — real-data mechanism confirmation

90/90 completed, all train and test feasible, all 60 Full/control pairs within the registered predictive gap. 48/60 TV>.05; Full lower native joint KL in 51/60, fewer expected connections in only 1/60. Median KL reductions .1201–1.3124 nats; maximum absolute test NLL difference .00321839. BreastCancer 10/10 and 9/10 structural threshold, Digits9Rare 9/10 and 10/10, Spambase 5/10 and 5/10. Four BreastCancer/Digits contrasts meet nominal Holm .05; Spambase p=1. 0/721710 risk checks. Repeated finite dataset splits overlap; not population inference or equivalence. [Canonical report and provenance](experiments/title_defense/d6/evidence/RESULTS.md).

### D5 — physical realization at frozen learned law

587 complete D1 endpoints reused, 13 representation-infeasible excluded from this retrospective analysis. No new training. Coupling gives joint width TV bounded by overflow mismatch; nested allocations give the exact tail-event identity. Under shared prefix weight draws the same bound applies to predictive TV and bounded-score differences, not unbounded NLL. Increasing allocations to cap96: median physical ratio 334.4 across all complete rows, expected active connections increase .006509, joint TV .0008604; max .007313. Full train/test feasible subset (89) physical ratio 364.8, TV .0020330. No weight replay or joint-KL invariance claim. [Report](experiments/title_defense/d5/evidence/RESULTS.md).

### D4 — dynamics and initialization

Crossed fixed-data Full design: 50/50 feasible, 40 new trajectories and 10 reused diagonals. Sparse2 I(init;A)=.7570 vs I(train;A)=.2815 nats; Sparse8 1.0161 vs .3596. At all 80 recorded checkpoints in each task mean init-pair TV exceeds training-RNG-pair TV; divergence starts before proposals. Init held-out log gain positive but modest on Sparse2, clearer on Sparse8; train log gain negative. Init factor changes initial weight means, not initial width law; training RNG is bundled. [Crossed report](experiments/title_defense/d4/evidence/CROSS_RESULTS.md). Earlier retrospective: 150 D2 trajectories, no new training, seed-pair TV exceeds data-pair TV at all checkpoints in six panels; early pair ordering does not reliably predict terminal ordering. [Trajectory report](experiments/title_defense/d4/evidence/TRAJECTORY_RESULTS.md).

### D2 crossed / D3 mathematical review / D2 retrospective

D2 crossed: 150/150 jointly feasible, 120 new +30 D1 diagonal endpoints. On Sparse2 and Sparse8 Full I(R;A)/I(S;A)=2.35/2.46; optimizer identity information exceeds dataset identity in all six panels. All held-out data log gains negative; Full reduces optimizer identity MI vs both controls, dataset MI mixed. Finite crossed ensemble and sampled width vector, not intrinsic task information. [Crossed report](experiments/title_defense/d2/evidence/CROSS_RESULTS.md).

D3: inclusion-weighted conditional KL is a joint KL chain-rule identity under the specified assumptions. Fixed-weight unrestricted Gibbs reference distinguishes coordinate costs from a size penalty unless their architecture-dependent difference is constant on support; no guarantee that restricted Gaussian or jointly trained learner attains it. Gradient interventions preserve native weight derivative and alter structural derivative; generally not gradients of another scalar objective. UDN and variational L0 contain related fundamental inclusion mechanisms, and predictive KL constraints have prior art. [Mathematical and prior-art review](experiments/title_defense/d3/REVIEW.md).

D2 retrospective: 587 complete D1 records reused, no new training. Task/run identity information distinct from weight/latent KL; Full task-ID MI lower than uniform/shuffled, negative held-out log gains, sparse same-dimension task separation weak. Crossed extension above separates dataset and bundled optimizer identities. [Retrospective report](experiments/title_defense/d2/evidence/RESULTS.md).

### D1 — causal structural intervention

Revised six-condition core: 600 registered, 587 completed, 13 representation-infeasible; original ten-condition study cancelled after six prioritized tasks. 476/600 train feasible; Full 98/120 train, 89/120 train+test feasible. Joint Full vs Uniform TV>.05 60/60, vs Shuffled 58/60; median TV .394936/.386766. In 42 matched-quality pairs each, Full lower native KL 36/42 and 34/42, fewer expected connections 4/42 each. Gradient-only intervention also changes distributions. Decoupled and size controls have distinct effects; no universal information economy or predictive feasibility. Zero recorded violations across 18,807,068 checks. Do not treat revised core as original preregistered endpoint. [Core report](experiments/title_defense/d1/evidence/CORE_RESULTS.md), [smoke](experiments/title_defense/d1/evidence/RESULTS.md).

## 3–5 December — earlier locked comparison and validation campaigns

Historical cohort [ledger](experiments/CONFIRMATION_LEDGER.md) and [overlap audit](experiments/confirmation_overlap_audit.json): 785 registered /782 completed, three scientific failures. These studies concern predictive sufficiency, attained economy and comparator behavior. They do not establish the D1/D6 intervention mechanism.

| Study (newest follow-up first) | Registered / complete | Key outcome and boundary |
|---|---:|---|
| [MC1](experiments/multiclass_validation/evidence/mc1-final-summary.json) | 45/45 | 8/15 adaptive train feasible; composite 1/15 vs Bayes, 0/15 vs logistic. |
| [CS1](experiments/controller_sweep/evidence/cs1-summary.json) |20/20| Primary 2/10; tuned constant feasible 9/10, adaptive 7/10. |
| [RT1](experiments/real_data_tuning/evidence/rt1-final-summary.json) |120/120| 47/60 directional, 45/60 absolute-ceiling successes vs dataset/target-tuned AWN-C; median reduction 96.99%; not native AWN. |
| [BP1](experiments/bayesian_pruning/evidence/bp1-summary.json) |10/10| 0/5 composite; deployed structured Bayesian pruning often smaller. |
| [IW1](experiments/inclusion_weighting/evidence/iw1-summary.json) |30/27| 4/10 primary; three unweighted finite-cap failures. Distinct intervention from D1; do not substitute one for the other. |
| [P3](experiments/complexity_frontier/evidence/RESULTS.md) |50/50| At .15 and 32k, 4/5 vs constrained AWN union, 69.91% median reduction; 0/5 vs native-best. CPU timing heterogeneous. |
| [P2](experiments/real_data_validation/evidence/RESULTS.md) |460/460| 59/60 adaptive train feasible, target response consistent in 2/4 datasets; 46/60 vs Bayes8, 7/60 vs selected small Bayes, 11/60 vs selected MLP, 52/60 vs AWN-C, 34/60 vs native-best. |
| [P1](experiments/contribution_isolation/evidence/RESULTS.md) |50/50| 9/10 locked composite vs constrained AWN, p=.010742; median paired reduction 57.7451% among jointly eligible pairs. Native-best much better NLL; no-search feasibility 5/10 vs Full 10/10. |

[Historical overlap details and provenance](https://github.com/fthyco/RCinNNs/blob/9f7fa71812886413872044fddb299fafa56c91e1/experiments/EVIDENCE_MAP.md). Later D cohorts use distinct purposes and counting rules; do not treat all trajectories as independent trials.

## 2 December and earlier — characterization and developmental evidence

Imported historical evidence (T-series and E-series) has different protocols, maturity and source pins. The [historical registry](experiments/registry.json) and [reproduction instructions](experiments/REPRODUCE.md) retain study-specific identities. Use specialized reports rather than copies in cumulative verdict documents.

| Study | Result and proper role | Canonical source |
|---|---|---|
| T3.A evidence content | 80 primary +20 same-support controls, 92 new runs, 550 cumulative Ts. KL differs across representative/redundant/undercovered/informative profiles; Friedman Holm p=9.3388e-6 and 3.1460e-5. Coverage/weighting and adaptive scale not fully isolated. | [T3.A](experiments/complexity_characterization/evidence_content/results/RESULTS.md) |
| T2.D fixed Bayesian | 100 paired audited reference runs; same fixed width16; not a tuned width frontier. Conditional predictive feasibility and parameter vs joint KL kept separate. | [T2 report](experiments/complexity_characterization/uncertainty_distribution/results/RESULTS.md) |
| T2.A/B/C uncertainty | 100 T2.A runs; matched theoretical entropy .15; adjusted Friedman p=3.2390e-5/.0009248. T2.B 64/200 validation-matched, 49 jointly feasible. Estimator-vs-oracle 10/10 feasible each, raw 0/10 under restricted symmetric flips. Not autonomous general noise inference. | [T2](experiments/complexity_characterization/uncertainty_distribution/results/RESULTS.md), [statistical report](experiments/complexity_characterization/results/statistical_confirmation.md) |
| T3 sequential | Retain vs restart 10/10 composite, Holm p=.0029297, mean NLL gap -.015165, geometric work ratio .64855; fixed warm 8/10, Holm .109375; frozen structure 0/10. Extra gain beyond ordinary warm-start inconclusive. | [Statistical report](experiments/complexity_characterization/results/statistical_confirmation.md), [sequential](experiments/complexity_characterization/sequential_adaptation/results/RESULTS.md) |
| T1 functional complexity | Oscillatory and teacher families, independent paired levels; fixed-reference complexity also responds, high-demand infeasibilities retained. No intrinsic complexity identification or universal superiority. | [T1](experiments/complexity_characterization/functional_complexity/results/RESULTS.md) |
| Tss native AWN | 48 total including development and 20 confirmation trajectories; primary 0/10; six strict matches at .15 all fewer connections, median reduction 97.31%, native AWN better terminal NLL/accuracy. | [AWN](experiments/awn_comparison/EVIDENCE.md) |
| Inference | 5 paired blocks, four strict validation matches; fresh inference slower in all four matched blocks, cached speed near parity on median, no general speedup. | [Summary](experiments/inference/results/summary.json) |
| G1 real-data development | 92 unique cells (12 adopted,80 new); 12 adaptive feasible; single development scope, not independent confirmation; later P2 is stronger. | [G1](experiments/generalization/results/g1_frontier_summary.json) |
| E12 competitive baselines | 21 development runs; tuned fixed width24 feasible; tested L0/BAL fail target, not proof of impossibility. | [Report](experiments/competitive_baselines/results/batch1.md) |
| E11 screening and risk | 38/38 ranks match across 19 pairs; screened slower 18/19; 0/8019 checks; work proxy not wall time. | [Report](experiments/structural_screening/results/batch1.md) |
| E10 held-out | 20/20, 5 paired blocks; adaptive train 5/5, predictive CIs cross zero; fixed Bayes24 similar NLL, fewer physical connections. | [Report](experiments/independent_heldout/RESULTS.md) |
| E09 regularization | Four registered arms all infeasible under shared changed policy; no isolated objective effect. | [Report](experiments/regularization_comparison/results/batch1.md) |
| E08 AWN diagnostic | Four independent AWN-inspired runs, not official native code; constraint scale100 comparison has quality/capacity tradeoff. | [Report](experiments/awn_diagnostic/results/batch1.md) |
| E07 synthetic/tabular/categorical | Seed42 development; historical matched comparator reuse; mixed quality; later P2/MC1 separate. | [Synthetic](experiments/generalization/development/results/batch1.md), [tabular](experiments/generalization/development/results/tabular_batch.md), [categorical](experiments/generalization/development/results/multiclass_batch.md) |
| E06 fixed Bayesian grid | 25 archived records, 500 checkpoints; six new replay/development runs; no confirmatory claim. | [Summary](experiments/fixed_bayesian_comparison/results/summary.json) |
| E05 fixed pilot | 5/25 completed, all fail, unsuitable shared optimizer possible; not competitive comparison. | [Report](experiments/fixed_bayesian_pilot/results/batch1.md) |
| E04 controller | 20 cells include five reused E01; adaptive 5/5 feasible, tuned constant sometimes better; later CS1 distinguishes. | [Report](experiments/predictive_controller/results/final.md) |
| E03 components | 20 cells include five reused E01; Full 5/5 feasible and each ablation 0/5 under tested setting. | [Report](experiments/component_ablation/results/final.md) |
| E02 budget | 5 complete, 1 failed, 9 unstarted; strict target misses remain; no global impossibility claim. | [Report](experiments/optimization_budget/results/batch2.md) |
| E01 sufficiency | 30 cells, 20 feasible; .15/.20/.30/.50 met 5/5 each; .05/.10 0/5 each. KL response primarily weight cost, not equal-quality size optimum. | [Report](experiments/predictive_sufficiency/results/final.md) |

Earlier limitation studies: [path dependence P0.1](experiments/limitations/p0-1-path-dependence/P01_PATH_DEPENDENCE_REPORT.md) 11/40 physical matrix coverage; [attainable frontier P0.2](experiments/limitations/p0-2-attainable-frontier/ROUND6_REFERENCE_RESULTS.md) 2/12 fresh references feasible; [hard learnability P1.1](experiments/limitations/p1-1-hard-task-learnability/P11_FAILURE_DIAGNOSIS.md) constructive witnesses but random-start failures; [controller P1.2](experiments/limitations/p1-2-constraint-responsiveness/P12_OPTIMALITY_DIAGNOSIS.md) positive floor and slackness distinction; [evidence isolation P2.1](experiments/limitations/p2-1-evidence-isolation/ROUND6_VERIFIED_RESULTS.md) factorial 18 named cells and incomplete isolation; [uncertainty P2.2](experiments/limitations/p2-2-uncertainty-separation/ROUND6_VERIFIED_CROSSED_RESULTS.md) 36 named cells including aliases/blocked cases; [variance pilot](experiments/limitations/p3-confirmation/P3_PILOT_RESULTS.md) six arms, mixed directions. These are the historical limitations namespace, not the later P1–P3 confirmation campaigns. [Mathematical audit](experiments/limitations/MATHEMATICAL_AUDIT.md) and [corrective T1–T5 completion matrix](experiments/complexity_characterization/shared/experiments/representational_complexity/COMPLETION_MATRIX.md). Numerical verification: [validation](experiments/validation/README.md), two fresh paired 8000-update replays and ten exact fields; historical bitwise parity 4/10, numerical gates passed. No complete campaign replay.

## Counting and availability

| Cohort | Unique registered training cells in reported scope | Completed | Counting note |
|---|---:|---:|---|
| D1 revised core |600|587|13 representation-infeasible, original ten-task plan not counted as completed |
| D2 crossed |120|120|30 reused D1 diagonals not added |
| D4 crossed |40|40|10 reused diagonals not added |
| D6 |90|90|smoke excluded |
| D1–D6 subtotal |850|837|D3 theory, D5 and retrospective reanalyses add zero |
| D7 original |60|60|development excluded |
| D7 repeated demand |120|120|separate negative follow-up |
| D registered/repeated total |1030|1017|13 scientific failures; development and historical cohorts excluded |
| Earlier P1–P3 and five follow-ups |785|782|historical frozen counting ledger; no cross-cohort statistical pooling |

The D7 development series has additional fixed runs, branched continuations, smoke and diagnostic replays, deliberately not added to the main training-cell count. Ts cumulative 550 includes the initial 70, G1 92 includes 12 adopted, Tss 48 includes its development and confirmation, E03/E04 reuse E01 controls. Counts of risk checks, repeated checkpoint analyses and paired contrasts are not independent experiments. [Historical overlap rules](https://github.com/fthyco/RCinNNs/blob/9f7fa71812886413872044fddb299fafa56c91e1/experiments/EVIDENCE_MAP.md). Original reports, committed JSON and run/artifact manifests are indexed; external raw records and checkpoints may expire or be unavailable. No new independent replay or complete raw-archive reconstruction in this consolidation. [Availability](experiments/validation/ARTIFACT_AVAILABILITY.md).

[Full inventory](experiments/EVIDENCE_CATALOG.json) · [Cleanup and original snapshot](experiments/CLEANUP_20261207.md) · [Mathematical specification](THEORY.md) · [Reproduction](experiments/REPRODUCE.md).

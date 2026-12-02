# RCLinNNs — Generalization campaign G
Stable pin: c42ca65d3586e04faf03a45e808c56c40e09fa56. Research branch only; stable source is read-only. Neural networks are the representational medium, not a leaderboard objective.

## Prior evidence audit
- Binary development study: BreastCancer and WineCultivarBinary, seed 42, historical validation only; 2/2 feasible at epsilon .15, parity on XOR, no fresh test or multi-seed confirmation.
- E07.3: Digits10 and Digits9Rare categorical diagnostics; do not pool with binary results or treat as validated stable multiclass.
- Independent held-out study: independent SpiralHard comparison, 20 completed cells; competitive KL/capacity versus Bayes32 but not predictive superiority/equivalence.
- Ts: controlled T1–T3 evidence; not repeated merely to increase dataset count.

## Dataset registry (chosen before new outcomes)
| Dataset | Role | Source | Phase |
|---|---|---|---|
| BreastCancer | small real binary anchor, 30 features | sklearn load_breast_cancer, malignancy positive | G1 |
| WineCultivarBinary | small low-dimensional anchor, 13 features | sklearn load_wine, class 0 vs rest | G1 |
| Digits9Rare | higher-dimensional rare-positive task, 64 features | sklearn load_digits, 9 vs rest; binary likelihood | G1 |
| Spambase | independent text-derived numeric task, 57 features | OpenML data ID 44, https://openml.org/search?id=44&type=data | G1 |
| Default of Credit Card Clients | larger imbalanced real task, mixed attributes | UCI ID 350, https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients | G1b pending schema/preprocessing review |
| MiniBooNE | larger particle physics task, AWN overlap | UCI repository, exact version and split to verify | G1b pending |
| Sparse teacher + irrelevant-feature sweep | separate intrinsic and ambient dimensions, independent teacher seeds | controlled generator to implement | G1b |
| Digits10 / Fashion-MNIST | categorical likelihood and different representations | adapter audit then frozen protocol | G2 |
| Regression (Concrete Strength / Energy Efficiency) | continuous likelihood; units/variance explicit | adapter audit then frozen protocol | G2 |
| Residual MLP / frozen feature head | architecture/representation transfer, no claim about entire CNN | separate adapter audit | G2 |

## Execution gates
G0: verify stable manifest, binary input/work adapter parity on original XOR, smoke all local datasets; external data acquisition and schema check separately. G1 pilot: seed 123, split 20261202, fixed epsilon .30, 8000 updates, RCLinNNs and fixed Bayesian width 24 and MLP24 on all four locked datasets. First run is development-only; do not score or tune on test. Full G1 target sweep .15/.30/.50 with fixed Bayes widths 8/16/24/32/48 and deterministic width grid, same splits and update counts; tuning only within development. Use 5 independently seeded paired splits for confirmation after protocol freeze; same paired test splits per method. Record failures including cap/constraint infeasibility. No replacement of datasets based on outcomes. G2: audit categorical/regression likelihood, KL, growth/shrink and numerical parity before generalization claims. G3: add constrained AWN-style and official AWN where objective/split alignment possible; compare joint cost against fixed Bayesian with matched priors; independent feasibility and actual timing/resource budgets. Separate fixed-penalty versus matched-constraint results.
 
## Measurement contract
Train conditional NLL is the constraint; held-out marginal and conditional NLL are distinct. Per dataset show attainable joint-KL vs predictive loss frontier, feasibility, structural and weight KL, expected and allocated connections, layer widths, accepted/rejected proposals, cap/risk and resource metrics. Accuracy/balanced accuracy, Brier/ECE plus AUROC/AP for rare class. Report wall time and work proxies separately; equal updates not equal compute. Relative KL only under common prior/representation; deterministic KL is N/A, not zero. Across datasets report feasibility and paired effects rather than pooled absolute KL. Keep source hashes, split fingerprints, preprocessing fit on training only, seeds, environment, raw traces and error logs. No test score until independent confirmation contract frozen. Historical E07 split seed42 is development evidence only.

## Initial runner
`python experiments/generalization/pilot.py --task BreastCancer --method diva --steps 8000 --epsilon .30 --out runs/g1/breast/diva`
Each process one cell; no overwrite. Default seed 123, split seed 20261202; held-out indices reserved, no test metrics. The first pilot uses fixed width24; subsequent grids/confirmatory analysis and parity audit are separate gates, not implied completed.

## G1 acquisition correction (after initial run, before any Spambase result)
Run 46908582064 completed nine cells; all three Spambase smoke jobs failed on OpenML metadata JSON decoding, no training. Use original UCI dataset 94 ZIP, verify 4601 rows, 57 numeric features, 1813 positives, and preserve raw/split fingerprints. This is a source/row-order correction before any Spambase outcome, not a dataset substitution or model change. Retry only Spambase, same seed, target, steps and methods; preserve original failed logs. Nine successful cells retained unmodified. See results/g1_v1.json and the retry workflow.

## G1-frontier-v1 — frozen development grid
All 12 pilot cells completed across four datasets (Spambase retry 46910645781); data fingerprints match within each dataset. Retain those records rather than rerun. The registered grid contains 92 cells (12 adopted, 80 additional): adaptive at epsilon .15/.30/.50, fixed Bayes widths 8/16/24/32/48 at each epsilon, deterministic MLP at the same five widths once (epsilon .30 only as a metadata/reporting reference, not a training constraint). Same pilot split 20261202, optimizer seed 123, 8000 updates. No test scores. Every new cell must match the pilot data fingerprints and exact configuration. Use achieved conditional train NLL to determine feasibility, and report minimum observed KL among feasible fixed candidates per target, alongside adaptive cost, validation NLL and accuracy; separately compare validation-loss/capacity Pareto trade-offs. No global minimum or predictive equivalence claim. Failed or infeasible cells stay in registry. This grid is development evidence, not confirmation; independent paired splits and test protocol follow after freezing method selection.

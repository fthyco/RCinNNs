# Stable promotion verification

Local container: Python 3.13.5 / torch 2.10.0+cpu / numpy 2.3.5 / scipy 1.17.0 / scikit-learn 1.8.0 / numba 0.65.1. P4 complete archive SHA-256 3116dc872d3c43bc74d8dab530787d71c2eefe688d0dc65ef36c29092bddc0d0 verified. Applied 35 registered P2.1/P3 replacements to frozen G9.4 source; 73 Python files verified by identical local and GitHub code-only tree 8cfcbca9dc6eff0f93ac2911de6a2172bdb1dfd5. The only two source edits relative to the executed P4 archive are portable output defaults in binary_training.py and certified_screening.py. New entrypoint and verifier are separate.

- Python compileall: pass.
- Source manifest: 73/73.
- Risk repair cases: 3/3 (repair, unchanged, infeasible).
- Screening smoke: 2/2 ranks, zero regret, max risk 0.006917792438781212.
- Fresh 8000-update seed42 epsilon .15 replay: 20/20 checkpoints pass numerical gate, 19/19 decisions match historical P4, 38/38 audited ranks exact, zero regret, 0/8019 observed step-boundary violations. Final physical widths 16,14,19, 541 physical connections; validation accuracy .955; conditional train NLL .10172540398486496; val NLL .10439438528893046.
- Historical strict bitwise check: 4/10 exact fields (data hashes, work, proposal work, MC counters). Trace, train, state, optimizer, archive, constraint trace differ at byte level. Max absolute float difference across full historical trace 7.075163921399508e-8, train conditional NLL difference 3.1093461139164447e-12. Not bitwise reproduction. A second fresh 8000-update run of the original archived P4 source in the same current environment passed exact parity against the stable runner on all ten fields (including state, optimizer and archive hashes). This establishes no observed algorithmic change due to packaging for this seed; the historical run differs slightly from both current runs. The precise cause of the historical floating-point differences was not isolated.
- Fresh dependency installation was not tested in that historical environment; this record does not claim CI execution. No full five-seed replay, held-out scoring, official AWN or universal validity claim.

## Evidence
Two complete fresh runs, 16000 updates total. The machine-readable record is reference_replay.json. The historical evidence package DIVA_stable_validation.zip contains both raw results, historical reference, screening smoke output, logs and exact stable code; its SHA-256 is recorded in reference_replay.json. No training process remains active.

## Source-only cleanup
The original validation applies to the 73-file pinned checkout c42ca65d3586e04faf03a45e808c56c40e09fa56. The reduced checkout retains the 22 transitive source dependencies byte-identically and updates only the source manifest and documentation. Historical replay records are unchanged; no new runtime parity result is implied.

## Post-cleanup execution verification

[Actions run 46939802730](https://github.com/fthyco/RCLinNNs/actions/runs/46939802730) completed successfully. Two 8000-update seed-42 replays on the same CPU runner matched all ten recorded fields exactly between the reduced stable and full experiment checkouts. Both passed all 20 historical numerical checkpoints, 19 proposal decisions, 38 exact screening ranks and 8019 risk checks without violations. Both retained the historical 4/10 bitwise-field match; this is not historical bitwise parity. Source checks 22/22 and 73/73; repair 3/3 and smoke ranks 2/2 each. T1–T3 source/manifests and G1, E10, AWN/inference smoke checks passed. See cleanup_replay.json for exact tested commits and artifact references. No full campaign rerun or new scientific claim.

## Current source layout

The recorded verification above applies to the tested source revisions. The current experiment checkout uses the same 22 DIVA runtime files and three reference helpers, with reorganized experiment entry points. This layout has not undergone a new full runtime verification; historical results are unchanged.

## Descriptive-module refactor

[Actions run 46954280375](https://github.com/fthyco/RCLinNNs/actions/runs/46954280375) successfully verified the renamed layout on 2 December 2026.

- Pinned stable: `400d5f29f4e9c166652999b56f8bf43b1bff2828`; experiment: `6bf0f643c7559342599019a799993627ad14e1b2`.
- Ubuntu 24.04, Python 3.13.5, PyTorch 2.10.0 CPU; pinned requirements. Fresh installation and compilation passed.
- Source checks 22/22 and 25/25; shared source 22/22; shared characterization code link resolved correctly.
- Each checkout passed risk repair 3/3 and smoke screening 2/2.
- Paired SpiralHard reference development replays: seed 42, 8,000 updates each, predictive target 0.15. Both passed 20 historical checkpoints, 19 proposal decisions, 38 exact screening ranks and 8,019 risk checks with zero observed violations.
- Both produced final widths (16, 14, 19), validation accuracy 0.955, validation NLL 0.10439438528893046, conditional training NLL 0.10172540398486496 and maximum observed runtime allocation risk 0.00464620770516877.
- Exact cross-branch parity: 10/10 recorded fields. Historical bitwise parity: 4/10 for each branch; the historical numerical tolerance gates passed. These are distinct claims.
- Original ZIP: [layout-parity-evidence.zip](layout-parity-evidence.zip); [machine-readable summary](layout-parity-summary.json). ZIP SHA-256: `ffacb7ba32a029d32f1461d45ccd8f6309418d0487dc671e9a53a11c303bca09`. This is the original five-file artifact, not a reconstructed archive.
- Scope: reference-runner parity and source/link checks only; no held-out scoring, multi-seed or complete campaign rerun. Historical scientific results remain unchanged.

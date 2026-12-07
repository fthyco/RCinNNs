# Reproduction

Use Python 3.13.5, install the CPU reference dependencies, and run from the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python verify.py
```

Use distinct output directories and the study-specific frozen protocols. For predictive sufficiency and optimization budget, run the root `run.py` with the registered seeds, targets and budgets. For component ablation use the room's deliberate auxiliary/search interventions, not a separate supported model version. Baseline helpers are in the shared source. Set `PYTHONPATH=code:code/src` for runners importing model modules directly.

## Fixed reference and independent evaluation

```sh
PYTHONPATH=code:code/src python code/fixed_bayesian.py --out runs/fixed_reference --seeds 42 --widths 8 16 24 32 48 --steps 8000
python experiments/independent_heldout/run.py --smoke --out runs/heldout_smoke
python experiments/generalization/pilot.py --task BreastCancer --method diva --smoke --out runs/generalization_smoke
```

Remove smoke flags for full runs; use the registered independent blocks and frontier cells. Earlier fixed-reference results are development evidence; the current baseline implementation is protocol-compatible rather than a historical source snapshot.

## Characterization

Use `experiments/complexity_characterization/shared/` as the execution directory for frozen T1–T3 launchers. Shared code links reference the repository's single model source. The adjacent functional-complexity, uncertainty, evidence-content and sequential-adaptation rooms contain reports and relevant analysis entry points. Original per-run configurations remain in the shared execution layout. Some analyses need externally retained audited CSVs and checkpoints.

## AWN and inference

```sh
CAMPAIGN="$PWD/runs/awn_reference"
mkdir -p "$CAMPAIGN/reference"
cp -r experiments/awn_comparison/adapter/source "$CAMPAIGN/source"
git clone https://github.com/nec-research/Adaptive-Width-Neural-Networks.git "$CAMPAIGN/reference/awn"
git -C "$CAMPAIGN/reference/awn" checkout --detach 8f9b23648678990dda9c46d2845d06d14c8431e1
python experiments/inference/benchmark.py --campaign "$CAMPAIGN" --block 1 --smoke --out runs/inference_smoke
```

Run the full inference benchmark over blocks 1–5 without smoke. For the quality-matched AWN study use `experiments/awn_comparison/extension/run.py` and its locked validation-only selection protocol. Historical shorter-budget records are retained without superseded executable variants.

These instructions replace previous directory layouts; the reorganization itself has not been rerun as a full experimental campaign.

## Confirmatory follow-up P1–P3

These campaigns used Python 3.12, PyTorch 2.10.0 CPU, requirements.txt, and one CPU thread. Prepare CAMPAIGN as above. Use separate output directories. Consult the frozen study protocols for complete matrices, source pins and seed schedules. Historical workflow files are no longer active; use documented local entry points.

```sh
python experiments/contribution_isolation/run.py run --phase smoke --arm awn_c --config a100_leaky_relu --campaign "$CAMPAIGN" --out runs/p1_smoke
python experiments/real_data_validation/run.py --phase smoke --task BreastCancer --method rcl --epsilon .15 --campaign "$CAMPAIGN" --out runs/p2_smoke
python experiments/complexity_frontier/run.py --phase smoke --arm rcl --epsilon .15 --campaign "$CAMPAIGN" --out runs/p3_smoke
```

P1: development matrix then lock then independent confirmation and summarize; retain the original lock from run 47056063353. P2: use the complete registered 460-cell matrix; original run 47061077564 plus recovery 47091819011 and final merge 47092340136. P3: run all four arms and targets over five independent synthetic blocks, then summarize. No test-driven selection. Historical Actions run IDs are provenance, not instructions to rerun deleted workflows. Do not count recovery attempts as new scientific studies. See the [historical evidence map](https://github.com/fthyco/RCinNNs/blob/9f7fa71812886413872044fddb299fafa56c91e1/experiments/EVIDENCE_MAP.md) for artifact provenance and overlap exclusions.

## Read-only evidence validation

Run from the experiment checkout:

```sh
python -m unittest discover -s tests -v
python verify.py
python experiments/audit_confirmation_overlap.py
```

The audit checks the protected tracked blobs, archived summary/lock hashes, registered counts and MC1 lock identities without rewriting any records. It does not regenerate missing raw artifacts or repeat training. The historical integration audit remains a record of its original checkout.

## Durable artifact backup

From an authenticated GitHub CLI installation, use Python 3.11+ to download original ZIP bytes outside the checkout:

```sh
gh auth status
python experiments/archive_artifacts.py --out "$HOME/RCinNNs-evidence"
```

The helper lists repository artifacts (or selected runs using repeated `--run`), checks available provider SHA-256 digests and ZIP CRCs, saves an inventory, and explicitly reports expired/failed items. Existing archives are not overwritten. No model runs or workflow files are created. Back up the resulting directory separately; a GitHub artifact index is not a permanent archive.

On 5 December 2026 the eight confirmation summary ZIPs were downloaded and checked byte-for-byte against recorded/provider SHA-256 digests:

| Study | Artifact ID | SHA-256 |
|---|---:|---|
| P1 | 15696815874 | f7ddf5677ec4d54669ccd4b955bf2024919afe3436668cf044c60a3738c2fe7f |
| P2 | 15712530161 | e98b7126d8910ed541556b0ee70892cd73bcaeca1ff61a75892c1204d223a721 |
| P3 | 15712063558 | 3f2d600a42b3b2bd07e7b1427cce9a0fb15095d2d5d368d06883313efd3613c8 |
| IW1 | 15732549650 | 1838c799604b3c64e4a1eb190d5601203c759ac27cf1735d48cb23c0e57c5b3f |
| BP1 | 15734273364 | 359fcf4dafb5f06ff4c359401873570cf21550e99b94f6737aa3d167b360bf7a |
| RT1 | 15744457477 | 050d53db06e1f2f21b9e9e2f4074c641633f3279b49c75fe41062a12cd5dae0f |
| CS1 | 15744256241 | 1834ab5ab415e510ed68555db1fc5c1373936be745ea6d3826d6cc8f3ae1abf8 |
| MC1 | 15750358606 | 71a2b7e43b24525e654322c87860236937535f6b012adb83cc18afd531cdf87c |

These verified summary ZIPs were exported for external backup; they are not stored in this Git tree. The full raw trajectory/checkpoint archive remains a separate task.

Exact duplicate Git blobs in historical run/test configurations are intentionally retained where distinct paths describe different run identities. Git already stores identical blob content once. Do not replace independent run records by symlinks or remove their provenance solely because their configuration bytes match.

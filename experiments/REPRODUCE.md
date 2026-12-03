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

These campaigns used Python 3.12, PyTorch 2.10.0 CPU, requirements.txt, and one CPU thread. Prepare CAMPAIGN as above. Use separate output directories. Consult the frozen protocols and original workflow files for complete matrices, source pins and seed schedules.

```sh
python experiments/contribution_isolation/run.py run --phase smoke --arm awn_c --config a100_leaky_relu --campaign "$CAMPAIGN" --out runs/p1_smoke
python experiments/real_data_validation/run.py --phase smoke --task BreastCancer --method rcl --epsilon .15 --campaign "$CAMPAIGN" --out runs/p2_smoke
python experiments/complexity_frontier/run.py --phase smoke --arm rcl --epsilon .15 --campaign "$CAMPAIGN" --out runs/p3_smoke
```

P1: development matrix then lock then independent confirmation and summarize; retain the original lock from run 47056063353. P2: use the complete registered 460-cell matrix; original run 47061077564 plus recovery 47091819011 and final merge 47092340136. P3: run all four arms and targets over five independent synthetic blocks, then summarize. No test-driven selection. Original CI workflow triggers target their research branches, not experiment; do not rerun the historical recovery workflows as if they were new scientific studies. See EVIDENCE_MAP.md for artifact provenance and overlap exclusions.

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

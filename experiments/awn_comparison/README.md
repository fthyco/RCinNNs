# Tss matched-quality pilot

Estimate the difference in physical connections between stable DIVA and the pinned AWN MLP at similar realized marginal predictive NLL on independently sampled SpiralHard blocks. This exploratory pilot uses two paired (data, model) seeds, (14001001, 42) and (14001002, 123). Each arm gets one configuration and 8,000 updates with the same batches and validation at each 400th update. Equal update counts do not imply equal training cost.

Use the stable training path at c42ca65 with target .15 and the archived parity-tested AWN adapter at its native classification ELBO settings. Supply the extracted targeted campaign containing the adapter and its upstream sources. The runner checks their SHA256 hashes. The AWN observation count and the common training size are both 2,048. Both models have three hidden layers. Physical connections count allocated dense weights, excluding biases, with one output for DIVA and two for AWN.

For each block, select a checkpoint pair for each validation marginal NLL target (.15, .30, .50). Require both individual deviations from target and the pairwise gap to be at most .015 nats. Among eligible pairs, minimize maximum target deviation, then pairwise gap, then DIVA and AWN update indices. Selection never uses capacity or test scores. Write the selection to disk before scoring on an independent test set. Audit the same three inequalities on test, and retain every missed match. Separately report both terminal test scores for every block. These tolerance checks are descriptive, not statistical equivalence tests. Do not interpret unmatched endpoint capacity as a matched saving.

Run from the branch checkout using a Python environment with CPU-capable PyTorch and the stable numeric dependencies:

```bash
python experiments/awn_comparison/pilot.py --campaign ../targeted --out runs/tss-01 --data-seed 14001001 --model-seed 42
python experiments/awn_comparison/pilot.py --campaign ../targeted --out runs/tss-02 --data-seed 14001002 --model-seed 123
```

Each invocation requires a new output directory. A completed run contains protocol.json (settings, source identity, software and split fingerprints), selection.json (all validation checkpoints and decisions), results.json (test scores and stage durations), and the native DIVA trace. An interrupted directory can be retained and rerun under a fresh output name. Durations include validation and checkpoint capture and are descriptive. DIVA scores marginal NLL using 128 validation and 256 test draws. AWN scores its two-logit prediction directly.

## Second AWN prior setting

The upstream SpiralHard grid lists theta_prior_scale values 1 and 100. The first two blocks use the archived default of 1. For a sensitivity pilot, run scale 100 on two fresh blocks, (14001003, 456) and (14001004, 789), using the same matching rules and stable DIVA target .15. Keep these results separate from the first pilot. Comparisons across the two cohorts cannot isolate the effect of prior scale because the blocks also change.

```bash
python experiments/awn_comparison/pilot.py --campaign ../targeted --out runs/tss-03 --data-seed 14001003 --model-seed 456 --awn-prior-scale 100
python experiments/awn_comparison/pilot.py --campaign ../targeted --out runs/tss-04 --data-seed 14001004 --model-seed 789 --awn-prior-scale 100
```

## Running from a GitHub checkout

The two campaign adapter files used by the pilot are included under `adapter/source` with their original checksums. To build the input directory without the earlier campaign archive, obtain the upstream AWN repository at the exact research revision below. Run from the DIVA checkout in Bash:

```bash
campaign_dir=$(mktemp -d)
mkdir -p "$campaign_dir/reference"
cp -r experiments/awn_comparison/adapter/source "$campaign_dir/source"
git clone https://github.com/nec-research/Adaptive-Width-Neural-Networks.git "$campaign_dir/reference/awn"
git -C "$campaign_dir/reference/awn" checkout --detach 8f9b23648678990dda9c46d2845d06d14c8431e1
python experiments/awn_comparison/pilot.py --campaign "$campaign_dir" --out runs/replay-01 --data-seed 14001001 --model-seed 42
```

The runner verifies the adapter and five upstream source files before training. See the upstream repository for AWN's research-use license. The preliminary 400-update execution is preserved in `evidence/smoke`. It used the earlier runner recorded in its protocol and is excluded from all four full-budget blocks.

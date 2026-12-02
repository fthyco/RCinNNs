# E10 — independent held-out evaluation protocol

## E10 — independent held-out confirmation
Status: COMPLETED, smoke and 20/20 full cells. See [RESULTS.md](RESULTS.md) and [run 46875077736](https://github.com/fthyco/RCLinNNs/actions/runs/46875077736). Raw durable archive remains open.
- Five independent paired SpiralHard blocks. Same class geometry and noise as development; independent RNG streams for train/validation/test, 7200/800/2000 points, balanced classes. Train-only normalization. Model seeds 42,123,456,789,1000 assigned one per data block; report variation across paired blocks, not isolated seed effects.
- Frozen Stable algorithm: 8000 updates, epsilon .15, joint risk .01, original audited proposals and optimizer. No changes to source code. Fixed Bayesian widths 24 and 32 (historical G73 runner), deterministic 24-wide MLP at historical selected lr .003; all use 8000 updates, shared data and batch-index schedule. These are preselected reference cells, not proof of optimally tuned baselines. Equal updates are not equal compute.
- Test data generated only after final training and final parameter hash; never passed to training. No checkpoint selection by test; 256 MC evaluation draws for Bayesian models. No post-test hyperparameter changes in this confirmatory cohort.
- Run smoke first (20 updates, block 0, four methods). Smoke is engineering only, not evidence. Verify source and split fingerprints, parity of Stable training procedure except data, no parameter change during test, complete JSON, all failures recorded. Fix engineering errors before full run, and record any protocol revision before looking at full test outcomes.
- Execute full 20 cells. Keep raw development records, held-out metrics, hash and environment, failures and risk counts; record training/validation and test conditional NLL, marginal NLL, accuracy, Brier, ECE, balanced accuracy, information KL, expected/physical connections, work proxy and measured time where available. Risk N/A for fixed baselines; deterministic KL N/A. Report paired per-block differences and uncertainty intervals, all failures, no selective exclusions, no universal superiority claim. Small n limits inference. If results used for tuning, they become development data and need a new untouched cohort.
- The wrapper captures the final in-memory model from the original runners; integration/smoke must confirm restored width law and no inadvertent changes. Full results and aggregate analysis recorded in RESULTS.md; raw durable archive remains required.
- Command from clean checkout with Stable dependencies:
  `python verify.py`
  `python experiments/independent_heldout/run.py --smoke --out runs/e10_smoke`
  `python experiments/independent_heldout/run.py --out runs/e10_confirmatory`
  Do not overwrite outputs. Historical raw checkpoints are not assumed recoverable.


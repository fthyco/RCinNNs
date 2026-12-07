# Baseline comparisons

| Contrast (A vs B) | Pairs | Both feasible | A lower NLL | Mean NLL A−B | Geometric work A/B | Mean same-definition joint KL difference |
| --- | --- | --- | --- | --- | --- | --- |
| fixed_warm_vs_fixed_restart | 10 | 10 | 5 | -0.012202 | 1.0000 | — |
| retain_vs_optimizer_reset | 10 | 10 | 0 | +0.011876 | 1.0291 | +26.525 |
| retain_vs_restart | 10 | 10 | 10 | -0.015165 | 0.6486 | -160.025 |
| retain_vs_fixed_warm | 10 | 10 | 7 | -0.012468 | 0.7616 | — |
| retain_vs_frozen | 10 | 10 | 7 | -0.000841 | 1.7820 | -12.836 |

Fixed Bayesian KL is parameter KL only; it is never subtracted from DIVA joint KL. Fixed restart uses identical architecture, prior, update budget and stage data as fixed warm. Ordinary warm-start benefit cannot be attributed to structural information. Interrupted-run total elapsed time is unavailable.


## T1.C — Fixed Bayesian reference, 16 units per hidden layer

Identical historical section consolidated into [the canonical report](../functional_complexity/results/RESULTS.md). [Original complete snapshot](https://github.com/fthyco/RCinNNs/blob/9f7fa71812886413872044fddb299fafa56c91e1/experiments/complexity_characterization/results/baseline_comparisons.md).

### oscillatory

Identical historical section consolidated into [the canonical report](../functional_complexity/results/RESULTS.md). [Original complete snapshot](https://github.com/fthyco/RCinNNs/blob/9f7fa71812886413872044fddb299fafa56c91e1/experiments/complexity_characterization/results/baseline_comparisons.md).

### teacher

Identical historical section consolidated into [the canonical report](../functional_complexity/results/RESULTS.md). [Original complete snapshot](https://github.com/fthyco/RCinNNs/blob/9f7fa71812886413872044fddb299fafa56c91e1/experiments/complexity_characterization/results/baseline_comparisons.md).

# T2 independent confirmation increment

Identical historical section consolidated into [the canonical report](../uncertainty_distribution/results/RESULTS.md). [Original complete snapshot](https://github.com/fthyco/RCinNNs/blob/9f7fa71812886413872044fddb299fafa56c91e1/experiments/complexity_characterization/results/baseline_comparisons.md).

## Fixed Bayesian reference (width 16 each layer)

Identical historical section consolidated into [the canonical report](../uncertainty_distribution/results/RESULTS.md). [Original complete snapshot](https://github.com/fthyco/RCinNNs/blob/9f7fa71812886413872044fddb299fafa56c91e1/experiments/complexity_characterization/results/baseline_comparisons.md).

# T3 evidence-quality and structural-information reset increment

Identical historical section consolidated into [the canonical report](../sequential_adaptation/results/RESULTS.md). [Original complete snapshot](https://github.com/fthyco/RCinNNs/blob/9f7fa71812886413872044fddb299fafa56c91e1/experiments/complexity_characterization/results/baseline_comparisons.md).

## Structural reset

Identical historical section consolidated into [the canonical report](../sequential_adaptation/results/RESULTS.md). [Original complete snapshot](https://github.com/fthyco/RCinNNs/blob/9f7fa71812886413872044fddb299fafa56c91e1/experiments/complexity_characterization/results/baseline_comparisons.md).

## Existing paired sequential reanalysis

Identical historical section consolidated into [the canonical report](../sequential_adaptation/results/RESULTS.md). [Original complete snapshot](https://github.com/fthyco/RCinNNs/blob/9f7fa71812886413872044fddb299fafa56c91e1/experiments/complexity_characterization/results/baseline_comparisons.md).

# T2.D — Fixed Bayesian reference

Identical historical section consolidated into [the canonical report](../uncertainty_distribution/results/RESULTS.md). [Original complete snapshot](https://github.com/fthyco/RCinNNs/blob/9f7fa71812886413872044fddb299fafa56c91e1/experiments/complexity_characterization/results/baseline_comparisons.md).


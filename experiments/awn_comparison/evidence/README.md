# First four independent SpiralHard pilot blocks

Eight trajectories completed with 8,000 updates each. The two methods shared the same 2,048 training, 1,024 validation and 4,096 test cases within each block. The two cohorts used different data and model seeds as well as different AWN prior scales.

## Primary matched-quality result

Of 12 block-by-target comparisons (four blocks, three dependent targets each), one met the validation rule and zero also met it on the independent test set. A matched test capacity saving cannot be estimated from these blocks.

In tss-04 at target 0.15, the selected steps were DIVA 7,200 and AWN 6,800. Validation marginal NLL was 0.155019 and 0.154607. Test marginal NLL was 0.137893 and 0.157126, an absolute gap of 0.019233 against the prespecified tolerance of .015. These checkpoints used 683 and 26,973 physical connections respectively.

## Terminal checkpoints

Each column below describes the final update, regardless of quality matching.

| Block | AWN prior scale | DIVA test NLL | AWN test NLL | DIVA connections | AWN connections |
|---|---:|---:|---:|---:|---:|
| tss-01 | 1 | 0.1346 | 0.6941 | 576 | 108342 |
| tss-02 | 1 | 0.1281 | 0.6932 | 799 | 108342 |
| tss-03 | 100 | 0.1316 | 0.3086 | 664 | 62828 |
| tss-04 | 100 | 0.1401 | 0.0894 | 557 | 25652 |

Each block directory contains all 20 validation checkpoint records per method, the selection, the test outcomes, the frozen settings, split fingerprints, and the compressed native DIVA training trace. In blocks 01 and 02 the archived AWN initializer used its default theta prior scale of 1. All four DIVA traces passed the step risk and finite ranking audits. See the parent directory for the runner and matching rule.

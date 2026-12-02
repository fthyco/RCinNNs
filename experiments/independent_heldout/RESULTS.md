# E10 independent held-out results (2026-12-02)

Executed GitHub Actions run: https://github.com/fthyco/DIVA/actions/runs/46875077736
Execution commit: ff8c62eb8cd7a318596838e70f9030b22742bbb5
Stable pin: c42ca65d3586e04faf03a45e808c56c40e09fa56

Smoke and 20/20 full cells succeeded. All 21 artifacts downloaded; 20 heldout.json records read. The four methods have identical train/validation/test fingerprints within each of five independently generated paired blocks. Test scores are for final models. The initial workflow failed at Python setup on Ubuntu 26.04, before any training; retry pinned Ubuntu 24.04.

## Endpoint means (n=5 paired data blocks)
Accuracy as percent; NLL natural-log units. Physical connections exclude biases; KL is latent+weighted parameter for DIVA and parameter-only for fixed Bayesian. MLP KL and fixed reference risk are N/A.

| Method | Test accuracy % | Marginal test NLL | Conditional test NLL | Joint/parameter KL | Physical connections | Expected connections | Train conditional <=.15 | Test conditional <=.15 (descriptive) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DIVA | 92.64 | .135292 | .136694 | 2130.738 | 1340.4 | 1158.697 | 5/5 | 4/5 |
| Fixed Bayesian 24 | 92.60 | .134452 | .135865 | 2408.679 | 1224 | 1224 | 4/5 | 4/5 |
| Fixed Bayesian 32 | 93.59 | .121759 | .125014 | 2672.061 | 2144 | 2144 | 5/5 | 5/5 |
| Fixed MLP 24 | 92.22 | .126988 | .126988 | N/A | 1224 | 1224 | 3/5 | 3/5 |

## Per-block test endpoints
| Block | DIVA acc/NLL | Bayes24 acc/NLL | Bayes32 acc/NLL | MLP24 acc/NLL |
|---|---|---|---|---|
| 0 | 92.00/.143225 | 91.20/.153591 | 92.70/.118163 | 95.25/.087152 |
| 1 | 91.15/.159153 | 93.25/.130504 | 92.85/.136929 | 95.00/.085953 |
| 2 | 94.20/.110434 | 93.50/.123635 | 94.30/.122735 | 87.00/.210803 |
| 3 | 94.70/.124742 | 93.70/.123723 | 93.95/.117353 | 89.30/.161357 |
| 4 | 91.15/.138904 | 91.35/.140807 | 94.15/.113618 | 94.55/.089672 |

## Paired uncertainty
DIVA minus reference, descriptive two-sided 95% paired t intervals with 4 df; not equivalence tests or multiplicity-adjusted inference.
| Reference | Marginal NLL difference [CI] | Accuracy difference in percentage points [CI] |
|---|---|---|
| Bayes24 | +.000840 [-.019785,.021464] | +.04 [-1.552,1.632] |
| Bayes32 | +.013532 [-.006601,.033665] | -.95 [-2.754,.854] |
| MLP24 | +.008304 [-.083771,.100380] | +.42 [-6.297,7.137] |

DIVA 40,095 recorded step risk checks, zero violations, max risk .007721602. No risk guarantee outside checked boundaries. Mean recorded training-run wall duration (includes evaluation and audited proposals for DIVA): 53.84s DIVA, 34.32s Bayes24, 39.23s Bayes32, 6.70s MLP24; different hosted jobs, not controlled runtime superiority tests. Work proxy DIVA 2.746B training +3.465B proposals; fixed Bayesian 7.520B/13.173B; deterministic .313B. Accounting differs, not equal compute.

## Interpretation
DIVA is competitive on independent SpiralHard samples and met the empirical training constraint in 5/5 blocks. Compared to Bayes24 it has almost identical mean predictive performance and 11.5% lower mean information cost, but 9.5% more physical connections on average. Compared to Bayes32 it uses 20.3% less information cost and 37.5% fewer physical connections, with .95 percentage-point lower mean test accuracy and higher NLL. The paired intervals cross zero for all three predictive comparisons: neither superiority nor equivalence established. Fixed MLP has lower mean marginal NLL and much lower recorded time. No real-data, AWN, or architecture-generalization claim follows. The test threshold is descriptive; the actual predictive constraint concerns training conditional NLL.

Artifacts: run page above; each cell has a full JSON and heldout.json. Preserve artifacts in the final evidence archive before retention expiry; this report alone does not replace raw records. E10 is complete for this scope; no test-driven tuning or repeated selection. Future paper integration should retain unfavorable outcomes.

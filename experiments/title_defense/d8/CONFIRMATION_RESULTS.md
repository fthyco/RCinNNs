# D8 Adult — confirmation closure (2026-12-15)

Run [49422781371](https://github.com/fthyco/RCinNNs/actions/runs/49422781371), execution commit 39d71c731d5f2eed2438db06a2026b632285d86a, lock 2957736c461c878ce96f80bff42432b3ec129a0c. Workflow success; scientific classification **not_confirmed** under the registered criterion. All 30 fits complete; all 20 contrasts quality-matched. No exclusions or replacement fits. Epsilon .35, 8000 updates, same D6 learner and locked data cache.

| Control | Composite successes | Nominal Wilson 95% | Median TV [bootstrap 95%] | Nominal p | Holm p | Median delta K [bootstrap 95%] | Offset cases |
|---|---:|---|---|---:|---:|---|---:|
| Uniform | 7/10 | .397–.892 | .149451 [.034574,.333289] | .171875 | .34375 | +.579199 [-.188788,3.827832] | 0/10 |
| Shuffled | 7/10 | .397–.892 | .209230 [.031480,.340125] | .171875 | .34375 | +.075436 [-4.701639,2.065507] | 0/10 |

Both-control successes 6/10, nominal Wilson [.312674,.831820]. Raw TV exceedances identical to composite success (14/20). Full lower joint KL: 3/10 vs Uniform, 4/10 vs Shuffled; lower KL with more expected connections: 1/10 and 0/10. Median delta latent KL -.355733 and -.231584; median delta active-weight KL +.934932 and -.370700; median delta expected connections +.417920 and -.154284. Mean delta joint KL +1.043970 and -5.237456 (means and medians differ). No offset cases in either contrast. Train conditional NLL range [.310325,.319615], test marginal NLL [.310900,.323113], max absolute paired test gap .004263140354. 240570 risk checks, zero reported violations, max risk .009944112394.

Independent endpoint audit: ZIP hash matches provider; checked all 30 distinct block/arm identities, seed/split, epsilon, update budget, completion, data fingerprints against original locked manifest, normalization of 3x96 width laws, KL additivity, test scoring and risk. Recomputed all primary contrasts and secondary reported statistics, paired medians and 20000 block-bootstrap replicates. No independent replay or audit of every raw training trace. Nominal inference conditional on seed-block model and fixed finite corpus, not independent population sampling.

Artifact 16824684833, ZIP SHA256 22539576aec2161eb70be6b033ab652cfb84669d99dc0aaf836df279f6d1876e; endpoints.json SHA256 31cc7dd59ba2e376d249daf3d64f8555c903e54d67ab60a8617abf462e8a4b4c; summary.json SHA256 f7f980567f3f1c51d2a61e5e8ce9cc8eaf8cdfc588a44355830276712fb045e3. Raw per-fit artifacts retained on run, subject to provider retention.

Interpretation: frequent structural differences at matched predictive quality on a larger task, but neither comparison meets the registered confirmatory threshold. D6 information-economy offset pattern does not recur. No claim of absence of structural effect, universality, causal effect of sample size, or general information-economy benefit. Keep D6 and prospective D8 separately reported. Publish negative confirmation as registered. No further training authorized; stable unchanged.

# Harder predictive demand frontier — development results

Run [47878621570](https://github.com/fthyco/RCinNNs/actions/runs/47878621570), source 4984174a36c5452b750b46c7e7d331305f577bfd. All 16 jobs succeeded. All 16 ZIPs downloaded; SHA-256 matched provider; unique full task/family/width grid, six checkpoints per record, 8000 steps each, block0 seed61060000 split20261700, no test scored. Recomputed all feasibility flags and verified within-task identical fingerprints and common original feature/label fingerprints. Digits9Strict train/val positive counts 115/1149 and 29/288; DigitsParity 589/1149 and 136/288. Parity train hash d56b4a59ebdc41942efe8ee6ced190b2277b46e9641c07be5f5bc8abda519271; validation 09bb356c16af9864c422741e720ce64f178c2d7a9da82ec6229ec7e822f3bb72. Full verified JSON SHA256 3cf719e928b57349593f6d797162f16b57e45f71bcd5e0b002000462317f0f91. No retraining or independent reconstruction of training state. Fixed-width development only, excluded from D7 confirmation.

| Task | Family | Width | Train conditional NLL | Validation marginal NLL | Weight KL | Final multiplier | Joint feasible | First jointly feasible recorded step |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Digits9Strict | CNN | 1 | .07407439 | .18220444 | 131.43732 | 100 | no | — |
| Digits9Strict | CNN | 2 | .04215638 | .05593812 | 143.11221 | 1 | yes | 2000 |
| Digits9Strict | CNN | 4 | .04541248 | .05426360 | 161.24399 | 1.01284 | yes | 1200 |
| Digits9Strict | CNN | 8 | .04470923 | .05627691 | 215.72588 | 1.17447 | yes | 400 |
| Digits9Strict | Attention | 1 | .05064852 | .07487058 | 303.30586 | 1.00074 | no | — |
| Digits9Strict | Attention | 2 | .04756641 | .04977886 | 394.93446 | 2.31609 | yes | 1200 |
| Digits9Strict | Attention | 4 | .05197764 | .06353592 | 534.73854 | 2.33987 | no | — |
| Digits9Strict | Attention | 8 | .04176445 | .06205679 | 593.75682 | 2.20335 | yes | 1200 |
| DigitsParity | CNN | 1 | .26147729 | .32121836 | 124.10041 | 100 | no | — |
| DigitsParity | CNN | 2 | .12452893 | .11585497 | 197.36817 | 1 | yes | 2000 |
| DigitsParity | CNN | 4 | .09855919 | .08775727 | 279.91182 | 1 | yes | 400 |
| DigitsParity | CNN | 8 | .11178533 | .09582720 | 331.46661 | 1 | yes | 400 |
| DigitsParity | Attention | 1 | .12609766 | .28841354 | 397.94805 | 1 | no | — |
| DigitsParity | Attention | 2 | .12194230 | .24912582 | 441.99303 | 1 | no | — |
| DigitsParity | Attention | 4 | .14288660 | .17555833 | 623.44412 | 1.37275 | no | 1200 |
| DigitsParity | Attention | 8 | .14675220 | .16394703 | 779.32469 | 1.24469 | yes | 4000 |

9/16 jointly feasible at endpoint (5 strict, 4 parity). For CNN, width1 fails training at every recorded checkpoint on both tasks, multiplier100; width2 is the smallest tested final-feasible symmetric width, not a proven global minimum. For Attention, parity width1/2 satisfy training constraint at endpoint but fail validation; width4 meets both at 1200/2000 and fails validation at endpoint; width8 barely meets validation ceiling .165 at endpoint. Strict one head achieves train constraint at 2000/4000/6000 but fails validation at every checkpoint; final train misses by .00064852. This is a capacity-related generalization gap, not proof of training infeasibility or structural necessity. The controller sees conditional train NLL only, so it has no direct validation signal; a large train-validation gap may legitimately fail to induce growth. Do not change controller to use validation labels or claim that parity demands eight heads mathematically. Nonmonotonic width results (including strict attention4) and single initialization imply optimization uncertainty. 

Recommendation for author review: CNN parity is the cleanest training-demand stress test, attention strict is a complementary boundary case, attention parity is a generalization-demand stress test. If testing adaptation, preserve both tasks, priors, objective, constraints, no forced growth, .1/.5 and Full/Uniform/Shuffled; use development only and compare to fixed-width reference trajectories, including train vs validation feasibility separately. Before treating attention as genuinely capacity-limited under the learner's objective, a separately predeclared tighter train-only target could be screened using fixed models; no guarantee of joint feasibility. Do not automatically launch a new experiment or change the objective. Stable untouched. 

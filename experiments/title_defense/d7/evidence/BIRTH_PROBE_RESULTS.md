# Capacity and birth diagnostic — development results

Run [47871458266](https://github.com/fthyco/RCinNNs/actions/runs/47871458266), source c0da10e20dc3af501daf2dcfa305bfb9f5c689fa. Both jobs successful. Downloaded and verified both ZIP SHA256 against provider: CNN 16083925402 14079b866136c30618642b5d3ca420a68008902ac113ffc97c43f3cb130e68d7; Attention 16083541037 eaf70d290020c69560c62190e12f2a9697373e7ec01779db737f1fdb206ba283. Identical train/validation fingerprints, complete records, test_scored=false. Six fixed references and four continuations, one development split, no confirmation count. Fixed structural laws deliberately deterministic; no latent KL or adaptive risk claim. 

| Family | Fixed width | Train conditional NLL at 1200 | Val marginal NLL | Weight KL | Parameters |
|---|---|---:|---:|---:|---:|
| CNN | 1,1 | .115967 | .146831 | 74.068162 | 25 |
| CNN | 2,2 | .091005 | .093981 | 123.460113 | 67 |
| CNN | 4,4 | .078434 | .076474 | 215.142406 | 205 |
| Attention | 1 | .092203 | .101649 | 264.313242 | 161 |
| Attention | 2 | .104520 | .087277 | 373.499793 | 289 |
| Attention | 4 | .115791 | .084323 | 509.921531 | 545 |

All six meet .15 train and .165 validation ceiling. Larger capacity improves marginal validation NLL, but not monotonically conditional train NLL (attention) or information economy. Smallest sufficient is not proven globally optimal. 

| Family | Continuation | Train NLL at 800 | Val NLL at 800 | Weight KL at 800 | Train NLL at 1200 | Val NLL at 1200 | Weight KL at 1200 | Final multiplier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CNN | keep 2,2 | .096087 | .103710 | 133.875674 | .091005 | .093981 | 123.460113 | 1 |
| CNN | birth01 | .096104 | .103668 | 383.322417 | .090806 | .088509 | 241.017539 | 1 |
| CNN | birth_prior | 2.514955 | .324678 | 133.875674 | .103341 | .076130 | 176.790169 | 71.256398 |
| Attention | keep 1 | .094444 | .112178 | 284.528204 | .092203 | .101649 | 264.313242 | 1 |
| Attention | birth01 | .094437 | .112107 | 515.899096 | .093443 | .101904 | 370.194480 | 1 |
| Attention | birth_prior | 1.679707 | .297432 | 284.528204 | .097518 | .094494 | 354.067447 | 27.857297 |

New coordinates 138 CNN and 128 Attention; original birth cost 249.4467428331783 and 231.3708919032378 nats; prior birth zero; shared-prefix max errors 3.55e-15 and 0. Prior birth at 1200 vs original: CNN -64.22737 KL and -.012379 val NLL; attention -16.127033 KL and -.007410 val NLL; conditional train NLL worse in both but feasible. Compared to unchanged anchor, prior birth raises KL by 53.330056 and 89.754205 while decreasing val NLL by .017851 and .007155 respectively. No domination of keep under both criteria. Controller reacts strongly to initial noise: prior birth final multiplier 71.256398/27.857297, original and keep 1. Effect of initialization includes induced controller feedback; not isolated evidence that zero initial KL alone caused final improvement. Continued training of original birth CNN improves validation slightly vs keep, attention does not. Prior birth benefit observed with equal continuation budget and all weights learning; does not demonstrate actual adaptive admission advantage. No independent repeated seeds, no test scoring.

Decision: preserve D7 negative primary outcome. Do not deploy sigma1 as default. If author approves next diagnostic, use intermediate newborn scales .3 and .5 with exact prior unchanged (native KL per newborn coordinate .748973 and .318147 nats respectively), same anchor and 400 updates, record the immediate conditional NLL shock and final tradeoff; reuse existing .1/1/keep outcomes. For causal attribution, additionally compare controller frozen to matched keep schedule, but only if needed to distinguish initialization from feedback. No automatic launch. Current .15 predictive target already slack at small widths; tighter target is a different experiment, must be based on development feasibility and pre-registered. No changes to stable. 

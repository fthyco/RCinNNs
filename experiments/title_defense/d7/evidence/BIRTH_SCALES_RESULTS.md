# Intermediate newborn scales — development results

Run [47873723996](https://github.com/fthyco/RCinNNs/actions/runs/47873723996), source 874af4c863c73451d9d508967bf53a941f19b696. Both jobs succeeded. Independently downloaded and verified both ZIP digests (Attention 16084791679 SHA256 75abec196b0e470e7ad8efdb548a649f5ed316106706b53ac32d081c972b4fde; CNN 16082524156 SHA256 858903e90ca97f91405be801d7f353539c3dc2718c1ead6ea61faf1d6328c619). Reused keep/.1/1 records match original verified artifacts exactly, same data hashes. Anchor checkpoint metric parity at 400/800: CNN zero; Attention max 5.68434e-14. Posterior tensor identity not independently verified (original tensors unavailable). All four new continuations complete, no test scored, analytical fresh KL and step schedules verified, all final train and validation constraints satisfied. Fixed-width development on one split, no adaptive law or risk inference, excluded from D7 confirmation.

| Family | Scale | Initial new KL | Immediate conditional train NLL | Terminal conditional train NLL | Terminal marginal val NLL | Terminal weight KL | Terminal multiplier |
|---|---|---:|---:|---:|---:|---:|---:|
| CNN | keep | 0 | .096086729 | .091004635 | .093980527 | 123.460113 | 1 |
| CNN | .1 | 249.446743 | .096104237 | .090805952 | .088508871 | 241.017539 | 1 |
| CNN | .3 | 103.358247 | .111210645 | .094482873 | .090170522 | 179.534930 | 1 |
| CNN | .5 | 43.904311 | .239554939 | .096100486 | .089641239 | 172.882041 | 1 |
| CNN | 1 | 0 | 2.514955479 | .103340710 | .076130367 | 176.790169 | 71.256398 |
| Attention | keep | 0 | .094443714 | .092203236 | .101649019 | 264.313242 | 1 |
| Attention | .1 | 231.370892 | .094436607 | .093442789 | .101904308 | 370.194480 | 1 |
| Attention | .3 | 95.868519 | .097429198 | .098236775 | .102242699 | 328.676020 | 1 |
| Attention | .5 | 40.722839 | .152591327 | .102649512 | .098467397 | 316.553663 | 1 |
| Attention | 1 | 0 | 1.679707356 | .097517759 | .094494448 | 354.067447 | 27.857297 |

Scale .5 reduces final weight KL relative to .1 by 28.269934% CNN and 14.489902% Attention; val NLL change +.001132368 and -.003436911 respectively. Among expanded candidates with terminal multiplier1, .5 has lowest KL in both and dominates .3 on terminal marginal val NLL and KL, not on immediate conditional NLL shock or terminal conditional NLL. .3 keeps immediate train conditional NLL <=.15 for both; .5 temporarily exceeds target in both, but all four new candidates meet it at step900 and terminal. .5 multiplier at 900/1000 CNN 1.923298/1.356848; Attention 2.276881/1.654310; feedback not absent even though final multiplier1. Prefix error <=3.553e-15 from grow, zero change from replacing scale with intermediate value. Both .5 candidates cost more than keep, with marginal val NLL improvement only .004339288/.003181622. No evidence of necessity of growth for target .15. No globally optimal scale claim, no isolated causal attribution to initial KL rather than noise/controller feedback.

Recommendation for author review: .5 candidate when temporary predictive shock is allowed; .3 is conservative candidate for preserving immediate feasibility. Do not change default based on one fixed-width development split. The next informative check, only if approved, is an adaptive development comparison of original .1 vs .5 (optionally .3 if immediate feasibility is essential), preserving joint objective, prior, risk, and proposal mechanics; log fresh allocation KL, actual structural gradients, predictive shock, posterior entropy and paired Full/control TV. Need apply fresh-coordinate initialization consistently both to actual resizing and disposable proposal copies, leave restored coordinates unchanged. Do not force head growth, or rerun confirmation merely to obtain larger TV. No additional run launched. Stable untouched.

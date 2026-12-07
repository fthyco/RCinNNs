# Adaptive demand development — three-case screen results

Run [47883875253](https://github.com/fthyco/RCinNNs/actions/runs/47883875253), source 0a580789c9c40c6a92beec709ec14fdfe7545dce. All 18 jobs completed. Downloaded all 18 artifact ZIPs and independently verified SHA256 against provider, raw JSON hashes against endpoints, complete unique 3x2x3 grid, task/label fingerprints, identical split and seed, constraint targets, no test scoring, 360 checkpoint laws, 432 pre-update gradient probes, 342 proposal boundaries, native KL sums, feasibility flags, birth KL formula and structural gradient decomposition (max absolute discrepancy 1.8189894035458565e-12). 144342 risk checks, zero violations, max .009999979005969939. 14/18 train feasible; 9/18 validation feasible; 9/18 joint feasible. No independent training replay or posterior reconstruction. Audit summary JSON SHA256 f9bfbf661b73866af027738a2674b584d58fc558aba5374ccd29bc181970ce67. Development on one block only; excluded from D7 confirmation.

| Case | Scale | Arm | Train conditional NLL | Val marginal NLL | Joint KL | Modal width | Allocated width | Joint feasible |
|---|---:|---|---:|---:|---:|---|---|---|
| A | .1 | full | .113713 | .130978 | 230.8935 | 3,3 | 4,3 | yes |
| A | .1 | uniform | .114108 | .131859 | 230.1629 | 3,3 | 3,3 | yes |
| A | .1 | shuffled | .114226 | .131413 | 229.9605 | 3,3 | 3,3 | yes |
| A | .5 | full | .095933 | .098005 | 248.3331 | 4,2 | 4,2 | yes |
| A | .5 | uniform | .113052 | .109522 | 213.4363 | 3,2 | 3,2 | yes |
| A | .5 | shuffled | .107508 | .119726 | 221.2035 | 3,2 | 3,2 | yes |
| B | .1 | full | .056714 | .077033 | 271.9148 | 1 | 3 | no |
| B | .1 | uniform | .054621 | .080098 | 281.6640 | 1 | 3 | no |
| B | .1 | shuffled | .054655 | .080055 | 281.3076 | 1 | 3 | no |
| B | .5 | full | .038008 | .066045 | 350.5993 | 1 | 1 | no |
| B | .5 | uniform | .045238 | .048137 | 399.3399 | 2 | 4 | yes |
| B | .5 | shuffled | .045120 | .046062 | 396.3904 | 2 | 4 | yes |
| C | .1 | full | .137415 | .278880 | 359.1185 | 1 | 1 | no |
| C | .1 | uniform | .126692 | .216856 | 365.7672 | 1 | 1 | no |
| C | .1 | shuffled | .118933 | .219871 | 383.1901 | 1 | 1 | no |
| C | .5 | full | .153407 | .186993 | 347.8890 | 1 | 5 | no |
| C | .5 | uniform | .143293 | .160953 | 347.3460 | 1 | 3 | yes |
| C | .5 | shuffled | .147769 | .173043 | 341.6903 | 1 | 5 | no |

| Case | Scale | Control | Terminal TV | Mean checkpoint TV | Max checkpoint TV |
|---|---:|---|---:|---:|---:|
| A | .1 | uniform | .009295436 | .073580006 | .506978545 |
| A | .1 | shuffled | .010136973 | .074263470 | .519955620 |
| A | .5 | uniform | .498698677 | .380920953 | .512161241 |
| A | .5 | shuffled | .497762997 | .399757987 | .512878302 |
| B | .1 | uniform | .000233845 | .053840599 | .990838470 |
| B | .1 | shuffled | .000241191 | .053239111 | .990838470 |
| B | .5 | uniform | .998800672 | .400277043 | .999988161 |
| B | .5 | shuffled | .998803066 | .401502030 | .999995564 |
| C | .1 | uniform | .000903704 | .303113903 | .999999999825 |
| C | .1 | shuffled | .005779861 | .383277551 | .999999999825 |
| C | .5 | uniform | .001421319 | .145378127 | .994027826 |
| C | .5 | shuffled | .000146369 | .083965731 | .988768791 |

Mean same-state gradient contrast norms over 72 probes per case/scale:
A uniform 6.208645 ->16.766916, shuffled 6.339067 ->17.814394; B uniform 1.547056 ->8.937106, shuffled 1.609729 ->9.402930; C uniform 10.965818 ->10.184459, shuffled 11.158619 ->10.249186. Final mean marginal entropy A .032949 -> .014770, B .004582 -> .013119, C .018802 -> .007439. Strong persistent TV in A/B at .5 does not require high terminal entropy (distinct concentrated laws). C has large transient divergence but all terminal modal one, .5 does not restore persistent sensitivity. 

Interpretation: A shows persistent structural sensitivity under training and validation feasibility, but Full incurs +34.896743/+27.129557 nats vs controls while val NLL improves by .011517/.021721. Not a matched-quality information-economy success; shuffled gap exceeds .015. Fixed symmetric CNN2 has lower weight KL (197.368) and val .115855; CNN4 val .087757 and weight KL279.912. Compare tradeoffs only, native joint KL not identical to fixed weight KL. B at .5 Full reaches training target with one modal/allocated head, native KL lower by 48.740579/45.791136 nats, but validation .066045 exceeds predeclared .065 by .001045. Controls reach both ceilings with modal2; no matched-quality joint-feasible comparison. Fixed head2 meets both (.047566 train/.049779 val) with weight KL394.934; do not infer global optimality. C train-only objective does not directly constrain generalization. Full .5 validation improves from .278880 to .186993 but misses both ceilings; uniform .5 one modal head achieves both, whereas fixed one-head reference did not; fixed frontier is not a certified capacity lower bound. Do not interpret physical allocation of 3/5 as active learned head counts. 

Decision: strongest development mechanism signal is A, with B complementary structural signal but predictive limitation; C is informative negative boundary. Original D7 confirmation remains negative. Do not claim broad transfer, information economy, or validated .5 default based on one development block. If author approves, independent prespecified repeated blocks for A and B (all three arms, both scales, locked targets, no post hoc threshold revision), with train/validation/test kept distinct, test untouched until confirmatory evaluation. Need report structural sensitivity and predictive feasibility separately. No further run launched; stable untouched.

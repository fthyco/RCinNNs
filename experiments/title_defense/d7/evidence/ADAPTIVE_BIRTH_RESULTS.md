# Adaptive birth-scale development — results (not confirmation)

Corrected run [47876305500](https://github.com/fthyco/RCinNNs/actions/runs/47876305500), source da47bffc5b6102032484ea01576a9c6a7af49864. Previous run 47876248813 failed imports in all 12 jobs, no results used. All 12 corrected jobs complete, 96,228 recorded risk checks, zero violations, maximum risk .00999993054090964. Downloaded all 12 artifact ZIPs, verified provider SHA256, raw record SHA256 against endpoint, unique family/scale/arm grid, common hashes, no test scoring, 24 gradient probes, 20 trace checkpoints, 19 proposal boundaries per run. Recomputed normalization, gradient decomposition agreement (maximum absolute error 3.552713678800501e-15), direct gradient differences and analytical fresh-coordinate KL. No retraining or independent posterior tensor reconstruction. One development block, no population inference, excluded from D7 registered confirmation.

| Family | Scale | Control | Terminal TV | Mean TV over 20 checks | Peak TV (step) |
|---|---:|---|---:|---:|---:|
| CNN | .1 | uniform | .001329263 | .007643384 | .037950469 (4400) |
| CNN | .1 | shuffled | .001043402 | .008067053 | .037379961 (4400) |
| CNN | .5 | uniform | .006912003 | .011131491 | .028038386 (3600) |
| CNN | .5 | shuffled | .007620126 | .011236748 | .028968789 (3600) |
| Attention | .1 | uniform | .000133231 | .002490453 | .008032535 (7200) |
| Attention | .1 | shuffled | .005869063 | .003060233 | .008551936 (6400) |
| Attention | .5 | uniform | .008286520 | .035816250 | .640763618 (400) |
| Attention | .5 | shuffled | .002691237 | .041928315 | .764952684 (400) |

All terminal TV below .05. Higher mean checkpoint TV in four of four contrasts, higher terminal TV in three of four. Attention early effect large at step400, Full modal one versus both controls modal two, before proposals begin; by 1200 all three physical allocations one. Do not equate transient sensitivity with persistent architecture transfer.

| Family | Scale | Arm | Train conditional NLL | Val marginal NLL | Native joint KL | Physical width | Modal width |
|---|---:|---|---:|---:|---:|---|---|
| CNN | .1 | full | .046031388 | .048627831 | 125.687546 | 2,2 | 2,2 |
| CNN | .1 | uniform | .046200431 | .048993413 | 125.854517 | 2,2 | 2,2 |
| CNN | .1 | shuffled | .046115945 | .048942595 | 125.706979 | 2,2 | 2,2 |
| CNN | .5 | full | .042548261 | .045144562 | 126.001911 | 3,2 | 2,2 |
| CNN | .5 | uniform | .042341753 | .045191002 | 126.144065 | 2,2 | 2,2 |
| CNN | .5 | shuffled | .042528533 | .045138491 | 126.491371 | 2,2 | 2,2 |
| Attention | .1 | full | .082281191 | .084150994 | 203.187600 | 1 | 1 |
| Attention | .1 | uniform | .082485218 | .085328956 | 203.029827 | 1 | 1 |
| Attention | .1 | shuffled | .080887516 | .081828240 | 203.153633 | 1 | 1 |
| Attention | .5 | full | .080195833 | .080376468 | 205.093447 | 1 | 1 |
| Attention | .5 | uniform | .076491302 | .081550526 | 207.240999 | 1 | 1 |
| Attention | .5 | shuffled | .075541954 | .084134432 | 209.000906 | 1 | 1 |

All meet .15 train and .165 validation ceilings. Mean final val NLL across arms CNN .0488546 -> .0451580, Attention .0837694 -> .0820205; mean native joint KL increases 125.74968 -> 126.21245 and 203.12369 -> 207.11178. At .5 Full lower terminal KL than both controls in both families, not evidence of broad effect with only one split.

Mean L2 difference between native and same-state counterfactual weighted-KL structural gradients across 72 recorded pre-update states per family/scale: CNN uniform 1.507172 -> 3.156985, shuffled 1.243797 -> 2.764111; Attention uniform .903071 -> 6.291285, shuffled .892900 -> 6.978182. Zero (norm <1e-12) in Attention 55/72 -> 53/72 for both contrasts, none in CNN. This is same-state gradient contrast, not total update magnitude or causal mediation proof. Mean terminal marginal entropy nats CNN .01039336 -> .02295155; Attention .01637885 -> .02315459; all modal widths unchanged within each family. Full Attention entropy actually falls .00541278 -> .00138421. .5 changes early dynamics, not persistent escape from floor.

Live fresh-coordinate events: each CNN run 60 at step0 (2,2 -> 3,3), 174 at step20 (3,3 -> 5,5), total 234 fresh coordinates, raw initial KL sum 422.974912 -> 74.446440 nats. Each Attention run 256 at step20 (2 -> 4), raw sum 462.741784 -> 81.445678. These are unweighted fresh coordinate KL sums at birth, not joint objective increments. Zero fresh-coordinate proposal-copy events in all records; proposal copies can restore previously seen coordinates; so the fresh-on-copy path was inherited but not exercised on a fresh coordinate during these trajectories. Accepted proposals CNN 0/114; Attention .1 0/57, .5 2/57; first transient difference precedes proposals.

Decision: .5 is a promising change to early learning dynamics, not a remedy for architecture collapse and not yet a default. At .15 small architectures are sufficient and the cost objective favors them. The appropriate next question is whether a more demanding development task/constraint makes additional structure necessary, not how to force growth on the same slack problem. If approved, first check feasible fixed-width predictive frontier on a richer task/target and choose a registered target based on development only; then compare original vs .5 without changing objective. Do not tune on reserved test, do not erase D7 negative result. No extra runs launched. Stable untouched. 

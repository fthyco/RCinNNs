# D7 repeated-block follow-up — results

Run [47887782942](https://github.com/fthyco/RCinNNs/actions/runs/47887782942), source c302f7a1869c19b7850ea631aaba1aa1ba7ea5b6. All 120 jobs succeeded. All 120 ZIPs downloaded and SHA256 computed locally; sorted ID:SHA256 manifest fingerprint (FNV-1a64 7fe1679ac00a565f, 9239 bytes) matches provider manifest aggregate. Verified unique complete grid, internal raw JSON SHA256 for every endpoint, paired data manifests, disjoint within-run partition indices, seeds, task-specific hashes, targets, terminal test evaluation, normalized checkpoint laws, risk checks, feasibility flags, native KL sum, birth KL formula, and structural gradient decomposition. 2880 gradient probes, 2400 trace checkpoints, 2280 proposals, max gradient error 3.637978807091713e-12. No training replay. Summary JSON SHA256 ad578d11056360a30e3afcf63cb9249033a973d0d17c8d00b37f8e9df037a8ce. 120 complete; 100 train feasible, 70 validation feasible, 59 test feasible, 56 train+test feasible. 962280 risk checks, zero violations, max risk .00999999693739706. New independently generated overlapping splits of same finite Digits dataset, not external population evidence.

| Case | Scale | Arm | Train feasible | Val feasible | Test feasible | Joint feasible | Mean train NLL | Mean test NLL | Mean native joint KL |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| A | .1 | full |10|10|8|8|.115176|.132206|214.630601|
| A | .1 | uniform |10|9|8|8|.118025|.137103|207.384282|
| A | .1 | shuffled |10|9|8|8|.117407|.137353|207.792779|
| A | .5 | full |10|10|9|9|.107265|.130316|212.981362|
| A | .5 | uniform |10|9|7|7|.111273|.135391|206.166868|
| A | .5 | shuffled |10|10|7|7|.109575|.134657|208.580515|
| B | .1 | full |7|1|2|2|.046097|.088355|303.533616|
| B | .1 | uniform |8|2|2|2|.046426|.089497|297.691697|
| B | .1 | shuffled |7|2|1|1|.047267|.091231|293.654771|
| B | .5 | full |5|2|2|0|.049569|.085929|287.835513|
| B | .5 | uniform |8|3|3|3|.047947|.081901|300.042173|
| B | .5 | shuffled |5|3|2|1|.049495|.081848|296.782202|

| Case | Scale | Control | TV>.05 /10 | Median TV | Both joint | Matched quality | Matched lower KL | Matched lower expected count | Matched TV>.05 | Median delta KL | Median delta test NLL |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | .1 | uniform |6|.491188757|7|6|4|1|2|.053144|.000461|
| A | .1 | shuffled |6|.491383925|7|6|3|2|2|.105351|.000664|
| A | .5 | uniform |3|.006566056|7|7|4|3|1|.000757|.000780|
| A | .5 | shuffled |2|.005312010|7|6|5|1|1|-.573960|.001144|
| B | .1 | uniform |1|.000522102|1|1|1|0|0|1.497575|-.001537|
| B | .1 | shuffled |1|.000570107|0|0|0|0|0|2.272872|-.000753|
| B | .5 | uniform |1|.001174097|0|0|0|0|0|-1.797926|-.000223|
| B | .5 | shuffled |1|.001187463|0|0|0|0|0|-2.221743|-.000853|

All four primary .5 contrasts fail >=8/10 criterion. Nominal one-sided p .9453125, .9892578125, .9990234375, .9990234375; Holm all1. Cap-clipped TV median equals reported median in all contrasts. Paired .5 minus .1 TV positive counts A uniform3/10, shuffled4/10, B uniform8/10, shuffled8/10; median deltas -.0101181, -.2537640, +.0007732, +.0003404. B increases are tiny in magnitude. A .1 shows heterogeneous persistent structural effect in 6/10 but no confirmation of the prespecified .5 improvement. Matched pairs with TV>.05 only 2/6 each A .1, 1/7 and 1/6 A .5. A Full .5 best mean test NLL and joint feasibility, but higher mean KL than either control; median paired test differences slightly favor controls. Do not claim predictive superiority from mean alone. B .5 Full joint feasible 0/10; no matched economy comparisons; modal one head in 9/10 Full, 8/10 each control; across 60 B runs, 53 modal one, 7 modal two.

Mean same-state structural gradient contrast across all 720 probes per case/scale (three arms x ten blocks x24 probes): A uniform 9.738142 ->16.716130, shuffled9.458196 ->16.419142; B uniform2.196590 ->9.114768, shuffled2.066828 ->8.882835. This replicates increased local sensitivity, but not persistent law separation or improved predictive feasibility for B. Distinguish gradient mechanism from trajectory endpoint. Neither high gradient contrast nor cheaper fresh KL ensures persistent structural sensitivity. Earlier development A/B results not reproduced under preregistered criteria; original D7 negative confirmation remains intact. CNN evidence conditional/heterogeneous, attention transfer not established. No claim of universal mechanism or of .5 as better default. Do not alter thresholds or launch further tests without author review. Stable unchanged.

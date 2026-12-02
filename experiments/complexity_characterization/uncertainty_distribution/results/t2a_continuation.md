# T2.A continuation — verified partial evidence

20/100 T2.A runs; 10 new full-budget runs; 283 total. Fully paired blocks: m1 [1, 2], m2 [1, 2]. Stable 73/73 exact; frozen manifest and wrapper hashes verified. 80190 new risk checks, 0 violations.

| Block | m | Profile | Joint KL | NLL | Population entropy | Excess NLL | Status |
|---|---|---|---|---|---|---|---|
| 1 | 1 | homogeneous | 112.923813 | 0.176561 | 0.150000 | 0.026561 | completed_feasible |
| 1 | 1 | heterogeneous | 114.205306 | 0.176764 | 0.151904 | 0.024860 | completed_feasible |
| 1 | 1 | localized | 145.948679 | 0.188176 | 0.158057 | 0.030119 | completed_feasible |
| 1 | 1 | boundary | 100.943706 | 0.189682 | 0.148535 | 0.041147 | completed_feasible |
| 1 | 1 | away | 319.597176 | 0.169217 | 0.151465 | 0.017752 | completed_feasible |
| 1 | 2 | homogeneous | 297.393487 | 0.209241 | 0.150000 | 0.059241 | predictively_infeasible |
| 1 | 2 | heterogeneous | 349.934028 | 0.185195 | 0.151904 | 0.033291 | completed_feasible |
| 1 | 2 | localized | 264.410342 | 0.195511 | 0.158057 | 0.037455 | completed_feasible |
| 1 | 2 | boundary | 451.075540 | 0.186899 | 0.149927 | 0.036972 | completed_feasible |
| 1 | 2 | away | 319.156202 | 0.540345 | 0.150073 | 0.390272 | predictively_infeasible |
| 2 | 1 | homogeneous | 90.709133 | 0.170716 | 0.150000 | 0.020716 | completed_feasible |
| 2 | 1 | heterogeneous | 82.142702 | 0.169582 | 0.152271 | 0.017312 | completed_feasible |
| 2 | 1 | localized | 147.204317 | 0.178713 | 0.148389 | 0.030324 | completed_feasible |
| 2 | 1 | boundary | 121.873059 | 0.180471 | 0.149707 | 0.030764 | completed_feasible |
| 2 | 1 | away | 181.503786 | 0.181923 | 0.150293 | 0.031630 | completed_feasible |
| 2 | 2 | homogeneous | 260.883906 | 0.185145 | 0.150000 | 0.035145 | completed_feasible |
| 2 | 2 | heterogeneous | 351.007729 | 0.187742 | 0.152271 | 0.035472 | completed_feasible |
| 2 | 2 | localized | 320.829154 | 0.186578 | 0.148389 | 0.038189 | completed_feasible |
| 2 | 2 | boundary | 235.556874 | 0.203788 | 0.153516 | 0.050273 | predictively_infeasible |
| 2 | 2 | away | 643.414513 | 0.191237 | 0.146484 | 0.044753 | completed_feasible |

Validation-only comparison: 14/40 available pairs are within frozen 0.01 validation excess tolerance; 11 are also jointly feasible. Population excess and KL differences are reported separately. One predictive requirement only; this is not completion of T2.B. No p-values until all ten independent blocks are completed. Interrupted run IDs: none. No completed runs were rerun. T2.D, T3.A, AWN and additional controls remain incomplete.

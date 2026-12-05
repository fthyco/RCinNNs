# P3-v1 — Results
All 4 smoke and 50 scientific trajectories completed; 66 registered budget/ceiling cells per block. See https://github.com/fthyco/RCinNNs/actions/runs/47093263600. Final summary artifact 15712063558, ZIP SHA256 3f2d600a42b3b2bd07e7b1427cce9a0fb15095d2d5d368d06883313efd3613c8. This archive preserves aggregate log output from job 144216726228, not an independent replay of raw traces. Full block selections and records remain in Actions artifacts.

## Quality ceilings against union of constrained AWN settings
32k steps: at .15, 4/5 successes, median paired connection reduction 69.91%, mean test NLL gap +.013529; at .20, 4/5, 68.69%, gap -.001015. At .30/.50, 2/5 each. At .05/.10 no joint validation candidates. Against native AWN best, 0/5 successes at .15/.20/.30/.50 at 32k; native AWN better predictive NLL on average. No general dominance.
120 CPU seconds at .15: 4/5, 66.30% median reduction, mean gap +.013506. 240 CPU seconds at .20: 4/5, 68.69%, gap -.000897. At 60 seconds .15: 1/5 with 4 eligible, and .20: 3/5. Time cap also constrained by 32k steps.

## Capacity ceilings
At 2048 connections, RCinNNs has lower held-out NLL in 5/5 at 16k and 32k updates, and 5/5 under 120 and 240 CPU seconds. At 32k mean gap -.024428, mean accuracy gap -2.842 pp. At 8192 connections: 4/5 at 32k, mean gap -.021628. At 32768 connections: 1/5 at 32k, mean gap +.088598. At 128/512 no common eligible checkpoints. These are validation-selected attained operating points, not globally optimal constrained models.

## Scope
Five new paired synthetic blocks; 66 repeated cells are not independent trials. All 481185 allocation checks without observed violation. CPU-time comparison includes validation, snapshot and audit overhead and different CPU models (EPYC 7763:29 trajectories; 9V45:5; 9V74:16); not a hardware-controlled speedup or compute-equivalence result. RCinNNs has three configurations, union AWN-C six, native AWN one. No post-test retuning. Accuracy differences can remain substantial even when NLL criterion is met. Training targets differ across AWN and RCinNNs. P3 does not compare fixed small Bayesian models, and does not remove P2 negative results against them.

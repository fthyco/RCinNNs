# D4 — retrospective trajectory analysis (stage not yet closed)

Reuses all 150 D2 crossed trajectories, 30 D1 diagonal and 120 D2 off-diagonal. 50 original ZIPs (10+40), 80 snapshots at 400..32000 updates each, 12,000 total. Checked complete grid, unique records, raw-to-compact endpoint SHA-256 for new cells, terminal and checkpoint law normalization, terminal equality, paired dataset hashes, zero recorded risk violations. Computed SHA-256 for every ZIP and matched the ordered digest-list FNV64 fingerprint c6e30f9e6d08d1b7 against the two committed artifact manifests. No new training. Full local JSON SHA-256 78ffede56c91ad19e4182e5e0174c7c5ee2e26e229368fee27cc0e73b7268167; executed local script SHA-256 b5f2ac0b48b0855991ab393305a27325054e5355659bba504793843c5640a7a1.

Define distance as mean over the three layer marginal TV distances, not TV of the joint vector. In each task/arm at each checkpoint average 50 pairs differing in data identity with fixed optimizer seed and 50 pairs differing in optimizer seed with fixed dataset. Pairwise observations share endpoints; checkpoints are repeated observations, not independent statistical trials. All retrospective, no significance claim.

| task | arm | data TV at 400 | seed TV at 400 | data TV terminal | seed TV terminal | seed > data checkpoints | correlation seed-pair TV 400 vs terminal |
|---|---|---:|---:|---:|---:|---:|---:|
| Sparse2 | full | 0.2488 | 0.3106 | 0.3254 | 0.5511 | 80/80 | 0.014345 |
| Sparse2 | uniform | 0.2481 | 0.3086 | 0.3119 | 0.5358 | 80/80 | 0.115136 |
| Sparse2 | shuffled | 0.2457 | 0.3044 | 0.3055 | 0.617 | 80/80 | 0.109903 |
| Sparse8 | full | 0.1714 | 0.3007 | 0.238 | 0.548 | 80/80 | -0.352784 |
| Sparse8 | uniform | 0.1773 | 0.3003 | 0.1897 | 0.5279 | 80/80 | -0.099473 |
| Sparse8 | shuffled | 0.1712 | 0.3009 | 0.2278 | 0.5545 | 80/80 | 0.00717 |

Across all six panels mean seed-pair distance exceeds mean data-pair distance at every recorded checkpoint. The divergence exists at 400, before the first explicit proposal evaluation at 800; thus proposal decisions are not necessary for its onset. Allocation/mandatory repair and stochastic gradients may already differ by then. Initial structural law and requested allocation deterministic in D1/D2 (see SOURCE_AUDIT.md). The early pair distance does not reliably predict terminal pair distance (correlations near zero or negative); dominance of a factor is not persistence of a particular pair ordering. Checkpoint snapshots after step 800 mix training and structural proposal effects; no causal identification of proposal-specific contribution. No claim of joint-law TV or population generalization.

## Next decision
A minimal weight-init versus subsequent optimization RNG crossing on Full, using fixed dataset per task and 5 existing seeds per factor, can distinguish two mechanisms. Proposed 50 cells across two tasks, 10 diagonal anchors already available from D1/D2 and 40 new off-diagonals only if implementation parity and initial-state checks establish compatibility. Need separate/fixed evaluation RNG or explicitly acknowledge its role; compare common-cap laws as primary, evaluate predictive feasibility with a common terminal evaluation protocol if saved weight states are unavailable, do not silently assume equal MC evaluation. Do not train until author reviews. Initial structural posterior perturbation and proposal-specific interventions are distinct optional questions, not assumed necessary. No D5 launch.

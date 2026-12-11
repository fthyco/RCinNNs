# Objective-switch diagnosis (S0)

The V1 cold-start run repeated the known E09/P5a failure of removing auxiliary exposure. P5a: full validation NLL .12319; no auxiliary .61360; no structural search .37979; both removed .63371. P5b with fixed multiplier 1 and retained exploration gates: .23743. Do not treat V1 as evidence against the target-free objective.

## First question

Can the same architecture maintain or improve its attained solution under J = N conditional NLL + joint KL after stable discovery? No new exploration method is introduced at this stage.

- Replay original Stable seed 42 for 8000 updates. Capture the model, optimizer coordinate ages/moments, retired posterior, and controller. At the split decline the proposal as a terminal stable replay would. Keep the original loop running 4000 more updates as the full Stable continuation reference.
- Warm ELBO: copy the exact split state; 4000 further updates with multiplier 1, no auxiliary gradient and no frozen-weight structural proposals. Keep the physical allocation unless overflow repair requires expansion. This diagnostic intentionally removes discovery mechanisms only AFTER discovery.
- Warm matched control: identical state, minibatches, random numbers, optimization and allocation policy, but restore the adaptive controller. This isolates the objective within the simplified continuation; the full Stable continuation additionally measures the effect of its exploration policy.
- Cold support-matched ELBO: fresh weights and stable narrow width-law initialization, but allocate at least the physical support observed at the warm split. Same target-free continuation policy for 12000 updates. This is a diagnostic using warm support size, not a standalone new learner.

Compare common J with independent 256-draw train evaluation, validation NLL/accuracy, joint KL, expected and allocated capacity, work and overflow. Retain original Stable trajectory and checkpoint, all failure records and all trace data. Historical split only; no test scoring. One seed first; no confirmatory claim. Same total updates for the cold and warm trajectories, not equal total compute. Hold support intentionally prevents allocation shrink in this diagnostic, so expected capacity is the meaningful contraction indicator. No new optimality claim.

## Decision after S0

If warm ELBO remains good, replace the target-dependent discovery mechanisms with a simple candidate-reoptimization procedure: compare incumbent and expanded/contracted candidate after equal posterior-weight adaptation; reuse coordinate identities, common randomness, and fresh independent confirmation. Include incumbent continuation and charge all adaptation work. If warm ELBO deteriorates, diagnose the objective's information/prediction tradeoff and posterior stability before introducing another search mechanism. Neither V2 nor a new optimal solver is claimed implemented in S0.

Sources: experiment/experiments/component_ablation/results/final_summary.json, predictive_controller/results/final_summary.json, regularization_comparison/results/summary.json, controller_sweep/PROTOCOL.md.
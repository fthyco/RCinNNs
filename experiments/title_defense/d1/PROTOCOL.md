# Title-defense research program

Base: stable 66419130e5459cf3779aaedd4b051a2dadffa716. This branch contains additional experiments only; it is not a replacement reference implementation.

Central claim: Neural Architecture as a Learned Realization of Representational Information.

| Stage | Question | Status |
|---|---|---|
| D1 | Does coordinate-specific weight information causally affect the learned structural law? | Initial runner authored; execution pending |
| D2 | How much information about independently sampled datasets is carried by architecture and conditional weights? | Pending D1 |
| D3 | Which theoretical properties distinguish RCinNNs from Bayesian architecture learning and UDN? | Pending |
| D4 | How robust is the learned law to initial latent state and allocated width? | Pending |
| D5 | Separate the learned law from the finite allocation mechanism. | Pending |
| D6 | Replicate the mechanism on real datasets. | Pending |
| D7 | Test a second architecture family. | Pending |

## D1 — causal intervention

At a fixed state, the native structural gradient contains the term sum_e k_e grad(pi_e). Keep the actual inclusion-weighted weight gradient, latent prior, likelihood estimator, predictive controller, risk repair, coordinate identities and optimizer unchanged. Only replace the coefficients seen by the structural update. Report native KL in every arm; never compare manipulated surrogate costs as if they were true information.

* full: native k_e.
* decoupled: zero coefficient, removing the weight-information-to-structure gradient.
* uniform: within each weight/bias tensor, replace k_e by the tensor mean; preserves each tensor's sum but removes coordinate specificity.
* shuffled: permute coefficients within each tensor using a deterministic seed/shape-specific permutation, preserving the tensor sum and empirical distribution. The mapping can change at resize; it is not a fixed coordinate permutation across all support sizes.
* size: a global mean over all non-output-bias coordinates, producing a count-proportional structural penalty at the current state. The coefficient is state-dependent; this is not a separately tuned constant-size regularizer.

Two pathways: gradient (all five arms have proposals disabled; isolates the gradient pathway), then joint (same arms, proposals enabled with the corresponding counterfactual costs in screening and confirmation). In joint mode the full arm uses the native proposal objective. The others use a structural-only alternative; the weight training update and reported true KL remain unchanged. Do not interpret the no-search full arm as the complete stable method.

### Protocol and outcome rule

Run the algebraic gradient gate first, then a small smoke campaign. Confirmation defaults: 32,000 updates, 10 paired optimizer seeds, DoubleMoon and SpiralHard, target conditional training NLL .15, batch 32, 8 main draws, risk budget .01, cap 96. The historical geometries and splits are fixed across seeds: these are optimizer replicates on two datasets, not ten independent datasets or population-level generalization. All runs start fresh, no resumed checkpoints. First use gradient mode, then joint mode after reviewing the smoke results. Use a fresh output directory, four workers and one thread each.

Terminal common-cap clipped width laws (96 bins per layer) are the primary structural endpoint, not merely physical tensor widths. Compare the mean layer total variation distance between full and each paired intervention; report expected and physical connections, native structural/weight KL separately, validation and test marginal and conditional NLL, risk checks, work and failures. A full-versus-control divergence alone is not evidence of useful information ordering: compare full-versus-uniform and full-versus-shuffled at comparable predictive quality. Use all pairs, label infeasible/missing outcomes and report feasibility counts. Report matched-quality subsets separately (both training conditional NLL <= .15, both test marginal NLL <= .165, absolute paired test marginal gap <= .015). This subset is descriptive and conditioned on post-treatment outcomes, not an unbiased causal estimate. Never optimize the test cutoff or select endpoints using test results. Fixed terminal checkpoints are the confirmatory endpoints; intermediate validation curves are diagnostic.

Before confirmation, use smoke data only to verify execution and freeze an analysis rule (including a practically meaningful TV threshold and uncertainty procedure). No superiority criterion or threshold is claimed to have been validated. A meaningful intervention effect establishes causal dependence within this learning algorithm, not universal architectural optimality or a population causal claim. If effects only occur with degraded prediction, the information-specific usefulness claim is not established. If native coefficients do not differ from uniform/shuffled controls, report that negative finding rather than redefining the claim.

### Commands

From repo root in the existing compatible CPU PyTorch environment:

```sh
python title_defense/d1_intervention.py --check
python title_defense/d1_intervention.py --out runs/d1_smoke --tasks DoubleMoon --seeds 42 --steps 800 --workers 4 --pathways gradient joint
python title_defense/d1_intervention.py --out runs/d1_gradient --workers 4 --pathways gradient
# After reviewing D1 gradient diagnostics:
python title_defense/d1_intervention.py --out runs/d1_joint --workers 4 --pathways joint
```

The smoke is not a scientific result. Do not start the confirmation if gates or smoke fail. Keep raw JSON and manifest; no existing stable files are modified. The runner is authored against the pinned stable source; runtime verification remains pending.

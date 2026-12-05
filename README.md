# RCinNNs — Experimental Evidence

**Representational Complexity in Neural Networks**

DIVA (Distribution-Induced Variational Architecture) is the architecture-learning and adaptation protocol within RCinNNs. The experimental source is organized by scientific question rather than implementation version. Study directories contain the recorded results, protocols, and relevant runners or analysis entry points. Shared model source is under `code/`.

## Confirmatory follow-up

- [Contribution isolation (P1)](experiments/contribution_isolation/): 50 confirmation trajectories, primary 9/10 against constrained AWN.
- [Real-data validation (P2)](experiments/real_data_validation/): 460 registered cells, 59/60 RCinNNs training targets feasible; mixed results against small fixed models.
- [Complexity–prediction frontier (P3)](experiments/complexity_frontier/): 50 trajectories, conditional economy under update and measured CPU-time caps.

[Evidence map and overlap audit](experiments/EVIDENCE_MAP.md): 560 completed confirmatory training trajectories across P1–P3, not 560 independent statistical trials. Earlier campaigns and development evidence are not counted again.

## Evidence

- [Predictive sufficiency](experiments/predictive_sufficiency/)
- [Finite-budget feasibility](experiments/optimization_budget/)
- [Structural search and auxiliary learning](experiments/component_ablation/)
- [Predictive controller](experiments/predictive_controller/)
- [Fixed Bayesian pilot](experiments/fixed_bayesian_pilot/)
- [Fixed Bayesian frontier](experiments/fixed_bayesian_comparison/)
- [Generalization](experiments/generalization/)
- [AWN-style diagnostic](experiments/awn_diagnostic/)
- [Penalized objective](experiments/regularization_comparison/)
- [Independent held-out evaluation](experiments/independent_heldout/)
- [Allocation and screening](experiments/structural_screening/)
- [Competitive baselines](experiments/competitive_baselines/)
- [Functional complexity](experiments/complexity_characterization/functional_complexity/)
- [Uncertainty distribution](experiments/complexity_characterization/uncertainty_distribution/)
- [Evidence content](experiments/complexity_characterization/evidence_content/)
- [Sequential adaptation](experiments/complexity_characterization/sequential_adaptation/)
- [Direct AWN comparison](experiments/awn_comparison/)
- [Inference efficiency](experiments/inference/)
- [Scientific limitations](experiments/limitations/)
- [Numerical validation](experiments/validation/)

[Reproduction](experiments/REPRODUCE.md) · [Evidence registry](experiments/registry.json) · [Stable implementation](https://github.com/fthyco/RCinNNs/tree/stable)

Historical scientific run identifiers record provenance; superseded full model source snapshots are not distributed. Recorded results retain their original scope and limitations. Some raw checkpoints and external evidence artifacts were never committed to Git.

The runtime modules now use descriptive filenames; the reference-model implementation remains a required dependency, not a separate supported protocol. The renamed source passed paired reference-runner verification on 2 December 2026: 10/10 exact cross-branch fields and all historical numerical gates. See [validation](experiments/validation/) for the pinned revisions and original archived results. A complete campaign rerun has not been performed.

## Research documentation

[Mathematical specification](THEORY.md) · [Consolidated results](RESULTS.md) · [Related work](REFERENCES.md) · [Citation](CITATION.cff) · [Reproduction](experiments/REPRODUCE.md)

Fast checks: `python -m unittest discover -s tests -v`, `python verify.py`, and `python experiments/audit_confirmation_overlap.py`.

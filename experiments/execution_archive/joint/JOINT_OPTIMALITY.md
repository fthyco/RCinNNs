# Joint capacity–weight optimization (development branch)

Base: stable 7b5e935293344544c45cb7da4ff1fb8499fbdab7. Original runtime files are untouched.

## V1

Minimize J = N E_q[conditional NLL] + KL(q(eta)||p(eta)) + inclusion-weighted active Gaussian weight/bias KL, using the stable clipped width realization and existing 8/8 pathwise/score estimator. There is no predictive threshold, feedback multiplier, or auxiliary full-width loss in V1. This is an ELBO-style objective for the realized model with latent structural KL; it is not exact unrestricted inference over unbounded networks. Allocation risk <= .01 and cap 96 remain implementation safeguards.

Use the existing width distribution, priors, coordinate Adam, resize/restore semantics, and common-support screening. Proposal scoring uses J/N, scale 1. A fixed reserve of 2 and a periodic exploration pulse (+4 for 100 updates every 400) replace predictive-target-dependent capacity scheduling. These are initial heuristic choices, not optimized or claimed novel. V1 proposals still score frozen weights; V2 will compare equal-budget reoptimization on disposable candidate and incumbent copies with independent confirmation.

## Controls

- V0: original stable run.py, unchanged, historical reference only.
- Matched constrained: same new reserve, no auxiliary gradient, same estimator, screening, seed, and optimizer as V1; stable feedback multiplier and training NLL target .15. This contrast isolates the objective/controller within the new policy. V0 vs V1 is a bundled system comparison.
- V1 no-proposals: diagnostic for whether finite-pool search improves the objective.

## First checks and development

Run from repository root in an environment with stable requirements. No test scores during development.

    python -m unittest discover -s tests -v
    python joint_optimality.py --mode v1 --steps 800 --audit-screening --out runs/joint-smoke-v1
    python joint_optimality.py --mode matched-constrained --steps 800 --audit-screening --out runs/joint-smoke-control

If smoke passes, run V1 and matched-constrained on SpiralHard seeds 42,123,456,789,1000 for 8000 updates each, with the same batches, data fingerprints, and MC seeds. V0 can be replayed using run.py --epsilon .15. Use unique output paths. The stable SpiralHard split is shared by these seeds, so these are optimizer repetitions, not independent datasets. Record every failure. Do not interpret the historical split as fresh held-out evidence.

Primary development comparison: terminal common objective J, validation marginal NLL, joint KL, physical/expected connections, mean and peak allocated connections, forward/backward/proposal work proxies, and risk checks. Report all metrics, not just one improvement. Work proxies are not FLOPs or wall-time guarantees. Lower J is not proof of global optimality or better generalization. Do not use a predictive target for model selection in V1. Only after development and protocol freeze, use fresh independent blocks and terminal-only test scores, with equal-update and equal-compute comparisons where possible.

## V2 and V3 (not implemented)

V2: evaluate structural candidates after matched weight-posterior optimization budgets; include incumbent continuation, same-support evaluation, all adaptation cost, and fresh confirmation. V3: simplify exploration/realization after identifying the source of improvement. No claim that ordinary ELBO or bilevel optimization is novel.

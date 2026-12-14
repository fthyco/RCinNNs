# ICML structural signal replay — closure audit (2026-12-14)

Source: [run 49393595634](https://github.com/fthyco/RCinNNs/actions/runs/49393595634), head ec85151e32453549ce74961920bf2e6d179ae74e, [instrumentation](https://github.com/fthyco/RCinNNs/blob/ec85151e32453549ce74961920bf2e6d179ae74e/emergence/icml_signal.py). Historical D6 run 47858396676; source dfbdf3a0cfa3b4fe3a10c50ffa9646ffe1898cf7. Historical endpoints artifact 16077741816, cache 16077692026. Replay summary artifact 16810039427, provider digest sha256:31c865c9b5ba39823d804760bbaa18780afb12ad5b07025199965258690c3e19.

## Outcome and qualification
Smoke passed exact live state, optimizer and archive hash parity. All 30 Full replay jobs completed, but aggregate workflow concluded **failure**: only 11/30 meet the original strict equality gate. Keep this failure classification. A retrospective audit of all 30 replay endpoint files versus D6 finds maximum mean marginal width TV 6.977488502336487e-9, max absolute component KL difference 8.225568954856044e-7 nats, train conditional NLL difference 1.990736742119026e-11, test marginal NLL difference 1.452436781956834e-11. All data hashes and physical widths agree, zero recorded risk violations. The discrepancies are consistent with numerical drift but root cause not isolated, and no bitwise full-run replay claim. No replacement gate or independent confirmation.

## Same-state diagnostic
At pre-update steps 100, 400, 8000, freeze live state and compare equal-norm, block-zero-sum cost perturbations, chosen in projected Jacobian column space and its orthogonal complement, restricting to positive-cost coordinates. Perturbation applied to direct structural gradient in a disposable copy of the coordinate Adam update with copied optimizer state; other gradients held fixed. 89/90 checkpoints admit the constructed pair; one terminal checkpoint lacks positive amplitude. Visible direction changes common-cap mean marginal width TV in 89/89, null direction yields zero in 89/89 (as represented numerically). Visible TV min 4.4107317737249136e-14, median 3.7430453781218924e-7, max 1.4459554533109796e-5; max residual null signal norm 1.871019845296854e-15. This is a numerical illustration of local linear algebra and optimizer behavior, not independent validation, evidence of large practical effect, or a long-run causal claim. Repeated checkpoints share trajectories.

## Early-signal association
Mean pre-update Fisher-coordinate signal norm at steps 1,100,200,400 versus historical mean marginal TV at step 8000. Strict gate failed; all-block numbers below are **post-hoc descriptive diagnostics only**, not confirmation or pooled inference.

| Dataset | Control | Signal Spearman | Cost dispersion | Jacobian norm |
|---|---|---:|---:|---:|
| BreastCancer | uniform | -.345 | -.539 | -.491 |
| BreastCancer | shuffled | -.636 | -.127 | -.745 |
| Digits9Rare | uniform | -.515 | -.200 | -.576 |
| Digits9Rare | shuffled | -.430 | -.430 | -.515 |
| Spambase | uniform | .430 | .321 | .600 |
| Spambase | shuffled | .236 | .552 | .685 |

Ten blocks per contrast; no consistent positive association or superiority over alternatives. Exact-gate subset of 3--4 blocks per contrast is also too small to support a predictive claim (original artifact retains it). No prediction or mechanistic sufficiency claim. No further training launched.

The artifact files retain full numerical records subject to retention. This closure note documents derived summaries, not an independent reproduction or a substitute for raw records. Stable unchanged.

# Mathematical audit — latent complexity versus realized capacity

For the independent per-layer Gaussian latent laws, q_eta = N(mu,sigma^2), p_eta=N(-.7,1). Let D=ceil(log(10)/softplus(eta)), and D_K=min(D,K). Partition the real line by the inverse-softplus cutpoints; the last bin includes overflow. The relative entropy chain rule gives
KL(q_eta||p_eta) = KL(q_DK||p_DK) + sum_d q_DK(d) KL(q_eta(.|D_K=d)||p_eta(.|D_K=d)).
The second term is nonnegative. It is zero only when the conditional laws agree on every positive-mass bin. This is an identity for the clipped law, not an assumption that width KL equals latent KL.

## Numerical counterexample (single layer; prior N(-.7,1))
Computed using Gaussian CDF interval masses and the analytic normal KL.
| q mu | q sigma | K | E[D_K] | latent KL | induced KL | gap |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | .3 | 2 | 1.999967 | 2.193973 | .001718 | 2.192255 |
| 1 | .3 | 32 | 2.224930 | 2.193973 | 1.994612 | .199361 |
| -1 | .3 | 32 | 8.136788 | .793973 | .777690 | .016283 |

At common cap 32 the narrower expected representation has higher latent structural KL. Holding q fixed while varying K changes induced KL but leaves latent KL invariant. These examples illustrate semantics, not feasible trained solutions; in particular clipping at K=2 can violate the representation risk constraint.

Actual stable initialization in the new adapter: requested K=(2,2,2), each mu=1.4690665006431036 and sigma=.3. Joint risk before enforcement=.029701; after enforcement K=(3,3,3), risk=1.49298559612987e-5. Total latent structural KL remains 9.3041926393; induced KL changes from .0147500391 to 7.7343496757. This verifies physical allocation and information complexity are different quantities even within stable DIVA.

## Population NLL and uncertainty
Known Bernoulli target p*(x) gives conditional expected CE = H(Y|X)+E_{x,q} KL(Bern(p*)||Bern(p_model)); marginal CE has the analogous identity with posterior-averaged probabilities. Jensen implies conditional NLL >= marginal NLL. Estimate both independently; do not conflate with empirical train BCE.

Symmetric flips rho: entropy floor H(rho), nats.
| rho | H | H+.05 | H+.15 |
|---:|---:|---:|---:|
|0|0|.05|.15|
|.02|.098039|.148039|.248039|
|.05|.198515|.248515|.348515|
|.10|.325083|.375083|.475083|
|.20|.500402|.550402|.650402|
|.30|.610864|.660864|.760864|

The final oracle threshold is outside the stable dual's admissible domain; retain the blocker without changing stable. A fixed threshold .15 is population-infeasible for rho>=.05, irrespective of width.

## Scope
No certified global optimum or true optimality gap is computed. An observed feasible same-family complexity is an upper bound on the unknown optimum, not a lower bound. Oracle-adjusted noise results are not autonomous uncertainty inference. No evidence-scaling intervention is implemented in this preflight.

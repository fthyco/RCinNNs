# S4 — Joint optimality: certified restricted model and neural references

## S4.A: a coupled, analytically profiled Bayesian prefix system
This is a simplified model, not the nonlinear RCLinNNs architecture. Use
D=1 or 2 induced by eta~N(mu,sigma^2) with threshold c=invsoftplus(log(10)).
D=2 iff eta<c. Prior eta~N(-.7,1); active weights have independent N(0,1)
priors. y|D,w~N(X_D w_D,v I). Variational family is a Gaussian latent law
and shared independent Gaussian active-weight factors. Inactive weights have
their priors. There is no physical allocation approximation.

Let p=Phi((c-mu)/sigma), G=X'X/v, h=X'y/v, a=1+G11, b=1+G22, g=G12.
For fixed p, the exact minimizers of the weight means are
m1=(h1-p*g*h2/b)/(a-p*g*g/b), m2=(h2-g*m1)/b.
The optimal weight variances are 1/a and 1/b. The p=0 inactive coordinate
is immaterial. The profiled weight-plus-fit objective is
F(p)=.5*(y'y/v-h1*m1-p*h2*m2 + log(a)+p*log(b)+n*log(2*pi*v)).
F is concave as the infimum over weights of functions affine in p.
For fixed 0<p<1, let z=Phi^{-1}(p), d=c+.7. The best latent Gaussian
has sigma=(d*z+sqrt((d*z)^2+4*(1+z*z)))/(2*(1+z*z)),
mu=c-z*sigma. Use a cancellation-safe positive-root implementation.
K(p)=.5*((mu+.7)^2+sigma^2-1-2*log(sigma)).
The minimizing p of K on any interval is its projection of the prior
probability p0=Phi(d) onto that interval. Justification: sublevels of
Gaussian KL are convex in (mu,sigma>0); their continuous image under
Phi((c-mu)/sigma) is an interval containing p0. K diverges as p approaches
0 or 1. Hence chord(F) + min_interval K gives a valid analytic lower bound;
an interior evaluation gives an upper bound. Branch-and-bound on [0,1],
using the concavity chord and interval KL minimum, gives a global
objective interval in the restricted family. Use tolerance 1e-5 in
objective units, at most 200000 splits. Floating-point implementation is
not outward-rounded interval arithmetic: report the analytic bound as
numerically evaluated, not a formally machine-verified certificate.
Check a dense interior grid against the bound; failure to reach tolerance
is reported rather than hidden.

Also compute exact negative log marginal evidence via the two conjugate
linear models, with full conditional Gaussian covariance and their prior
masses. This is an unrestricted posterior lower bound, not the restricted
family optimum. The difference is approximation gap, not optimization gap.
Compare direct joint gradient Adam (2000 steps, full-batch exact objective)
from prior, narrow and wide latent starts against the restricted bound.
Three correlations (0,.85,.995), two signal regimes (second weight 0 or
2), five seeds; 30 analytic instances, 90 optimizer trajectories.
The start settings and learning rate are fixed development choices.
Record objective, width probability, final gradients, true evidence,
reference interval, and gap interval. This is a diagnostic, not proof
of a universal neural optimizer.

## S4.B: neural multistart reference
Keep the identical stable RefModel, latent prior and inclusion-weighted KL,
risk rules and training split. From cold prior-compatible initialized
weights, explicitly set the median-width law to 8,16,24 respectively in
each layer using S1's tested proposal initializer. Then run 8000 updates of
plain joint ELBO, without exposure, predictive gate, explicit search or
controller. Compact periodically to risk-safe support. Five historical
seeds, three starts each, four CPU workers. Save every terminal objective
using the same 256-draw endpoint as S2, plus four independently seeded
256-draw training conditional NLL estimates for uncertainty diagnostics.
All starts count toward the reference search work. The best evaluated
feasible solution is a numerical upper bound on the infimum only up to
Monte Carlo error, not an exact optimum. S2/S0/Stable are historical
references; their different schedules/budgets are not equal-compute
controls. No test scoring. Retain failures and the partial ledger.

## Next
S3 efficiency must be designed from these results, not tuned to improve
the certificate retrospectively. S5 generalization follows a fixed S3
mechanism. Stable and experiment branches remain untouched.

# RCinNNs — mathematical specification

Representational Complexity in Neural Networks studies joint architecture and weight information cost under predictive and physical-realization constraints. This describes the supported binary, fixed-depth Bayesian MLP reference, not every experimental ablation.

## Distribution and realization

For hidden layer \(l\), use independent latent variables
\[
q(\eta_l)=\mathcal N(\mu_l,s_l^2),\quad p(\eta_l)=\mathcal N(-0.7,1),\qquad s_l>0.
\]
Let \(a=-\log(1-0.9)=\log 10\), \(g(\eta)=\log(1+\exp\eta)\), and
\[
D_l=\left\lceil a/g(\eta_l)\right\rceil,\quad
d_l=\min(D_l,M_l),\quad 1\le M_l\le 96.
\]
Here \(D_l\) is ideal width, \(d_l\) is sampled realized width, and \(M_l\) is allocated physical width. The network uses the ordered prefixes of its tensors. The cutpoint \(c_j=g^{-1}(a/j)\) gives \(P(D_l>j)=\Phi((c_j-\mu_l)/s_l)\). The last realized-width bin includes the tail. These distinctions matter: physical width, expected realized width, connection count, and information cost are not interchangeable.

## Joint information cost

Each allocated weight/bias coordinate \(e\) has a diagonal Gaussian posterior, with an independent Gaussian prior (standard normal in the reference). Define \(u_{l,j}=P(d_l\ge j)\). For an edge from hidden layer \(l-1\) coordinate \(i\) to layer \(l\) coordinate \(j\), its inclusion weight is \(u_{l-1,i}u_{l,j}\) by independence; for a hidden bias or input/output edge only the relevant hidden inclusion factor is used; the output bias always has weight one.
\[
\mathcal K=\sum_l \mathrm{KL}(q(\eta_l)\Vert p(\eta_l))+
\sum_e \pi_e\,\mathrm{KL}(q(\theta_e)\Vert p(\theta_e)).
\]
For two normals the elementwise KL is
\[
\mathrm{KL}(\mathcal N(m,v^2)\Vert\mathcal N(m_0,v_0^2))=
\frac12\left[(v/v_0)^2+((m-m_0)/v_0)^2-1-2\log(v/v_0)\right].
\]
The expectation of the conditional active-coordinate KL yields the inclusion sum by linearity. The structural KL is the *latent* KL, not the KL of the clipped width histogram. The chain rule gives
\[
\mathrm{KL}(q_\eta\Vert p_\eta)=\mathrm{KL}(q_d\Vert p_d)+
\mathbb E_{q_d}\mathrm{KL}(q_{\eta\mid d}\Vert p_{\eta\mid d}).
\]
Thus clipped width KL is a lower bound on latent KL; neither is a direct count of neurons. The reported single-dataset KL is relative to the specified prior, not measured mutual information, intrinsic function complexity, or a coded bitrate.

## Predictive constraint and realization constraint

For training sample size \(N\), define the expected conditional NLL
\[
F_{\rm train}(q,M)=N^{-1}\sum_i\mathbb E_{q}[-\log p(y_i\mid x_i,d,\theta)].
\]
The design is to minimize \(\mathcal K\) subject to \(F_{\rm train}\le\epsilon\) and
\[
R(q,M)=P_q(\exists l:D_l>M_l)
=1-\prod_l(1-\Phi((c_{M_l}-\mu_l)/s_l))\le\delta.
\]
The exact product assumes independent latent laws; reference \(\delta=.01\), \(\epsilon=.15\). This is an overflow probability, not prediction error. The finite-cap repair increments allocations until the risk bound is satisfied; if even the maximum allocation fails, it reports representation infeasibility. No minimum-allocation proof is claimed.

## Finite optimization

The reference uses minibatch estimates of \(F_{\rm train}\) and optimizes the surrogate \(\lambda_t N\widehat F_t+\mathcal K\), with differentiable weight samples, structural score/conditional-gradient estimators and auxiliary weight-only exposure where enabled. The controller observes only training NLL:
\[
a_t=.9a_{t-1}+.1\widehat F_t,\qquad
\log\lambda_{t+1}=\operatorname{clip}(\log\lambda_t+.07(a_t-\epsilon),0,\log100).
\]
The first EMA is initialized to the first observation. The supported controller requires \(0<\epsilon<\log2\). The finite implementation also schedules allocation, preserves coordinate identity and optimizer state, screens structural candidates on comparable support and confirms proposals using paired estimates; repair runs at optimizer/proposal boundaries. The reference uses eight main Monte Carlo draws per update, batch 32, three hidden layers, and a 96-unit cap per layer. See the actual source for conditional-gradient and proposal sampling details.

## Interpretation and limits

Expected conditional NLL is at least posterior-predictive marginal NLL by Jensen's inequality. The train constraint is not a guarantee on held-out or population loss. Observed feasible solutions are attainable points, not a certificate of the global minimum. Neither bounded feedback, finite candidate screening nor greedily repaired allocations prove optimality. Physical connections are not a direct measure of wall-clock latency, storage, or statistical complexity.

## Implementation map

- [Latent and conditional cost](code/structural_reference.py), [Gaussian and prefix primitives](code/src/diva/model.py), [multilayer implementation](code/src/diva/multilayer.py).
- [Controller](code/src/diva/optimization.py), [Monte Carlo estimators](code/monte_carlo_gradients.py), [reference training](code/binary_training.py).
- [Allocation enforcement](code/strict_capacity.py), [risk repair](code/risk_repair.py), [candidate screening](code/certified_screening.py).
- [Reference entry point](run.py), [numerical checks](verify.py).
- [Mathematical audit and scope](https://github.com/fthyco/RCinNNs/tree/experiment/experiments/limitations).

Historical internal names such as DIVA remain in the implementation and recorded experiment identifiers for compatibility. They do not denote an additional supported public model.

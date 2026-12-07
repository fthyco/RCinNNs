# D5 — Information and Physical Realization (closed for planned scope)

## Evidence and protocol
Retrospective numerical reanalysis of the D1 six-condition core, run 47808024288, source d85b7893048c262dc4c8cc762520ad800f35b35a. Read all 120 original artifact ZIPs, verify SHA-256 and ordered digest-list FNV64 ee3121924c80cbb0 against D1 manifest. 600 unique registered records, 587 complete and 13 representation-infeasible excluded from frozen-law analysis, no new training and no independent replications. All baseline physical counts, expected active connection counts and latent KL components matched recorded values. All 587 terminal allocations satisfy risk <= .01. Analyze all complete rows, Full (120) and Full originally train/test-feasible (89). Alternatives fixed retrospectively: N=min(M+1,96) elementwise and N=(96,96,96). No weight-tensor replay. Compare latent law, clipped width law, risk, allocated connections, expected active connections and clipped structural KL. These are allocation counterfactuals at frozen latent parameters, not measurements of predictive performance at new allocations.

## Exact realization bounds
Let D be the ideal positive integer width vector and A_M=min(D,M) coordinatewise. Couple any two realizations with the same D. Then A_M=A_N whenever neither overflows, and TV(Law(A_M),Law(A_N)) <= P(D exceeds coordinatewise min(M,N)) <= R(M)+R(N). For nested M<=N, R(M) alone bounds TV. More strongly, because A_M=min(A_N,M) deterministically and the mass outside the smaller support is moved inside without subtracting any existing inside mass, TV = P(A_N outside the smaller support) = P(exists l with N_l>M_l and D_l>M_l). Under independent layer latents this is 1-product_l(1-t_l), where t_l=P(D_l>M_l) on changed coordinates, zero otherwise. This identity applies to the joint width distribution, not just averaged marginal TV. In the audited alternatives all non-maximal coordinates expand, so both alternatives have the same TV.

Couple active weights using identical draws on shared coordinates, keep input and computations identical, and preserve prefix semantics. On the event A_M=A_N the resulting predictions coincide in exact arithmetic. Predictive distribution TV and the difference in any expected [0,1]-bounded score are therefore bounded by the same mismatch probability. The assumptions are essential; no numerical weight replay, actual performance comparison, or general expected NLL bound is claimed. Floating-point implementation can differ; log loss is unbounded. Risk is overflow probability, not classification error.

For nested caps the clipped architecture KL relative to the correspondingly clipped prior cannot decrease by data processing: KL(q_A_M||p_A_M)<=KL(q_A_N||p_A_N)<=KL(q_eta||p_eta). Latent KL remains identical at fixed q_eta,p_eta. The joint latent+conditional-active-weight KL need not remain identical: for fixed shared-coordinate posteriors and priors, enlarging cap can add nonnegative inclusion-weighted KL from additional coordinates; it is zero if all additional coordinates are prior-matched. The archived endpoint laws do not specify added-coordinate posteriors, so no empirical joint-KL or prediction invariance claim.

## Numerical results
All values are paired medians except maximum TV. Risk and TV are fractions, not percentages. Physical counts exclude biases.
| Group | Alternative | Physical ratio | Expected connection increase | Joint TV | Max joint TV | Width KL increase (nats) |
|---|---|---:|---:|---:|---:|---:|
| all 587 | +1 | 1.512821 | .00639630 | .000860403 | .007312984 | 2.970287 |
| all 587 | 96 | 334.4 | .00650853 | .000860403 | .007312984 | 2.972024 |
| Full 120 | +1 | 1.528309 | .00825873 | .001560375 | .005224211 | 2.853706 |
| Full 120 | 96 | 345.931034 | .00914530 | .001560375 | .005224211 | 2.856587 |
| Full feasible 89 | +1 | 1.551724 | .00943591 | .002033041 | .005224211 | 3.071285 |
| Full feasible 89 | 96 | 364.8 | .01033199 | .002033041 | .005224211 | 3.074109 |

Original median physical connections 59 (all), 58 (Full), 55 (Full feasible). All alternatives strictly increase physical counts. All preserve the risk constraint. Latent KL difference exactly zero by construction. Maximum expected connection increase across all rows <= .210394. Width-KL increase is nonnegative to roundoff; prior as well as posterior clipping changes, so small posterior TV does not imply small KL change. These results quantify a distinction between allocated tensor size, expected realized connectivity, latent KL and induced architecture KL. They do not establish minimum allocation or runtime benefits. D1 matched-quality Full vs Uniform 36/42 lower native joint KL but 4/42 fewer expected connections is complementary evidence, not additional trajectories. E11 reported 8019 checks without risk violation and 38/38 rank agreements but screened slower 18/19 pairs. Do not claim timing superiority.

## Reproduction
Run from repository root, with original ZIPs named github-actions-artifact-ID.zip:
`python experiments/title_defense/d5/d5_realization.py experiments/title_defense/d1/provenance/core-artifacts.json D5_realization_results.json --artifacts /path/to/zips`
Analysis executed on a local manifest subset of the same core artifact entries (SHA-256 62a7608a5c513186d3cda8ded2691ee500bd7e5db025f332e8b99a516f7d3f0d), output SHA-256 d29ab0a1024362242dcc9e53631f5b70e51de07f6d051d9a88cd5d9ad16cefe8. The complete output is a downloadable conversation artifact; repository stores aggregate results, proof, reproducible script and references to existing raw ZIPs. A different manifest serialization changes the source hash and potentially row order, not the numerical aggregates. No new training, no stable changes, no D6 launch. 

# T2 corrective audit

Population expected cross-entropy = H(Y|X)+conditional excess NLL; marginal expected CE is also recorded separately. The new evaluation uses the known Bernoulli law, empirical labels, independent posterior draws, population Brier and 10-bin probability calibration error. Conditional particle SE and normal 95% MC interval are reported, not a data-generalization confidence interval.

- Registered symmetric noise levels 0,.02,.05,.10,.20,.30 and raw/.05/.15 oracle margins. At rho=.30 and kappa=.15 the stable dual domain blocks epsilon=.7608643, preserved without clipping. The rho=.30, kappa=.05 condition is executed, feasible at epsilon=.6608643.
- Common input and uniform label variables are explicitly reused across noise levels. The new heteroscedastic generator uses zero noise on x1<.5 and rho otherwise; known local entropy varies. Hetero smoke passed; equal-entropy homogeneous comparator and region-specific metrics are not yet executed.
- Original rho=.10 raw/oracle results are retained as evidence of unattainable raw population target, not proof of equal-excess dominance. Extra KL may buy lower excess even when the raw target is impossible.
- Crossed m=1,4,16 by rho=0,.1,.2 is registered; full crossed/noise coverage, equal-excess reference and independent replication are incomplete. No autonomous irreducible uncertainty claim.

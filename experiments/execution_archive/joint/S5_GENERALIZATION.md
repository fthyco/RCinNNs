# S5 — Frozen cross-task generalization

S3.A is the selected method from S3 development on SpiralHard. Freeze
the exact training code at 1ae83d23e84233614364504fc6a49de0267b0645.
No task-specific hyperparameter tuning. Reuse existing original training
functions with a scoped data adapter and a terminal evaluation hook.
S2 is the scheduled shared-weight baseline; direct-width8 is the plain
ELBO baseline using S4.B's width-8 initialization (best mean of S4.B's
three starts on SpiralHard). Neither is an external published baseline.

Four tasks: xor, radial, DoubleMoon, Spiral, as defined by the existing
synthetic_data.data API. Five registered seeds 42,123,456,789,1000.
Three arms per task/seed, 8000 updates each, 60 runs, 480000 updates,
four independent CPU workers and one Torch/BLAS thread per worker.
Same split hashes and batch streams across arms per task/seed. XOR/radial
have 512 train, 256 validation, 1024 evaluation examples with seed-specific
episodes; DoubleMoon/Spiral have 3600 train, 400 validation and 1000 test,
one fixed split across seeds. These are transfer tasks for S3.A, not
novel datasets for the wider historical research program. This evaluates
binary task transfer at fixed three-hidden-layer depth, not architectural
depth transfer, multiclass, real-world datasets or external baselines.

Use exact original terminal training/validation metrics and objective.
Score test once after the final training update and non-applying terminal
proposal, with 256 draws, independently seeded by 901001+seed. No test
feedback enters training or selection, and no further method tuning on
these scores in this campaign. All arms evaluated. This is not a claim
that the historical test sets have never been inspected in earlier work.
Existing S2/S3/S4 smoke tests have already passed; rerun numerical checks before S5.

Report each task/seed/arm, objective and J/N, marginal predictive NLL,
conditional NLL, accuracy, KL, expected and allocated connections,
search count, risk checks, forward/backward work proxies, wall time and
split hashes. Compare paired outcomes within each task; do not average
raw J across dataset sizes. Include all training/probe/search work per
the original implementations. Diagnostics/evaluation excluded from
work proxies; included in wall time, which is not strictly matched
because direct includes S4's extra terminal MC estimates. No equal-
compute claim. No global optimum claim. Preserve failures, no rerolling.
Stable and experiment remain untouched. Close S-series after reporting
all outcomes, including adverse results, without silently retuning.

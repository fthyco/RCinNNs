# T1 corrective audit

- Oscillatory family m=1,2,4,8,16 is registered with explicit common maximum dataset and exact prefix verification. The earlier m=1/m=4 runs are retained; corrective runs use a new independent evaluation seed schedule, so historical evaluation numbers are not treated as identical measurements.
- Development seed 42, data seed 314159; N=2048, validation 1024, independent evaluation 4096, epsilon .15, risk .01. All oscillatory regions observed for m=2,8,16 (minimum train region counts 463,97,47 respectively). No missing decision region explains these failures.
- m=8 and m=16 fail at 8k and separately at 16k. The longer runs are not continuations of the shorter horizons. No claims of representational sufficiency from their KL increases.
- Independent checkerboard family: m=1 executed at 8k, feasible. m=2 smoke only. More levels are registered, not yet executed.
- Teacher family generator supports depths 1/3, widths 2,4,8,16,32 and three realizations. It uses a separate calibration sample for a median threshold; records margins and logit dispersion; degeneracy guard, effective unit/region analysis and full coverage still incomplete.
- Fixed Bayesian m=8 width32 diagnostic also fails at 8k. This does not prove model-family insufficiency; neither optimizer has a certified feasible reference on that task.
- Remaining: complete independent families, teacher function diagnostics, nuisance input sensitivity, hard-task 30k diagnostics if still infeasible, fixed-capacity feasible reference, paired independent realizations. No positive conclusion on high-complexity behavior until feasible matched references exist.

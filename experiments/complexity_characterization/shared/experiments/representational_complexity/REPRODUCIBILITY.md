# Corrective research reproducibility

Frozen base c42ca65d3586e04faf03a45e808c56c40e09fa56. No edit of code/ or stable branch. The original executed source manifest covered 73 Python files; the distributed runtime closure uses the current shared source manifest. CPU PyTorch float64; one thread per worker. Model seed 42, data seed 314159; training MC 8/8; final MC 1024; independent evaluation seed 910001; sensitivity seed 1910001. Historical run evidence is retained in original archive and marked historical in merged CSV.

From the shared characterization directory:
```
python ../../../verify.py
python experiments/representational_complexity/tests/parity_corrective.py runs/corrective-parity
python experiments/representational_complexity/configs/registry.py > coverage_registry.json
python experiments/representational_complexity/run_registry.py --out runs/corrective-registry --family T1 --workers 2
python experiments/representational_complexity/corrective.py --out runs/m8 --m 8 --steps 8000
python experiments/representational_complexity/corrective.py --out runs/m8-16k --m 8 --steps 16000
python experiments/representational_complexity/adapters/reevaluate.py runs/m8/checkpoint.pt --out runs/m8/mc4096.json
```
Resume under identical full-horizon configuration only: use `--stop-after 800` on a run with `--steps 1200`, then `--resume runs/paused/checkpoint.pt --steps 1200` on a distinct output directory with otherwise identical settings. Do not resume 8k into 16k as if horizon independent. Checkpoint files are trusted local outputs; do not load unknown pickle-based checkpoints. Registry is a partial finite design, not all required T1–T5 protocols. Existing directories are never overwritten; incomplete conditions are retained rather than silently retried. Registry launcher was syntax-checked; full registry run not completed in this session.

The independent MC estimate reports particle sampling SE conditional on a fixed evaluation realization, not across-dataset confidence intervals. Per-run flags use point estimates; uncertainty near a feasibility boundary must be investigated before confirmation. Stable 400-step validation remains, with independent 100-step complexity/dual instrumentation (not 128-draw population validation every 100 steps). Raw checkpoint timing is not identical across resumed and uninterrupted runs. Source verification, code and result integrity manifests are included in the evidence archive; checkpoint base SHA is stored but per-checkpoint manifest digest is not embedded. Full state instrumentation was tested on one case only. The initially failed 4096-MC re-evaluation (missing `mode` on rehydrated model) is preserved in logs; fixed by restoring scheduled mode and rerun successfully. The fixed-scale parity test was repeated after enabling actual proposal substitution when N=s.

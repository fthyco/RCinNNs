# D8 — calibration closure and confirmation lock

Calibration run [49418104887](https://github.com/fthyco/RCinNNs/actions/runs/49418104887), commit 673daf6b956527fbb04af5d6f65ad4c09d4969c6. Design 0a8d4601563e20234ddafcf5d95be834e25c494b; pre-training domain amendment a1b01c183edceb281c43bd42b96bf505e3bd4a67.

| Target | Complete | Feasible /10 |
|---|---:|---:|
| .15 | 10 | 0 |
| .20 | 10 | 0 |
| .25 | 10 | 0 |
| .30 | 10 | 2 |
| .35 | 10 | 10 |

First passing target is **.35**. Higher candidates skipped as registered. 3/3 smoke completed and passed. Across 53 endpoints: 403353 risk checks, zero reported violations, max recorded risk .009739448494165637. At .35 train conditional NLL range .31454352416343956–.3215702876874216; validation marginal NLL .2996090559902568–.3071497369977922. No confirmation test scores inspected. Independent audit: all three artifact ZIP SHA-256 match provider digests, all 12 cache NPZ and 36 partition fingerprints match, all partition indices disjoint/exhaustive within splits, all 53 endpoint law/shape/risk/evaluation-hash checks and feasibility counts recalculated. Did not replay training or individually inspect every raw trajectory. Shared finite corpus means no independent population claim.

## Immutable confirmation inputs
- Calibration artifact 16825112692; ZIP sha256 f18a4c4a3cb3bb35bc3d3dce20bc1f4c20eb2d4a3b38470595621b4e047bc758; calibration.json sha256 749839db900fa5b0bbdad72246a691449807571c3643255310252086797789b4.
- Cache artifact 16822620294; ZIP sha256 8f7a19815fead0b98fa392cfa57840ec4dd47a5d1e5ab21f449fc30f3962ec6e; manifest.json sha256 3169e7511d99af1d712dc2463c438cffbc4da663ec5d3dc6a7d480d892f0e64e.
- Smoke gate artifact 16821732489; ZIP sha256 e6ea0ca1095895d173a5da44c8f5e4885e3d71ae2f3dd3c9d3b4e2da8c7ed329.
- Adult canonical raw sha256 259d92d96070ea0e490f3bcb94af74f79df6632f2bbb69dcc6d3b095e831e77a. All 48,842 records retained; 31,258 train, 7,815 validation, 9,769 test per split; 107 or 108 features depending on train-observed categories. Same cache per arm.
- Learner code tree 6ae9c0ea661a029c1859417bce5e11af20c0dec6; D1 blob 0c2425a8a36e1c33ae2c0b922bdd348b1ec1b017; requirements blob 7abfe7e3beefcbebcbde10933682253de0aebdf2. Python 3.13.5, torch 2.10.0+cpu, numpy 2.3.5, scipy 1.17.0, sklearn 1.8.0.

Confirmation authorized only at .35, 10 fresh blocks, 3 arms, 8000 updates, original source and cache, no new tuning. Primary composite quality + TV >.05 all scheduled pairs; two nominal binomial diagnostics with Holm; secondary as registered. Bootstrap 20,000 block resamples seed 20261215, paired within block, descriptive complete/matched medians (undefined resamples excluded and counted). Archive all outcomes. No confirmation results at lock. Stable unchanged.

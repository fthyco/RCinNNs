# References and research positioning

The following are the closest references identified in the repository's targeted literature audit. This is not an exhaustive priority search.

| Work | Relationship |
|---|---|
| Errica et al., [Adaptive Width Neural Networks](https://proceedings.iclr.cc/paper_files/paper/2026/file/8e9a6582caa59fda0302349702965171-Paper-Conference.pdf), ICLR 2026 | Adaptive layer widths and ordered activations; primary adaptive comparator. |
| Nazaret & Blei, [Variational Inference for Infinitely Deep Neural Networks](https://proceedings.mlr.press/v162/nazaret22a.html), ICML 2022 | Evolving finite variational support and inclusion-weighted prefix costs. |
| Dikov & Bayer, [Bayesian Learning of Neural Network Architectures](https://proceedings.mlr.press/v89/dikov19a.html), AISTATS 2019 | Joint probabilistic weight and architecture learning. |
| Rezende & Viola, [Taming VAEs](https://arxiv.org/abs/1810.00597), 2018 | Constrained KL optimization and adaptive multiplier (GECO). |
| Hu et al., [A Rate-Distortion Perspective on Bayesian Neural Networks](https://hushell.github.io/papers/nips18_bdl.pdf), NeurIPS BDL workshop 2018 | Direct precedent for supervised information minimization under predictive distortion constraints. |
| Blundell et al., [Weight Uncertainty in Neural Networks](https://proceedings.mlr.press/v37/blundell15.html), ICML 2015 | Variational Gaussian weight learning. |
| Louizos et al., [Bayesian Compression for Deep Learning](https://proceedings.neurips.cc/paper_files/paper/2017/hash/69d1fc78dbda242c43ad6590368912d4-Abstract.html), NeurIPS 2017 | Bayesian pruning and compression. |
| Rippel et al., [Learning Ordered Representations with Nested Dropout](https://proceedings.mlr.press/v32/rippel14.html), ICML 2014 | Ordered prefix representations. |
| Louizos et al., [Learning Sparse Neural Networks through L0 Regularization](https://arxiv.org/abs/1712.01312), ICLR 2018 | Differentiable sparsity objectives. |
| Miller & Wagner, [Chance Constrained Programming with Joint Constraints](https://pubsonline.informs.org/doi/10.1287/opre.13.6.930), 1965 | Joint chance constraints. |

RCinNNs investigates the particular joint latent-architecture and active-weight cost, explicit conditional predictive constraint and distinct physical overflow constraint. Individual ingredients have precedents. The empirical evidence does not establish first-ever formulation, global optimality, or universal superiority.

See the [detailed claim–evidence audit](https://github.com/fthyco/RCinNNs/blob/experiment/experiments/limitations/claim_scope.md).

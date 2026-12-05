# RCinNNs

**Representational Complexity in Neural Networks**

RCinNNs studies how neural networks learn the representational complexity required by a predictive task. Rather than prescribing a fixed architecture or minimizing neuron count alone, the framework jointly learns structural and parametric information cost under an explicit predictive requirement and a probabilistic allocation constraint.

## DIVA — Distribution-Induced Variational Architecture

DIVA is the architecture-learning and adaptation protocol used within RCinNNs. Gaussian latent distributions induce ordered discrete width laws; Gaussian weight posteriors and inclusion-weighted KL define the joint representational cost. The protocol learns both distributions, adapts the physical architecture, and checks whether allocated capacity supports the learned width laws.

The statistical objective is to reduce joint information cost subject to an empirical conditional predictive loss target. The allocation constraint separately bounds the probability of latent width exceeding allocated capacity. The finite optimization procedure combines a predictive controller, auxiliary learning, structural candidate screening and confirmation, and joint overflow repair.

## Research implementation

- `code/`: model, training, structural adaptation and evaluation dependencies.
- `run.py`: supported CPU reference runner.
- `verify.py`: reproducibility and numerical checks.
- [Experimental evidence](https://github.com/fthyco/RCinNNs/tree/experiment): protocols, code, recorded results and limitations.

## Run (CPU)
Tested reference environment: Python 3.13.5, PyTorch 2.10.0 CPU, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, Numba 0.65.1.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python verify.py
python run.py --check --out runs/smoke
python verify.py --screen runs/smoke/checks.json
python run.py --seed 42 --steps 8000 --epsilon 0.15 --out runs/parity
python verify.py --result runs/parity/epsilon_0.14999999999999999/pairwise/SpiralHard_42_no_rb_8000.json
```

Default predictive target 0.15 conditional training NLL; joint allocation-risk budget 0.01; physical width cap 96; 8 paired main Monte Carlo draws per update; batch 32. Use a new output directory per invocation. The reference runner does not score the held-out test set.

## Reproducibility and scope

The reference is a three-hidden-layer binary Bayesian MLP. All 22 runtime source files are covered by the source manifest. The reduced implementation and the complete experimental source matched all ten recorded fields in paired 8,000-update replays on the same CPU runner. Both passed 20 historical numerical checkpoints, 38 screening rankings and 8,019 risk checks without observed violations. See [validation evidence](https://github.com/fthyco/RCinNNs/tree/experiment/experiments/validation) for the protocol, exact scope and limitations.

The predictive target is not a guarantee of population error. The method does not claim globally minimal complexity, exact Bayesian inference over arbitrary architectures, or universal predictive superiority.

The descriptive module names replace development-era filenames. The reference-model dependency remains in `code/src/reference_models/`. The descriptive-module checkout passed fresh paired numerical replays on 2 December 2026 (seed 42, 8,000 updates per branch). The two tested revisions matched all ten recorded fields exactly and each passed all historical numerical gates; historical bitwise parity remains 4/10. See the archived [layout parity evidence](https://github.com/fthyco/RCinNNs/tree/experiment/experiments/validation). This verifies the reference runner, not every experimental campaign.

## Research documentation

[Mathematical specification](THEORY.md) · [Related work](REFERENCES.md) · [Citation](CITATION.cff) · [Recorded evidence](https://github.com/fthyco/RCinNNs/blob/experiment/RESULTS.md)

Fast risk-repair tests: `python -m unittest discover -s tests -v`. These complement, rather than replace, the numerical replay checks above.

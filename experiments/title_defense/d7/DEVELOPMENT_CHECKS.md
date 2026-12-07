# D7 — simple development checks (not confirmation)

The existing coordinate_identity.keys/noise/resize implementations accept scalar, vector and 2D coordinates. Encode a 3x3 convolution as a packed matrix [9 * C_in, C_out], row = 9*i+3*r+s, column j, with prefix-stable indexing. This avoids introducing an unrelated 4D archive/optimizer implementation. In convolution cost use previous channel inclusion repeated nine times and, for a spatial readout, last-layer inclusion repeated per readout position. Weight sharing counted once. Native 4D and fixed-cap masks remain alternatives, not tested as complete learning systems. 

Local isolated component test (container, CPU float64, torch2.10.0+cpu, one thread, random synthetic tensors, no training or held-out data). Compared per-posterior-sample conv2d loop, grouped conv2d and unfold/matmul; 8 samples x 32 inputs, widths 4 and 8, two or three layers, 1x1 or 2x2 readout. 24 forward/backward comparisons, maximum absolute logit discrepancy 8.5265e-14, gradient discrepancy 1.0232e-12. Four tiny expected-cost exhaustive enumeration and gradient checks (arbitrary nonnegative coefficients representing coordinate costs), maximum scalar error 7.1054e-15, gradient error 1.4211e-14. Uniform straight-through correction preserves direct coefficient gradients and changes structural gradients; shared-prefix expansion prediction error zero in four synthetic checks. The local expansion test manually embeds equal draws, not an end-to-end archive/optimizer check. The local test does not test shuffled correction; hosted integration does.

| widths | readout | loop ms | grouped ms | unfold ms |
|---|---:|---:|---:|---:|
|4,4|1|3.294|2.805|4.128|
|4,4|2|4.201|3.289|3.999|
|4,4,4|1|4.472|4.044|5.493|
|4,4,4|2|4.662|3.984|5.464|
|8,8|1|7.195|5.978|7.960|
|8,8|2|6.177|5.922|8.116|
|8,8,8|1|8.921|9.314|10.291|
|8,8,8|2|9.281|8.833|10.642|

Medians of seven forward/backward calls, not end-to-end training or comparable runner timings. Grouped convolution faster in seven of eight configurations, simpler than explicit unfold. Select it provisionally for development, not confirmatory architectural choice. Full microtest results JSON SHA256 76deb40523d5b05bbce547ee4118135e1271ee12efcda6f98490db4cbe814d10; script and JSON downloadable in conversation. 

Hosted development: source ace7ffb3d3b84969fed53abac9df34524bc1360a; [run 47863245799](https://github.com/fthyco/RCinNNs/actions/runs/47863245799), status in_progress. Four 800-step Full-only variants: two/three adaptive convolution layers, 1x1 global/2x2 spatial pooling readout. D6 development block0 (split 20261700, seed 61060000), checksummed original cache, training and validation only; reserved test never evaluated. Same latent/weight priors, coordinate identity, risk .01, initial request2, cap32, predictive target .15, gradient components and optimizer rates; simplified allocation-only training pilot, not exact D1/D6 joint scheduling. Terminal proposal ranking audit without application. Actual Gaussian-cost gradient parity for Uniform and Shuffled, shared draw/resize and restore checks, no persistent mutation from proposal probe. Compare terminal conditional train NLL, validation marginal NLL, balanced accuracy/positive recall/AP, allocation, cost, risk, and runtime. Select simplest variant with adequate validation learnability, before locking confirmation; no performance claim, no population inference, no 30-cell launch. Stable unchanged. 

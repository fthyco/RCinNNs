# D4 — initial source audit

Source: immutable D1 implementation d85b7893048c262dc4c8cc762520ad800f35b35a; D2 execution c0cc7d2c56870a52e7610fdeabe3cff1a1821e2c. Revised Emergence plan commit fa5dc9fdf1fa2e7bea74517c6ed880b3da19e32b.

## Direct source findings
- code/binary_training.py constructs AblationModel(seed,2,96), initializes scheduled mode, then enforces risk. code/adaptive_capacity.py initialize uses fixed initial tail .01 and sigma .3 for scheduled mode, determined by initial width, not random seed. All layers start at the same deterministic latent settings. The initial physical allocation is fixed by configuration and deterministic risk repair.
- code/coordinate_identity.py Model.__init__ replaces non-output-bias means with .25*noise(seed+910000,j,shape,1)[0]; output bias and posterior scales fixed at construction by code/src/diva/multilayer.py. The same seed subsequently controls minibatch selection, MC draws and proposal sampling through code/binary_training.py. Shuffled arm also uses model seed in coefficient permutation. D2 therefore does not identify initial structural law variation as a source of seed information. Weight initialization and later randomness remain confounded.
- coordinate_identity.py resize preserves shared and restored coordinates; newly allocated coordinates receive fixed zero mean and fixed posterior scale, not another random weight initialization.
- D1 run wrapper records common-cap laws and latent parameters at snapshots; binary_training.py records every 400 updates and at terminal, and proposal events from step 800 every 400 in joint path. D2 raw artifacts retain D1 runner output. Inspect these before new training; compact D2 endpoint summary alone cannot answer a temporal question.
- A possible subsequent intervention passes an independent weight initialization seed only to construction while keeping the original training seed for the rest of the Full pipeline. It needs parity and data/initial-state hash checks before any reuse. Independent evaluation randomness should be fixed or explicitly separated. This tests weight initialization versus subsequent randomness, not independent structural-posterior initialization; latter is a distinct optional intervention.

## Status
Source audit complete for the named components; checkpoint trajectory extraction and numerical comparison pending. No raw trajectory audit claimed here, no new workflow or training started. Existing P0.1 and T3 evidence is complementary, not an exactly matched factorial control. Review before freezing new D4 protocol.

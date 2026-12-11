# Small timing sensitivity check — 2026-11-26

Frozen checkpoints, no retraining. Five minutes from held-out `ml-steady-v1-006`:
**201,396 transport packets, five Bitcoin connections and 1,220 background
connections**. Baseline has 6,337 windows; mild timing stress 7,598; wide 10,719.
This sample is deliberately small and cannot establish robustness across networks.

False-positive connections among the same 1,220 background connections:

| Fixed model configuration | Original timings | Mild timing stress | Wide timing stress |
| --- | ---: | ---: | ---: |
| XGBoost, offline | 0 | 0 | 99 (8.11%) |
| CNN, offline | 0 | 0 | 1 (0.08%) |
| XGBoost, causal | 0 | 3 | 133 (10.90%) |
| CNN, causal | 14 | 18 | 149 (12.21%) |

Every configuration detected **5/5 Bitcoin connections** in each condition, with
zero false negatives. That is a connection majority vote over this prefix, not
100% accuracy on activities, individual windows or early blocking decisions.

The pure +10 s timestamp-shift control changed neither features nor predictions
in any model. This supports that absolute wall-clock origin is not the mechanism.
The larger perturbation changes relative timing, connection age and window
composition. It exposes sensitivity, especially through new false positives;
it does not isolate one feature or prove that real WAN latency produces these rates.

The transformation adds monotone, role-independent offsets to packet times at
payload direction changes or gaps over 250 ms. Mild base: 5–40 ms; wide: 5–150 ms;
both vary ±20% per flight. It preserves original sessions and bytes and recomputes
features and activity labels. It does **not** regenerate TCP responses or congestion
behavior. Ground-truth event times follow each flow's transform. Window counts
change, so activity populations cannot be compared as identical paired samples.

Next comparison: fresh `shared-delay-v1` lab captures, with the same delay/jitter
distribution for Bitcoin and background pods, evaluated with these frozen models.
Only after that comparison should training on varied-delay data be considered.

Code: [experiment](../experiments/timing-sensitivity-20261126/README.md).
Machine-readable artifacts:
`artifacts/experiments/timing-sensitivity-20261126/{summary.json,comparison.csv}`,
plus transformed feature/label tables and predictions for each condition. Original
captures, prepared datasets and model weights were preserved.

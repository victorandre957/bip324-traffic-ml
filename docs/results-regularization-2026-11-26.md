# XGBoost regularization pilot — 2026-11-26

Only XGBoost was trained, as requested. No CNN fitting or new lab simulations.
All old prepared data and checkpoints were preserved; no candidate replaced the
existing model. This is the offline 34-feature representation, not a retraining of
the causal XGBoost or a change to online blocking policy.

## Comparison design

Of the previous model's 39 training captures, four complete captures were reserved
for internal validation (mainnet-007, steady-017, coverage-012, vm-007). The remaining
35 all contributed data. Uniform sampling capped targets at 5,000 per capture,
with up to 20 extra targets per class to retain rare examples, deduplicated:
**179,641 training windows**. All candidates used identical targets, class weights,
feature definitions and seed 20261126. Sampling changes class proportions slightly;
the exact population/sample class counts are saved in protocol.json.

The historical twelve test captures and shared-delay-001 did not enter any fit or
candidate selection. Selection used internal-validation eight-class macro F1 only.
The historical test and shared-delay-001 have already informed past work, so their
new scores are diagnostic, not a fresh blind benchmark. The next ten captures
should remain validation-only for confirmation.

## Internal validation

| Candidate | Trees / depth | Training macro F1 | Validation macro F1 | Validation false-positive connections |
| --- | --- | ---: | ---: | ---: |
| Sampled reference | 400 / 5 | 0.929 | 0.772 | 2 |
| Fewer trees | 150 / 5 | 0.845 | 0.695 | 47 |
| Stronger regularization | 150 / 3 | 0.735 | 0.599 | 107 |

The third candidate also increases minimum child weight 2→10 and L2 penalty 1→10,
adds L1 penalty 0.5 and gamma 0.2. Row/column subsampling remains 0.8, learning rate
0.05. Lower validation scores and increased false positives do not support reducing
rounds/complexity as a sufficient fix. The reference was selected before external
evaluation. Afterwards a separate exploratory diagnostic evaluated all candidates
on shared-delay-001 without changing selection.

## Previously inspected shared-delay capture

| Offline XGBoost | Bitcoin found | Background connections called Bitcoin / 3,286 | Background false-positive rate | Precision among Bitcoin alerts |
| --- | ---: | ---: | ---: | ---: |
| Previous full-data checkpoint | 10/10 | 334 | 10.16% | 2.91% |
| Sampled reference | 10/10 | 148 | 4.50% | 6.33% |
| Fewer trees | 10/10 | 187 | 5.69% | 5.08% |
| Stronger regularization | 10/10 | 168 | 5.11% | 5.62% |

All decisions use majority window votes with ties positive; these are not early
blocking decisions. None of the new candidates provides satisfactory precision
here. The sampled reference improves this particular domain, but its comparison
with the previous checkpoint also changes sample size, training captures and seed;
the improvement cannot be attributed to sample size alone.

## Historical test: trade-off

On the same original twelve held-out captures, the selected reference finds
**328/331 Bitcoin connections**, with **15/114,180** background connections wrongly
called Bitcoin. The previous checkpoint found **331/331**, with **2/114,180** false
positives. Single-activity macro F1 falls from **0.787 to 0.757**.

For all known-transport windows, including mixed activities, the reference misses
49/77,303 Bitcoin windows and misclassifies 190/558,480 background windows. The
previous checkpoint missed 18/77,303 and misclassified 95/558,480.

The train/validation gap and sensitivity to new network conditions are consistent
with overfitting or reliance on lab-specific patterns, but this pilot does not
identify the cause uniquely. Reducing capacity/rounds did not solve the problem,
and the sampled reference trades historical performance for improvement on the
known shifted capture. No new default model is promoted. More diverse network
conditions in training, with separately reserved fresh test captures, remain the
next experiment; fewer epochs alone are not evidence of improved generalization.

## Artifacts and next capture campaign

Code/protocol: `experiments/regularization-20261126/`.
Training, validation, selected external scores and weights:
`artifacts/experiments/regularization-20261126/`.
Exploratory external scores for all three candidates:
`artifacts/experiments/regularization-20261126-diagnostic/`.

For ten **additional** captures, use the command in the experiment README. Its new
prefix and output directory keep the already-inspected capture separate. These
new data are validation-only; do not train on all ten before evaluating.

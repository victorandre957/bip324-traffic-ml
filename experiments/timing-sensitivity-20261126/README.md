# Timing sensitivity, frozen checkpoints

Two distinct experiments:

1. `run.py`: completed small counterfactual on the first five minutes of the
   previously held-out capture `ml-steady-v1-006`. Rebuilds flow/window features
   after a monotone timing transformation. Does not write an edited PCAP or change
   original datasets. Results: `../../docs/results-timing-sensitivity-2026-11-26.md`.
2. `evaluate_fresh.py`: evaluate newly generated validation-only captures from
   the lab's `shared-delay-v1` profile with the same frozen checkpoints. No training,
   threshold selection or original-data modification. CPU, two inference threads.

The first fresh capture has now been evaluated. See
[fresh shared-delay results](../../docs/results-shared-delay-2026-11-26.md);
it shows a substantial false-positive increase with the frozen checkpoints.

The first is a sensitivity probe; only the second has actual delayed TCP behavior.
Do not combine them as evidence of the same intervention. New runs should remain
outside training until the frozen comparison has been inspected.

Commands from the workspace root, using its existing `.venv`:

```bash
python bip324-traffic-ml/experiments/timing-sensitivity-20261126/evaluate_fresh.py \
  --data-dir bip324-traffic-ml/data-shared-delay-v1 \
  --output-dir bip324-traffic-ml/artifacts/evaluation/shared-delay-v1-frozen
```

See the lab's `docs/shared-network-profile.md` for capture and preparation commands.
The evaluation rejects unmarked validation data or run IDs present in checkpoint
training manifests. Outputs include all-window transport detection (including
ambiguous activities), connection majority-vote metrics and separate multiclass
activity metrics. Existing output directories are never replaced.

`run.py` has fixed source/output paths to preserve this recorded experiment. Running
it again against the existing output deliberately fails; use a new output path for
a new experiment. Checkpoint and PCAP identities are recorded in `summary.json`.

## Counterfactual construction

Read transport packets without a Bitcoin port filter. Preserve original session
grouping and packet bytes; assign a flow-specific PRNG using seed 20261126. Add a
cumulative delay at each payload direction change or gap over 250 ms: base 5–40 ms
(mild) or 5–150 ms (wide), with ±20% flight variation. All applications use the same
policy. ACK timestamps inherit the current offset; ACK generation, TCP congestion
control, packet loss and transmission dependencies are not simulated.

Recompute all features, reassign original ground-truth event times through each
flow's time transform, then re-pair activity labels to the new 250 ms windows.
Labels do not enter inference. Rebucketing changes window counts and activity
populations; connection identities are fixed. The +10 s global shift control
requires bit-identical model features and unchanged decisions. Its assertions passed.

Four checkpoints: `steady-update-20261124-mixed_full-{xgboost,cnn}` (34 features,
offline representation) and `online-causal-20261125-{xgboost,cnn}` (23 features,
past/current data only). These are four fixed configurations of the same two model
architectures, not four newly trained models. Binary connection decisions use
majority voting after folding activity predictions into Bitcoin/other; ties positive.

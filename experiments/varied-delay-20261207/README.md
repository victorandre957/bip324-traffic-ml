# Mixed delay-domain XGBoost update, 2026-12-07

All ten `ml-varied-delay-v1` captures use the same generator and network profile.
`plan.json` freezes roles before this experiment fits models or predicts new
held-out outcomes. `001`–`004` enter fitting, `005`–`007` validation, `008`–`010`
testing. Each new validation/test cohort includes small, medium and mainnet-like
block-load profiles. These are synthetic load settings, not claims of mainnet size.

The original twelve test captures remain tests. Four of the previous model's 39
fitting captures become internal validation; the other 35 join the four new fitting
captures. No windows are subsampled: all unambiguous targets from those 39 captures
enter fitting. The previous four validation captures were used by older models,
so the historical side is a known diagnostic benchmark rather than a fresh blind
test. The previously inspected new 001/002 are restricted to fitting, not holdouts.

Compare the previous 400-tree/depth-5 configuration against the stronger
regularization setting from the November pilot. Other parameters and class-weight
policy are fixed; see plan.json. Choose using the mean of old-domain and new-domain
validation macro F1, giving the two domains equal weight. Then evaluate only the
selected candidate and the frozen original model on the same two test cohorts.
No candidate selection, threshold tuning or epoch selection uses test outcomes.

Only offline XGBoost is updated. The 34 features and window construction stay
unchanged, including retrospective measurements. This does not update the causal
or progressive online classifiers. IPs, ports, lab logs and noise families are not
model features. Labels are training/evaluation targets only. Ambiguous activity
rows are excluded from single-class fitting/scoring but remain in known-transport
binary evaluation. Connection votes use a 50% cutoff, ties positive, not early
blocking. Report both false positives and false negatives, not overall accuracy
alone on a mostly-background dataset.

Using the workspace `.venv`, from `fellowship`:

```bash
python -m bip324_traffic_ml prepare-accepted \
  --lab-root bip324-traffic-lab/results-training-varied-delay-v1 \
  --seed-prefix ml-varied-delay-v1 \
  --features-root bip324-traffic-ml/artifacts/features/varied-delay-v1 \
  --output-dir bip324-traffic-ml/data-varied-delay-v1

python bip324-traffic-ml/experiments/varied-delay-20261207/run.py
```

Preparation skips complete cached runs. Fitting refuses an incomplete prepared
campaign or a pre-existing output directory. Results and standalone candidate
checkpoints are written to `artifacts/experiments/varied-delay-20261207/`, including
protocol, source identities, class counts, internal validation, locked selection,
test predictions and per-class/noise error reports. Original weights/data are
checked unchanged. Models are not automatically promoted or copied over old ones.
No simulation, CNN training or blog update is part of this experiment.

Completed results: [report](../../docs/results-varied-delay-2026-12-07.md).
The selected candidate is `mixed-reference`. Reloaded-checkpoint prediction checks
and the original-data preservation audit are recorded in `validation.json`.

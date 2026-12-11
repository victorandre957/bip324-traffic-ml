# XGBoost regularization pilot

Requested comparison before collecting additional shared-delay captures. CNN is
excluded at the user's request. Original datasets and checkpoints are read only.
Run using the workspace `.venv`, from the workspace root:

```bash
python bip324-traffic-ml/experiments/regularization-20261126/run.py
```

The experiment refuses to replace its existing output directory:
`artifacts/experiments/regularization-20261126/`.

## Frozen protocol

Start from the previous offline XGBoost's 39 training captures. Reserve four
complete captures for internal validation, one from each named dataset family:
mainnet-007, steady-017, coverage-012, vm-007. These captures were used in earlier
models, but are excluded from every fit in this pilot. The original twelve test
captures are excluded from both fitting and candidate selection.

Keep all remaining 35 capture sources instead of removing sources of variation.
For speed, sample up to 5,000 unambiguous windows per capture, uniformly without
replacement, and add up to 20 examples per class; deduplicate target indices.
This is a budgeted sample, not an assertion that fewer data generalize better.
Rare-class retention changes sampling probabilities slightly. All candidates use
exactly the same targets and inverse-frequency weights, capped at 20 as before.
Save population counts, sampled counts, seed and source identities in protocol.json.

All three candidates use the unchanged 34 offline features, learning rate 0.05,
row/column subsampling 0.8, histogram tree method, seed 20261126 and four CPU threads.

| Candidate | Trees | Max depth | Minimum child weight | L2 | L1 | Gamma |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sampled-reference | 400 | 5 | 2 | 1 | 0 | 0 |
| fewer-trees | 150 | 5 | 2 | 1 | 0 | 0 |
| regularized | 150 | 3 | 10 | 10 | 0.5 | 0.2 |

XGBoost uses boosting rounds/trees here, not neural-network epochs. The reference
is re-fit on the same smaller sample as the candidates, rather than comparing
different training populations as if only hyperparameters changed. The third arm
combines changes; it does not isolate each regularization parameter individually.

Select by highest eight-class macro F1 on **internal validation only**. Record
sampled-training score/loss, validation score/loss and false positives. Then evaluate
only the selected candidate on the unchanged historical test and shared-delay-001.
Do not select thresholds or candidates using shared-delay results.

The shared-delay capture was inspected before this pilot: it is a diagnostic
external domain, not a newly untouched benchmark. The ten subsequently collected
captures should remain validation-only for fresh confirmation. No timing
augmentation, feature removal, or background-label changes are introduced here.
No automatic replacement of production checkpoints or blog edits are made.

After selection is locked, `diagnose.py` adds an exploratory shared-delay comparison
of all three candidates into the separate `regularization-20261126-diagnostic`
artifact directory. This extension does not change selection or weights. It was
specified before inspecting any new candidate's shared-delay score. It checks
whether regularization helps that known shifted domain even if internal validation
prefers another candidate; it is not a new tuning pass on an untouched test.

Results: [pilot report](../../docs/results-regularization-2026-11-26.md).

## Ten additional fresh validation captures

Run from the workspace root, with the cluster available. The new prefix avoids
counting the previously inspected capture among the ten fresh ones:

```bash
source .venv/bin/activate
python bip324-traffic-lab/scripts/run_training_captures.py 10 \
  --duration 30 --seed-prefix ml-shared-delay-v2 \
  --noise-profile background-heavy --block-profile mixed \
  --timing-profile spaced --node-start-profile mixed \
  --steady-state-coverage --network-profile shared-delay-v1 \
  --bitcoin-image bip324-traffic-lab-bitcoin:31.99.0-baseline \
  --p2p-port-mode fixed --dataset-purpose validation-only \
  --max-wall-minutes 60 \
  --output-dir bip324-traffic-lab/results-validation-shared-delay-v2
```

Repeat the same command to resume, skipping accepted runs and retaining saved
random seeds. Use `--max-wall-minutes 0` to complete all ten sequentially without
a total session limit; each capture still measures 30 minutes. These settings
retain the 120–180 second block intervals and the mixed warm/cold node behavior.
The v2 suffix is the campaign name; its network profile remains shared-delay-v1.

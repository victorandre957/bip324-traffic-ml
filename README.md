# BIP324 Traffic ML

**PCAP preparation, labels, features, models, evaluation and explanations.** This is
the active analysis pipeline. `bip324-traffic-lab` only generates traffic/captures;
`bip324-traffic-analysis` preserves historical heuristics and is not a dependency.

```text
PCAP -> capture/ -> observations -> features -> inference
Core logs + lab metadata -> ground_truth/ -> targets -> training + evaluation
```

One multiclass model predicts `handshake`, `inv`, `getdata`, `tx`, `block`,
`cmpctblock`, unclassified Bitcoin or `other`. Logs, IPs, ports and node identities
never enter its 34-feature offline input vector. The full PCAP is processed before
labels are attached. Causal/online variants remain separately identified research
experiments; offline scores are not live-blocking measurements.

## Use the current pipeline

From `fellowship`, use the existing environment:

```bash
source .venv/bin/activate
python -m pip install -e ./bip324-traffic-ml

python -m bip324_traffic_ml prepare-accepted \
  --lab-root bip324-traffic-lab/results-training-varied-delay-v1 \
  --seed-prefix ml-varied-delay-v1 \
  --features-root bip324-traffic-ml/artifacts/features/varied-delay-v1 \
  --output-dir bip324-traffic-ml/data-varied-delay-v1
```

Preparation skips completed datasets, even if old raw captures were removed.
It never replaces existing data. Use a new destination for a deliberate rebuild.
Training/test captures use the same generator; hold out **complete captures** in
ML, with separate validation for selecting parameters. Include the old traffic
profiles when testing a mixed-domain model; do not load duplicated legacy/audited
exports of the same capture together.

[The command walkthrough](docs/workflow.md) covers independent `extract`, `label`,
`train`, `predict` and `explain` stages. Start with `python -m bip324_traffic_ml --help`.
PyTorch is optional (`cnn` extra); SHAP/plots use the `explain` extra. Do not create
another environment or install either extra just to prepare PCAPs or fit XGBoost.

## Code map

All paths below are under `src/bip324_traffic_ml/`:

| Component | Responsibility |
| --- | --- |
| `capture/pcap.py`, `capture/extract.py` | PCAP/PCAPNG reading, sessions, passive windows |
| `features.py` | Explicit numeric feature allowlist and temporal context |
| `ground_truth/schema.py` | Target vocabulary and endpoint parsing |
| `ground_truth/metadata.py` | Lab metadata and feature-table loading |
| `ground_truth/pairing.py` | Verified sessions and log-event matching |
| `ground_truth/targets.py` | Flow/window labels, mixed-activity policy |
| `preparation.py`, `artifacts.py` | Incremental orchestration and atomic output |
| `training/` | Capture-level splits, XGBoost and CNN fitting |
| `evaluation.py`, `inference.py` | Shared error metrics and unlabeled inference |
| `explanation/`, `diagnostics/` | SHAP, permutation, opening-removal experiments |
| `cli.py` | Argument parsing and dispatch |

`labeling.py`, `consolidate.py` and `train.py` are compatibility APIs for existing
notebooks/experiments. New preparation uses `ground_truth/`. Historical research
scripts in `experiments/` are not imported by the production CLI.

## Data and research

- `data*/`: prepared datasets; `models/`: saved checkpoints; `artifacts/`: features,
  evaluations and explanations. **No data/checkpoint migration is required.**
- [Latest completed comparison](docs/results-varied-delay-2026-12-07.md): mixed
  network-condition XGBoost update, including false positives and limitations.
- [Results index](docs/results.md): historical reports, with their scope/date.
- [Experiment index](experiments/README.md): reproducibility scripts and frozen splits.

## Documentation that defines the contract

- [Data contract](docs/data-contract.md): what files mean and what cannot be a feature.
- [Methodology](docs/methodology.md): observation, labeling and evaluation limits.
- [Interpretability](docs/interpretability.md): SHAP/permutation sampling and units.
- [Compatibility](docs/migration-v0.2.md): old CSV/checkpoint handling.
- [Layout cleanup](docs/reorganization.md): code moves and review checks.

Run `python -m unittest discover -s bip324-traffic-ml/tests` from the workspace.
The default suite checks extraction, preservation, ambiguity, split leakage and
small model serialization round trips. It does not run real captures or retrain
research models. Experiment-specific protocol checks live with their experiments.

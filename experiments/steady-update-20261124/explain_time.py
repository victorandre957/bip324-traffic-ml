"""Separate elapsed-time dependence from phase flags in the frozen mixed models.

Uses the complete new held-out activity population, just like the grouped
permutation experiment. Absolute capture timestamps are not model inputs.
No fitting or source-dataset mutation takes place.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from bip324_traffic_ml.artifacts import environment, file_identity, new_directory, write_json
from bip324_traffic_ml.explanation.permutation import PermutationConfig, _model_inputs
from bip324_traffic_ml.features import FEATURE_COLUMNS
from bip324_traffic_ml.training.data import ACTIVITY_CLASSES, load_datasets

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GROUPS = {
    "elapsed_seconds_only": ("seconds_from_flow_start",),
    "phase_flags_only": (
        "phase_handshake", "phase_post_handshake_initial", "phase_steady_state",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    plan = json.loads((HERE / "plan.json").read_text())
    runs = plan["steady_test_runs"]
    sources = [ROOT / p for p in json.loads((HERE / "dataset_inputs.json").read_text())
               if Path(p).parent.name in runs]
    identities = [file_identity(p, checksum=True) for p in sources]
    frame = load_datasets(sources).reset_index(drop=True)
    rows = np.flatnonzero(frame.label_activity.isin(ACTIVITY_CLASSES))
    truth = frame.iloc[rows].label_activity.to_numpy()
    config = PermutationConfig(max_samples=0, repeats=3, device=args.device,
                               threads=args.threads)
    for architecture in ("xgboost", "cnn"):
        output = ROOT / "artifacts/explanations" / f"steady-update-20261124-{architecture}-time"
        if output.exists():
            print("[skip]", output, flush=True)
            continue
        model_dir = ROOT / "models" / f"steady-update-20261124-mixed_full-{architecture}"
        manifest = json.loads((model_dir / "training_manifest.json").read_text())
        if set(runs) & set(manifest["training_runs"]):
            raise ValueError("explanation population overlaps training")
        model_path = model_dir / ("model.json" if architecture == "xgboost" else "model.pt")
        model_identity = file_identity(model_path, checksum=True)
        classes = json.loads((model_dir / "class_labels.json").read_text())
        contexts, predict, _, device = _model_inputs(model_dir, frame, rows, config)

        def score(predicted):
            return float(f1_score(truth, predicted, labels=classes, average="macro",
                                  zero_division=0))

        baseline = score(predict(contexts))
        previous = ROOT / "artifacts/explanations" / f"steady-update-20261124-{architecture}-permutation-full"
        expected = json.loads((previous / "permutation_summary.json").read_text())["sample_baseline"]["macro_f1"]
        if not np.isclose(baseline, expected, atol=1e-12, rtol=0):
            raise ValueError("baseline differs from the existing grouped experiment")
        results = []
        for group, members in GROUPS.items():
            columns = [FEATURE_COLUMNS.index(c) for c in members]
            for repeat in range(config.repeats):
                permutation = np.random.default_rng(config.seed + repeat).permutation(len(rows))
                perturbed = contexts.copy()
                perturbed[:, :, columns] = contexts[permutation][:, :, columns]
                results.append({"group": group, "repeat": repeat + 1,
                                "macro_f1_drop": baseline - score(predict(perturbed))})
            print(f"[time] {architecture}: {group} done", flush=True)
        repeats = pd.DataFrame(results)
        importance = repeats.groupby("group").macro_f1_drop.agg(["mean", "std"]).reset_index()
        if identities != [file_identity(p, checksum=True) for p in sources]:
            raise ValueError("source datasets changed")
        if model_identity != file_identity(model_path, checksum=True):
            raise ValueError("model changed")
        with new_directory(output) as target:
            repeats.to_csv(target / "permutation_repeats.csv", index=False)
            importance.to_csv(target / "permutation_importance.csv", index=False)
            write_json(target / "summary.json", {
                "architecture": architecture, "device": device,
                "runs": runs, "population_windows": len(rows),
                "baseline_macro_f1": baseline,
                "groups": GROUPS, "repeats": config.repeats, "seed": config.seed,
                "importance": importance.to_dict(orient="records"),
                "context_policy": "same sample permutation jointly at every CNN context offset",
                "interpretation": "frozen-model input dependence; correlated inputs remain; not causal or additive",
                "absolute_timestamp_used": False,
                "dataset_sources": identities, "model_source": model_identity,
                "script": file_identity(Path(__file__), checksum=True),
                "environment": environment(),
            })
        del contexts, predict


if __name__ == "__main__":
    main()

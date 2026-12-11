"""Evaluate fresh validation captures with the same four frozen checkpoints."""
import argparse
import json
from pathlib import Path

import numpy as np

from bip324_traffic_ml.artifacts import file_identity, new_directory, write_json
from bip324_traffic_ml.evaluation import evaluate, evaluate_transport_windows
from bip324_traffic_ml.training.data import ACTIVITY_CLASSES, load_datasets
from run import ROOT, infer

MODELS = ("offline-xgboost", "offline-cnn", "causal-xgboost", "causal-cnn")


def checkpoint(name):
    architecture = name.split("-")[-1]
    stem = ("steady-update-20261124-mixed_full" if name.startswith("offline")
            else "online-causal-20261125")
    directory = ROOT / "models" / f"{stem}-{architecture}"
    manifest = directory / ("training_manifest.json" if name.startswith("offline") else "manifest.json")
    info = json.loads(manifest.read_text())
    if "classes" not in info:
        info["classes"] = json.loads((directory / "class_labels.json").read_text())
    return directory, info


def validate_holdout(frame, manifests):
    runs = set(frame.run_id.astype(str))
    if runs != set(frame.attrs.get("evaluation_only_runs", [])):
        raise ValueError("Only explicitly validation-only captures may enter this experiment")
    for name, manifest in manifests.items():
        overlap = runs & set(manifest["training_runs"])
        if overlap:
            raise ValueError(f"Training overlap for {name}: {sorted(overlap)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    frame = load_datasets([args.data_dir])
    checkpoints = {name: checkpoint(name) for name in MODELS}
    validate_holdout(frame, {name: value[1] for name, value in checkpoints.items()})
    identities = {}
    for name, (directory, _) in checkpoints.items():
        weights = directory / ("model.json" if name.endswith("xgboost") else "model.pt")
        identities[name] = file_identity(weights, checksum=True)
    records = []
    with new_directory(args.output_dir) as output:
        # Per-capture inference bounds memory and never mixes CNN contexts across runs.
        for run_id, rows in frame.groupby("run_id", sort=True):
            rows = rows.reset_index(drop=True)
            for name in MODELS:
                print(f"[frozen-evaluation] {run_id} {name}: {len(rows)} windows", flush=True)
                predictions, _ = infer(rows, name)
                directory = output / str(run_id) / name
                directory.mkdir(parents=True)
                context = {"run_id": str(run_id), "model": name, "retrained": False}
                transport_dir = directory / "transport"
                transport_dir.mkdir()
                transport = evaluate_transport_windows(rows, predictions, transport_dir, context)
                valid = rows.label_activity.isin(ACTIVITY_CLASSES).to_numpy()
                activity = None
                if valid.any():
                    activity_dir = directory / "activity"
                    activity_dir.mkdir()
                    activity = evaluate(rows.loc[valid], np.asarray(predictions)[valid], activity_dir,
                                        checkpoints[name][1]["classes"], context)
                records.append({**context, "transport": transport, "activity": activity})
        for identity in identities.values():
            assert identity == file_identity(Path(identity["path"]), checksum=True)
        write_json(output / "summary.json", {
            "models": identities, "records": records,
            "policy": "Frozen checkpoints; no training or threshold tuning; all known-transport windows "
                      "including ambiguous activities; flow majority vote with ties positive. "
                      "Separate activity metrics exclude ambiguous labels. CPU, two inference threads.",
        })
    print(f"[frozen-evaluation] saved to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()

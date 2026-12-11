"""Paired opening-evidence diagnostics. All outputs are separate and immutable."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from bip324_traffic_ml.artifacts import environment, file_identity, new_directory, write_json
from bip324_traffic_ml.diagnostics.handshake import (
    VARIANTS, post_prefix_view, retention_audit, selected_features,
)
from bip324_traffic_ml.evaluation import evaluate, evaluate_transport_windows
from bip324_traffic_ml.explanation.permutation import PermutationConfig, _model_inputs
from bip324_traffic_ml.features import FEATURE_COLUMNS
from bip324_traffic_ml.training.data import ACTIVITY_CLASSES, dataset_paths, load_datasets, split_runs

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PREVIOUS = ROOT / "experiments/mainnet-timing-20261109"
PLAN = json.loads((PREVIOUS / "plan.json").read_text())
TEST_RUNS = PLAN["historical_test_runs"] + PLAN["mainnet_test_runs"]
KEYS = ["run_id", "flow_id", "bucket_index"]


def save_evaluations(frame, guesses, classes, output, metadata, cohorts=None):
    """Same late windows for every condition; ambiguous activity stays in detection."""
    results = {}
    for cohort, runs in (cohorts or (("historical", PLAN["historical_test_runs"]),
                         ("mainnet", PLAN["mainnet_test_runs"]), ("combined", TEST_RUNS))):
        mask = frame.run_id.isin(runs).to_numpy()
        rows, predicted = frame.loc[mask], guesses[mask]
        if rows.empty:
            raise ValueError(f"empty comparison population: {cohort}")
        activity = rows.label_activity.isin(ACTIVITY_CLASSES).to_numpy()
        destination = output / cohort
        destination.mkdir()
        activity_dir = destination / "activity"
        activity_dir.mkdir()
        metrics = evaluate(rows.loc[activity], predicted[activity], activity_dir,
                           classes, {**metadata, "cohort": cohort})
        detection_dir = destination / "detection"
        detection_dir.mkdir()
        detection = evaluate_transport_windows(rows, predicted, detection_dir,
                                               {**metadata, "cohort": cohort})
        # Explicit flow/noise stratification for the complete transport population.
        noise = rows.loc[rows.label_transport.isin(["other", "bitcoin_v1"])].copy()
        noise["predicted_bitcoin"] = predicted[rows.label_transport.isin(["other", "bitcoin_v1"]).to_numpy()] != "other"
        if not noise.empty:
            noise.groupby("noise_family", dropna=False).agg(
                windows=("predicted_bitcoin", "size"), false_positives=("predicted_bitcoin", "sum")
            ).to_csv(detection_dir / "noise_windows.csv")
        results[cohort] = {
            "macro_f1_present_classes": metrics["macro_f1_present_classes"],
            "classes_in_test": metrics["classes_in_test"],
            "unseen_test_classes": metrics["unseen_test_classes"],
            "window_detection": detection["window_detection"],
            "flow_detection": detection["flow_detection"],
        }
        print("[score]", metadata["condition"], metadata["architecture"], cohort,
              json.dumps(results[cohort]), flush=True)
    write_json(output / "comparison.json", results)


def fit(frame, variant, architecture, args, destination, test_runs=None, cohorts=None):
    # Dropping handshake windows intentionally removes that output from strict
    # training. Missing/unseen classes are disclosed rather than fabricated.
    test_runs = TEST_RUNS if test_runs is None else test_runs
    split = split_runs(frame, test_runs, allow_incomplete=True)
    features = selected_features(frame, variant)
    classes = sorted(frame.iloc[split.train].label_activity.unique())
    labels = pd.Categorical(frame.label_activity.where(frame.label_activity.isin(classes)),
                            categories=classes).codes.astype(np.int64)
    counts = np.bincount(labels[split.train], minlength=len(classes))
    metadata = {
        "condition": variant, "architecture": architecture, "diagnostic_only": True,
        "features_used": list(features), "features_excluded": sorted(set(FEATURE_COLUMNS) - set(features)),
        "training_runs": split.training_runs, "test_runs": split.test_runs,
        "training_windows": len(split.train), "training_classes": classes,
        "missing_training_classes": split.missing_training_classes,
        "training_class_counts": frame.iloc[split.train].label_activity.value_counts().to_dict(),
        "test_scoring_policy": "same original windows at age >= cutoff; includes ambiguous transport windows",
        "cutoff_seconds": args.cutoff, "seed": 42,
    }
    if architecture == "xgboost":
        from xgboost import XGBClassifier
        settings = dict(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.8, min_child_weight=2, reg_lambda=1.0,
                        objective="multi:softprob", num_class=len(classes), eval_metric="mlogloss",
                        random_state=42, n_jobs=args.threads)
        model = XGBClassifier(**settings)
        weights = np.minimum(len(split.train) / (len(classes) * counts[labels[split.train]]), 20)
        print("[fit]", architecture, variant, len(split.train), "rows", len(features.columns), "features", flush=True)
        model.fit(features.iloc[split.train], labels[split.train], sample_weight=weights)
        target = np.flatnonzero(frame.run_id.isin(test_runs).to_numpy())
        probabilities = model.predict_proba(features.iloc[target])
        model.save_model(destination / "diagnostic_model.json")
        metadata["configuration"] = settings
    else:
        import torch
        from bip324_traffic_ml.training.temporal import (
            CNNConfig, TemporalCNN, _normalise, neighbor_indices, predict_probabilities, select_device,
        )
        config = CNNConfig(epochs=args.epochs, device=args.device, threads=args.threads)
        device = select_device(config.device)
        torch.set_num_threads(config.threads)
        torch.manual_seed(config.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(config.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        normalized, means, scales = _normalise(features.to_numpy(dtype=np.float32), split.train)
        neighbors = neighbor_indices(frame, config.radius)
        model = TemporalCNN(len(features.columns), len(classes), config.channels).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-3)
        weights = np.minimum(len(split.train) / (len(classes) * counts), 20).astype(np.float32)
        criterion = torch.nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(device))
        rng = np.random.default_rng(config.seed)
        history = []
        for epoch in range(1, config.epochs + 1):
            started = time.monotonic()
            model.train()
            shuffled = rng.permutation(split.train)
            total = 0.0
            for start in range(0, len(shuffled), config.batch_size):
                batch = shuffled[start:start + config.batch_size]
                x = torch.from_numpy(normalized[neighbors[batch]]).to(device)
                y = torch.from_numpy(labels[batch]).to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total += float(loss.detach()) * len(batch)
            history.append(total / len(split.train))
            print(f"[fit] cnn {variant} epoch={epoch}/{config.epochs} loss={history[-1]:.5f} seconds={time.monotonic()-started:.1f}", flush=True)
        target = np.flatnonzero(frame.run_id.isin(test_runs).to_numpy())
        probabilities = predict_probabilities(model, normalized, neighbors, target, config.batch_size, device)
        torch.save({"model_state": model.cpu().state_dict(), "classes": classes,
                    "feature_columns": list(features), "channels": config.channels,
                    "normalization_mean": means.tolist(), "normalization_scale": scales.tolist(),
                    "context_radius_buckets": config.radius, "diagnostic_only": True},
                   destination / "diagnostic_model.pt")
        metadata.update(configuration=asdict(config), device=str(device), training_loss=history)
    write_json(destination / "experiment.json", metadata)
    test = frame.iloc[target]
    late = test.seconds_from_flow_start.ge(args.cutoff).to_numpy()
    predictions = np.asarray(classes)[probabilities.argmax(axis=1)]
    save_evaluations(test.loc[late], predictions[late], classes, destination, metadata, cohorts)


def non_handshake_targets(frame, architectures, args):
    """Compare direct opening features on all non-handshake activity targets.

    This includes early full blocks excluded by the strict passive cutoff. The
    label is used only to define the evaluation population, never model inputs.
    """
    test = frame.loc[frame.run_id.isin(TEST_RUNS)].reset_index(drop=True)
    mask = ~test.label_activity.eq("handshake").to_numpy()
    if "label_handshake" in test:
        mask &= ~test.label_handshake.gt(0).to_numpy()
    for architecture in architectures:
        for condition in ("full_frozen", "without_opening"):
            destination = args.output_dir / "non_handshake_targets" / condition / architecture
            if destination.exists():
                print("[skip]", destination, flush=True)
                continue
            metadata = {"architecture": architecture, "condition": condition,
                        "scope": "All non-handshake-labelled targets, including early block transfers; prefix can remain in context.",
                        "selection_policy": "Reference labels define scored targets only; no filtering of model context or inputs."}
            if condition == "full_frozen":
                directory = ROOT / "models" / f"mainnet-updated-20261109-{architecture}"
                contexts, predict, _, _ = _model_inputs(directory, test, np.flatnonzero(mask),
                                                        PermutationConfig(device=args.device, threads=args.threads))
                predicted = predict(contexts)
                classes = json.loads((directory / "class_labels.json").read_text())
                del contexts, predict
            else:
                directory = args.output_dir / condition / architecture
                details = json.loads((directory / "experiment.json").read_text())
                classes = details["training_classes"]
                features = selected_features(test, condition)
                if architecture == "xgboost":
                    from xgboost import XGBClassifier
                    model = XGBClassifier(n_jobs=args.threads)
                    model.load_model(directory / "diagnostic_model.json")
                    probabilities = model.predict_proba(features.loc[mask])
                else:
                    import torch
                    from bip324_traffic_ml.training.temporal import (
                        TemporalCNN, neighbor_indices, predict_probabilities, select_device,
                    )
                    torch.set_num_threads(args.threads)
                    checkpoint = torch.load(directory / "diagnostic_model.pt", map_location="cpu", weights_only=True)
                    if checkpoint["feature_columns"] != list(features):
                        raise ValueError("diagnostic feature mismatch")
                    device = select_device(args.device)
                    model = TemporalCNN(len(features.columns), len(classes), checkpoint["channels"]).to(device)
                    model.load_state_dict(checkpoint["model_state"])
                    values = features.to_numpy(dtype=np.float32)
                    values = np.sign(values) * np.log1p(np.abs(values))
                    normalized = np.clip((values - np.array(checkpoint["normalization_mean"], dtype=np.float32))
                                         / np.array(checkpoint["normalization_scale"], dtype=np.float32), -8, 8)
                    normalized = np.vstack([normalized, np.zeros((1, len(features.columns)), dtype=np.float32)])
                    neighbors = neighbor_indices(test, checkpoint["context_radius_buckets"])
                    probabilities = predict_probabilities(model, normalized, neighbors, np.flatnonzero(mask), 1024, device)
                predicted = np.asarray(classes)[probabilities.argmax(axis=1)]
            with new_directory(destination) as staging:
                save_evaluations(test.loc[mask], predicted, classes, staging, metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "baseline", "train", "non-handshake", "all"))
    parser.add_argument("--architecture", choices=("xgboost", "cnn", "both"), default="both")
    parser.add_argument("--variant", choices=tuple(VARIANTS) + ("both",), default="both")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cuda")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--cutoff", type=float, default=30)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/evaluation/handshake-dependence-20261121")
    args = parser.parse_args()
    # No custom epoch/cutoff can silently share the published default outputs.
    if args.output_dir == ROOT / "artifacts/evaluation/handshake-dependence-20261121" and (args.epochs != 32 or args.cutoff != 30):
        parser.error("custom epochs/cutoff require a separate --output-dir")
    sources = dataset_paths([ROOT / p for p in json.loads((PREVIOUS / "dataset_inputs.json").read_text())])
    identities = [file_identity(p) for p in sources]
    frame = load_datasets(sources)
    frame["_row_id"] = np.arange(len(frame))
    split = split_runs(frame, TEST_RUNS)
    late = post_prefix_view(frame, args.cutoff)
    # Ground-truth flags audit the passive cutoff; never select individual rows.
    if late.label_activity.eq("handshake").any() or ("label_handshake" in late and late.label_handshake.gt(0).any()):
        raise ValueError("handshake-labelled windows survive cutoff; inspect, do not silently remove by label")
    audit = retention_audit(frame, late)
    audit.update(cutoff_seconds=args.cutoff, datasets=identities, environment=environment(),
                 variants={k: list(v) for k, v in VARIANTS.items()},
                 original_training_runs=split.training_runs, test_runs=TEST_RUNS,
                 interpretation="No wire-level modification. Strict view removes both observed prefix and original-flow summaries; population changes are disclosed.")
    print("[audit]", audit["retained"]["windows"], "windows remain; no handshake-labelled rows", flush=True)
    audit_path = args.output_dir / "audit"
    if not audit_path.exists():
        with new_directory(audit_path) as dest:
            write_json(dest / "audit.json", audit)
    else:
        previous = json.loads((audit_path / "audit.json").read_text())
        if previous["datasets"] != identities or previous["cutoff_seconds"] != args.cutoff:
            raise ValueError("output provenance differs; select a new output directory")
    if args.stage == "audit":
        return
    architectures = ("xgboost", "cnn") if args.architecture == "both" else (args.architecture,)
    if args.stage == "non-handshake":
        non_handshake_targets(frame, architectures, args)
    if args.stage in ("baseline", "all"):
        test = frame.loc[frame.run_id.isin(TEST_RUNS)].reset_index(drop=True)
        mask = test.seconds_from_flow_start.ge(args.cutoff).to_numpy()
        for architecture in architectures:
            dest = args.output_dir / "full_frozen" / architecture
            if dest.exists():
                print("[skip]", dest, flush=True)
                continue
            model_dir = ROOT / "models" / f"mainnet-updated-20261109-{architecture}"
            manifest = json.loads((model_dir / "training_manifest.json").read_text())
            if set(manifest["training_runs"]) != set(split.training_runs):
                raise ValueError("baseline has different training runs")
            model_file = model_dir / ("model.json" if architecture == "xgboost" else "model.pt")
            before = file_identity(model_file, checksum=True)
            contexts, predict, _, _ = _model_inputs(model_dir, test, np.flatnonzero(mask),
                                                    PermutationConfig(device=args.device, threads=args.threads))
            predicted = predict(contexts)
            with new_directory(dest) as staging:
                save_evaluations(test.loc[mask], predicted,
                                 json.loads((model_dir / "class_labels.json").read_text()), staging,
                                 {"condition": "full_frozen", "architecture": architecture,
                                  "model_source": before, "features_used": list(FEATURE_COLUMNS),
                                  "cutoff_seconds": args.cutoff,
                                  "scope": "Same late targets; original complete-flow features and opening retained."})
            if before != file_identity(model_file, checksum=True):
                raise ValueError("baseline model changed")
            del contexts, predict
    if args.stage in ("train", "all"):
        variants = tuple(VARIANTS) if args.variant == "both" else (args.variant,)
        for variant in variants:
            view = frame if variant == "without_opening" else late
            for architecture in architectures:
                dest = args.output_dir / variant / architecture
                if dest.exists():
                    old = json.loads((dest / "experiment.json").read_text())
                    if architecture == "cnn" and old["configuration"]["epochs"] != args.epochs:
                        raise ValueError("different epoch count; use a new output directory")
                    print("[skip]", dest, flush=True)
                    continue
                with new_directory(dest) as staging:
                    fit(view, variant, architecture, args, staging)
    if args.stage == "all":
        non_handshake_targets(frame, architectures, args)
    if identities != [file_identity(p) for p in sources]:
        raise ValueError("source dataset changed during experiment")


if __name__ == "__main__":
    main()

"""Frozen mainnet-timing comparison; keep original data and models immutable.

Run with fellowship/.venv/bin/python; see plan.json for the predeclared split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bip324_traffic_ml.artifacts import new_directory, write_json
from bip324_traffic_ml.evaluation import evaluate, evaluate_transport_windows
from bip324_traffic_ml.explanation.permutation import PermutationConfig, _model_inputs, explain_permutation
from bip324_traffic_ml.explanation.xgboost import ExplainConfig, explain_xgboost
from bip324_traffic_ml.preparation import prepare_from_features
from bip324_traffic_ml.training.data import ACTIVITY_CLASSES, load_datasets
from bip324_traffic_ml.features import FEATURE_COLUMNS, feature_frame

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = Path(__file__).resolve().parent
PLAN = json.loads((EXPERIMENT / "plan.json").read_text())
AUDITED = ROOT / "data-mainnet-audited-20261109"
TAG = "20261109"
OUTPUT = ROOT / "artifacts/evaluation" / f"mainnet-update-{TAG}"
TEST_RUNS = PLAN["historical_test_runs"] + PLAN["mainnet_test_runs"]


def inputs():
    return sorted(p / "event_samples.csv" for p in (ROOT / "data").iterdir()
                  if p.is_dir() and not p.name.startswith("ml-mainnet-")) + [AUDITED]


def model_dir(architecture, previous=False):
    name = f"coverage-updated-20261027-{architecture}" if previous else f"mainnet-updated-{TAG}-{architecture}"
    return ROOT / "models" / name


def prepare():
    for old in sorted((ROOT / "data").glob("ml-mainnet-v2-*/preparation_summary.json")):
        previous = json.loads(old.read_text())
        run = previous["run_id"]
        result = prepare_from_features(run, Path(previous["analysis_dir"]),
                                       Path(previous["lab_dir"]), AUDITED / run)
        print("[audit]", run, "unverified=", result["unverified_node_flows"],
              "classes=", result["activity_classes"], flush=True)
    write_json(EXPERIMENT / "dataset_inputs.json", [str(p.relative_to(ROOT)) for p in inputs()])


def train(architecture):
    if architecture == "xgboost":
        from bip324_traffic_ml.training.xgboost import XGBoostConfig, train_xgboost
        result = train_xgboost(inputs(), model_dir(architecture), TEST_RUNS,
                              XGBoostConfig(threads=6))
    else:
        from bip324_traffic_ml.training.temporal import CNNConfig, train_cnn
        result = train_cnn(inputs(), model_dir(architecture), TEST_RUNS,
                           CNNConfig(device="cuda", threads=8))
    print("[result]", architecture, result["macro_f1"], result["bitcoin_detection"], flush=True)


def evaluate_models(previous=False, only_architecture=None):
    # Ambiguous rows remain passive CNN context; they are never scored targets.
    paths = [ROOT / "data" / run / "event_samples.csv" for run in PLAN["historical_test_runs"]]
    paths += [AUDITED / run / "event_samples.csv" for run in PLAN["mainnet_test_runs"]]
    frame = load_datasets(paths)
    valid = np.flatnonzero(frame.label_activity.isin(ACTIVITY_CLASSES).to_numpy())
    targets = frame.iloc[valid].reset_index(drop=True)
    for architecture in ([only_architecture] if only_architecture else ("xgboost", "cnn")):
        directory = model_dir(architecture, previous)
        manifest = json.loads((directory / "training_manifest.json").read_text())
        if set(TEST_RUNS) & set(manifest["training_runs"]):
            raise ValueError("held-out cohort found in model training runs")
        contexts, predict, _, _ = _model_inputs(
            directory, frame, valid, PermutationConfig(device="cuda", threads=6))
        guesses = predict(contexts)
        for cohort, runs in (("historical", PLAN["historical_test_runs"]),
                             ("mainnet", PLAN["mainnet_test_runs"]), ("combined", TEST_RUNS)):
            mask = targets.run_id.isin(runs).to_numpy()
            tag = "previous" if previous else "updated"
            destination = OUTPUT / tag / architecture / cohort
            with new_directory(destination) as staging:
                result = evaluate(targets.loc[mask], guesses[mask], staging,
                                  json.loads((directory / "class_labels.json").read_text()),
                                  {"model_dir": str(directory), "cohort": cohort, "test_runs": runs})
            print("[evaluate]", tag, architecture, cohort, "macro_f1=", result["macro_f1"],
                  "detection=", result["bitcoin_detection"], flush=True)
            for run in runs if cohort != "combined" else []:
                per_run = targets.run_id.eq(run).to_numpy()
                with new_directory(OUTPUT / tag / architecture / "by-run" / run) as staging:
                    evaluate(targets.loc[per_run], guesses[per_run], staging,
                             json.loads((directory / "class_labels.json").read_text()),
                             {"model_dir": str(directory), "cohort": run})
        preexisting = set()
        for run in PLAN["mainnet_test_runs"]:
            preparation = json.loads((AUDITED / run / "preparation_summary.json").read_text())
            lab_metadata = json.loads((Path(preparation["lab_dir"]) / "metadata.json").read_text())
            sessions = pd.read_csv(AUDITED / run / "connection_flow_pairing.csv")
            before = sessions[
                sessions.pairing_status.eq("matched")
                & sessions.transport_protocol.eq("v2")
                & sessions.connected_timestamp.lt(lab_metadata["capture_started_at"])
            ]
            preexisting.update((run, str(flow)) for flow in before.flow_id.dropna())
        mask = np.array([(run, str(flow)) in preexisting for run, flow in
                         targets[["run_id", "flow_id"]].itertuples(index=False, name=None)])
        if mask.any():
            with new_directory(OUTPUT / tag / architecture / "mainnet-preexisting-v2") as staging:
                evaluate(targets.loc[mask], guesses[mask], staging,
                         json.loads((directory / "class_labels.json").read_text()),
                         {"model_dir": str(directory), "cohort": "mainnet-preexisting-v2",
                          "scope": "positive v2 only; detection recall, not mixed-traffic precision"})
        del contexts, predict


def explain(only_architecture=None):
    for cohort, runs in (("historical", PLAN["historical_test_runs"]),
                         ("mainnet", PLAN["mainnet_test_runs"])):
        paths = [(ROOT / "data" if run.startswith("ml-v2-") else AUDITED) / run / "event_samples.csv"
                 for run in runs]
        for architecture in ([only_architecture] if only_architecture else ("xgboost", "cnn")):
            destination = ROOT / "artifacts/explanations" / f"mainnet-update-{TAG}-{architecture}-{cohort}-permutation"
            explain_permutation(paths, model_dir(architecture), destination, runs,
                                PermutationConfig(max_samples=4096, device="cuda", threads=6))
        if only_architecture != "cnn":
            explain_xgboost(paths, model_dir("xgboost"),
                            ROOT / "artifacts/explanations" / f"mainnet-update-{TAG}-xgboost-{cohort}-shap",
                            runs, ExplainConfig(max_samples=4096, threads=6))


def explain_baseline(only_architecture=None):
    runs = PLAN["mainnet_test_runs"]
    paths = [AUDITED / run / "event_samples.csv" for run in runs]
    for architecture in ([only_architecture] if only_architecture else ("xgboost", "cnn")):
        explain_permutation(paths, model_dir(architecture, previous=True),
                            ROOT / "artifacts/explanations" / f"mainnet-update-{TAG}-previous-{architecture}-mainnet-permutation",
                            runs, PermutationConfig(max_samples=4096, device="cuda", threads=4))


def explain_census(only_architecture=None):
    for previous in (False, True):
        cohorts = [("mainnet", PLAN["mainnet_test_runs"])]
        if not previous:
            cohorts.insert(0, ("historical", PLAN["historical_test_runs"]))
        for cohort, runs in cohorts:
            paths = [(ROOT / "data" if run.startswith("ml-v2-") else AUDITED) / run / "event_samples.csv"
                     for run in runs]
            for architecture in ([only_architecture] if only_architecture else ("xgboost", "cnn")):
                tag = "previous-" if previous else ""
                explain_permutation(paths, model_dir(architecture, previous),
                                    ROOT / "artifacts/explanations" / f"mainnet-update-{TAG}-{tag}{architecture}-{cohort}-permutation-full",
                                    runs, PermutationConfig(max_samples=0, device="cuda", threads=6))


def ablate():
    """Refit two diagnostic attackers; this is not a padding/shaping simulation."""
    from xgboost import XGBClassifier
    from bip324_traffic_ml.explanation.xgboost import FEATURE_GROUPS
    from bip324_traffic_ml.training.data import split_runs

    frame = load_datasets(inputs())
    split = split_runs(frame, TEST_RUNS)
    features = feature_frame(frame)
    train_rows = frame.iloc[split.train]
    classes = sorted(train_rows.label_activity.unique())
    y = pd.Categorical(train_rows.label_activity, categories=classes).codes
    counts = np.bincount(y, minlength=len(classes))
    weights = np.minimum(len(y) / (len(classes) * counts[y]), 20)
    history = set().union(*(FEATURE_GROUPS[group] for group in
                           ("connection_age", "whole_flow", "opening_exchange")))
    sizes = {column for column in FEATURE_COLUMNS
             if ("bytes" in column or "packet_count" in column or "packets_" in column
                 or column.startswith(("first_payload_", "initial_flight_"))
                 or column == "byte_direction_ratio")}
    # Rate columns contain bytes indirectly; hiding only the raw bytes is not
    # an effective feature removal if byte-rate measurements remain visible.
    sizes.update(column for column in FEATURE_COLUMNS if "density_bytes" in column)
    settings = dict(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                    colsample_bytree=0.8, min_child_weight=2, reg_lambda=1.0,
                    objective="multi:softprob", num_class=len(classes), eval_metric="mlogloss",
                    random_state=42, n_jobs=6)
    for variant, excluded in (("without_connection_history", history),
                              ("without_size_and_volume", sizes)):
        selected = [name for name in FEATURE_COLUMNS if name not in excluded]
        with new_directory(OUTPUT / "ablations" / variant) as destination:
            print("[ablation] fitting", variant, len(selected), "inputs", flush=True)
            model = XGBClassifier(**settings)
            model.fit(features.iloc[split.train][selected], y, sample_weight=weights)
            test = frame.iloc[split.test]
            probabilities = model.predict_proba(features.iloc[split.test][selected])
            predicted = np.asarray(classes)[probabilities.argmax(axis=1)]
            context = {"diagnostic_only": True, "experiment": variant, "architecture": "XGBoost",
                       "classes": classes,
                       "features_used": selected, "features_excluded": sorted(excluded),
                       "configuration": settings, "training_runs": split.training_runs,
                       "test_runs": split.test_runs,
                       "interpretation": "refitted classifier with selected PCAP-derived inputs removed; "
                                         "not an on-wire countermeasure experiment"}
            for cohort, runs in (("historical", PLAN["historical_test_runs"]),
                                 ("mainnet", PLAN["mainnet_test_runs"]), ("combined", TEST_RUNS)):
                target = destination / cohort
                target.mkdir()
                mask = test.run_id.isin(runs).to_numpy()
                result = evaluate(test.loc[mask], predicted[mask], target, classes, context)
                print("[ablation]", variant, cohort, "f1=", result["macro_f1_present_classes"], flush=True)
            # Distinct names prevent mistaking this diagnostic representation
            # for a deployable 34-feature pipeline checkpoint.
            model.save_model(destination / "diagnostic_booster.ubj")
            write_json(destination / "class_labels.json", classes)
            write_json(destination / "experiment.json", context)


def detection_all(only_architecture=None):
    paths = [AUDITED / run / "event_samples.csv" for run in PLAN["mainnet_test_runs"]]
    frame = load_datasets(paths)
    keys = ["run_id", "flow_id", "bucket_index"]
    if frame.duplicated(keys).any():
        raise ValueError("duplicate observation keys")
    index = pd.MultiIndex.from_frame(frame[keys])
    for previous in (True, False):
        tag = "previous" if previous else "updated"
        for architecture in ([only_architecture] if only_architecture else ("xgboost", "cnn")):
            scored = pd.read_csv(OUTPUT / tag / architecture / "mainnet/test_predictions.csv")
            guesses = scored.set_index(keys).model_prediction.reindex(index).to_numpy(dtype=object)
            missing = np.flatnonzero(pd.isna(guesses))
            if not frame.iloc[missing].label_activity.eq("ambiguous").all():
                raise ValueError("an unambiguous window is missing its scored prediction")
            if len(missing):
                contexts, predict, _, _ = _model_inputs(model_dir(architecture, previous), frame, missing,
                                                       PermutationConfig(device="cuda", threads=6))
                guesses[missing] = predict(contexts)
                del contexts, predict
            with new_directory(OUTPUT / tag / architecture / "mainnet-all-windows") as destination:
                report = evaluate_transport_windows(frame, guesses, destination,
                                                     {"cohort": "mainnet", "test_runs": PLAN["mainnet_test_runs"],
                                                      "model_dir": str(model_dir(architecture, previous))})
            print("[all-windows]", tag, architecture, report["window_detection"],
                  report["flow_detection"], flush=True)


def detection_ablations():
    from xgboost import Booster, DMatrix

    frame = load_datasets([AUDITED / run / "event_samples.csv" for run in PLAN["mainnet_test_runs"]])
    for variant in ("without_connection_history", "without_size_and_volume"):
        directory = OUTPUT / "ablations" / variant
        metadata = json.loads((directory / "experiment.json").read_text())
        classes = json.loads((directory / "class_labels.json").read_text())
        model = Booster(model_file=directory / "diagnostic_booster.ubj")
        model.set_param({"nthread": 6})
        probabilities = model.predict(DMatrix(feature_frame(frame)[metadata["features_used"]], nthread=6))
        guesses = np.asarray(classes)[probabilities.argmax(axis=1)]
        with new_directory(directory / "mainnet-all-windows") as destination:
            result = evaluate_transport_windows(frame, guesses, destination, metadata)
        print("[ablation-all-windows]", variant, result["window_detection"], result["flow_detection"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "baseline", "train-xgboost", "train-cnn", "evaluate", "explain", "explain-baseline", "explain-census", "ablate", "detection-all", "detection-ablations"))
    parser.add_argument("--architecture", choices=("xgboost", "cnn"),
                        help="Limit evaluate/explain/baseline to one architecture.")
    parser.add_argument("--tag", default="20261109", help="New artifact/model tag for a repeat; never overwrites outputs.")
    args = parser.parse_args()
    from bip324_traffic_ml.preparation import validate_run_id
    TAG = validate_run_id(args.tag)
    OUTPUT = ROOT / "artifacts/evaluation" / f"mainnet-update-{TAG}"
    if args.stage == "prepare":
        prepare()
    elif args.stage == "baseline":
        evaluate_models(previous=True, only_architecture=args.architecture)
    elif args.stage.startswith("train-"):
        train(args.stage.removeprefix("train-"))
    elif args.stage == "evaluate":
        evaluate_models(only_architecture=args.architecture)
    elif args.stage == "ablate":
        ablate()
    elif args.stage == "detection-all":
        detection_all(only_architecture=args.architecture)
    elif args.stage == "explain-baseline":
        explain_baseline(only_architecture=args.architecture)
    elif args.stage == "detection-ablations":
        detection_ablations()
    elif args.stage == "explain-census":
        explain_census(only_architecture=args.architecture)
    else:
        explain(only_architecture=args.architecture)

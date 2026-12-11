"""Frozen steady-state update: new-only, all-domain mixture, and prefix-free mixture."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from bip324_traffic_ml.artifacts import file_identity, new_directory, write_json
from bip324_traffic_ml.diagnostics.handshake import post_prefix_view
from bip324_traffic_ml.explanation.permutation import PermutationConfig, _model_inputs, explain_permutation
from bip324_traffic_ml.explanation.xgboost import ExplainConfig, explain_xgboost
from bip324_traffic_ml.training.data import load_datasets

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "plan.json").read_text())
INPUTS = [ROOT / p for p in json.loads((HERE / "dataset_inputs.json").read_text())]
TEST_RUNS = PLAN["old_test_runs"] + PLAN["steady_test_runs"]
COHORTS = [("previous_profiles", PLAN["old_test_runs"]), ("steady", PLAN["steady_test_runs"]),
           ("combined", TEST_RUNS)]
OUTPUT = ROOT / "artifacts/evaluation/steady-update-20261124"
spec = importlib.util.spec_from_file_location("opening_diagnostic", HERE.parent / "handshake-dependence-20261121/run.py")
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)


def model_dir(variant, architecture):
    return ROOT / "models" / f"steady-update-20261124-{variant}-{architecture}"


def train(args):
    variants = ("steady_only", "mixed_full", "mixed_post_prefix") if args.variant == "all" else (args.variant,)
    for variant in variants:
        for architecture in architectures(args):
            destination = (OUTPUT / variant / architecture if variant == "mixed_post_prefix"
                           else model_dir(variant, architecture))
            if destination.exists():
                print("[skip]", destination, flush=True)
                continue
            paths = [p for p in INPUTS if p.parent.name.startswith("ml-steady-v1-")] if variant == "steady_only" else INPUTS
            print("[stage] train", variant, architecture, flush=True)
            if variant == "mixed_post_prefix":
                full = load_datasets(paths)
                frame = post_prefix_view(full, 30)
                if frame.label_handshake.gt(0).any():
                    raise ValueError("handshake flags survive passive cutoff")
                settings = SimpleNamespace(threads=args.threads, epochs=32, device=args.device, cutoff=30)
                with new_directory(destination) as staging:
                    diagnostic.fit(frame, "post_prefix", architecture, settings, staging,
                                   test_runs=TEST_RUNS, cohorts=COHORTS)
                del frame, full
            else:
                tests = PLAN["steady_test_runs"] if variant == "steady_only" else TEST_RUNS
                if architecture == "xgboost":
                    from bip324_traffic_ml.training.xgboost import XGBoostConfig, train_xgboost
                    train_xgboost(paths, destination, tests, XGBoostConfig(threads=args.threads))
                else:
                    from bip324_traffic_ml.training.temporal import CNNConfig, train_cnn
                    train_cnn(paths, destination, tests, CNNConfig(device=args.device, threads=args.threads))


def heldout_frame():
    return load_datasets([p for p in INPUTS if p.parent.name in TEST_RUNS])


def evaluate_models(args, conditions=None):
    if conditions is None and args.variant in {"steady_only", "mixed_full"}:
        conditions = (args.variant,)
    frame = heldout_frame()
    late = frame.seconds_from_flow_start.ge(30).to_numpy()
    for condition in (conditions or ("previous_frozen", "steady_only", "mixed_full")):
        for architecture in architectures(args):
            destination = OUTPUT / condition / architecture
            if destination.exists():
                print("[skip]", destination, flush=True)
                continue
            directory = (ROOT / "models" / f"mainnet-updated-20261109-{architecture}"
                         if condition == "previous_frozen" else model_dir(condition, architecture))
            manifest = json.loads((directory / "training_manifest.json").read_text())
            if set(TEST_RUNS) & set(manifest["training_runs"]):
                raise ValueError("test contamination in checkpoint")
            contexts, predict, _, _ = _model_inputs(directory, frame, np.arange(len(frame)),
                PermutationConfig(device=args.device, threads=args.threads))
            predicted = predict(contexts)
            classes = json.loads((directory / "class_labels.json").read_text())
            metadata = {"condition": condition, "architecture": architecture,
                        "model_dir": str(directory), "test_runs": TEST_RUNS}
            with new_directory(destination) as staging:
                for scope, mask in (("all_windows", np.ones(len(frame), dtype=bool)), ("post_30s", late)):
                    target = staging / scope
                    target.mkdir()
                    diagnostic.save_evaluations(frame.loc[mask], predicted[mask], classes, target,
                                               {**metadata, "scope": scope}, COHORTS)
            del contexts, predict


def explain(args):
    paths = [p for p in INPUTS if p.parent.name in PLAN["steady_test_runs"]]
    for architecture in architectures(args):
        destination = ROOT / "artifacts/explanations" / f"steady-update-20261124-{architecture}-permutation-full"
        if not destination.exists():
            explain_permutation(paths, model_dir("mixed_full", architecture), destination,
                                PLAN["steady_test_runs"],
                                PermutationConfig(max_samples=0, repeats=3, device=args.device, threads=args.threads))
    if args.architecture != "cnn":
        destination = ROOT / "artifacts/explanations/steady-update-20261124-xgboost-shap"
        if not destination.exists():
            explain_xgboost(paths, model_dir("mixed_full", "xgboost"), destination,
                            PLAN["steady_test_runs"], ExplainConfig(max_samples=4096, threads=args.threads))


def architectures(args):
    return ("xgboost", "cnn") if args.architecture == "both" else (args.architecture,)


def validate():
    before = json.loads((HERE / "preservation-before.json").read_text())
    changed = [p for p, stat in before.items() if not Path(p).exists() or
               [Path(p).stat().st_size, Path(p).stat().st_mtime_ns] != stat]
    if changed:
        raise ValueError(f"original inputs/models changed: {changed}")
    audit = json.loads((HERE / "audit.json").read_text())
    if audit["dataset_sources"] != [file_identity(p) for p in INPUTS]:
        raise ValueError("dataset provenance changed")
    write_json(HERE / "validation.json", {"original_files_checked": len(before), "changed": changed})
    print("[preservation]", len(before), "original files unchanged", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "baseline", "evaluate", "explain", "validate", "all"))
    parser.add_argument("--variant", choices=("all", "steady_only", "mixed_full", "mixed_post_prefix"), default="all")
    parser.add_argument("--architecture", choices=("both", "xgboost", "cnn"), default="both")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    validate()
    if args.stage in ("train", "all"):
        train(args)
    if args.stage in ("evaluate", "all"):
        evaluate_models(args)
    if args.stage == "baseline":
        evaluate_models(args, ("previous_frozen",))
    if args.stage in ("explain", "all"):
        explain(args)
    validate()


if __name__ == "__main__":
    main()

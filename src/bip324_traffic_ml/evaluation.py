"""Common metrics for all architectures; ground truth is never an inference input."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from .artifacts import write_json


def detection_metrics(truth, predicted) -> dict:
    truth, predicted = np.asarray(truth, dtype=bool), np.asarray(predicted, dtype=bool)
    tp = int((truth & predicted).sum())
    tn = int((~truth & ~predicted).sum())
    fp = int((~truth & predicted).sum())
    fn = int((truth & ~predicted).sum())
    return {
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "positive_samples": tp + fn,
        "negative_samples": tn + fp,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "false_negative_rate": fn / (fn + tp) if fn + tp else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "accuracy": (tp + tn) / len(truth) if len(truth) else None,
    }


def aggregate_flows(predictions: pd.DataFrame) -> pd.DataFrame:
    """Majority vote after mapping activities to v2/other; ties retain legacy v2 vote."""
    keys = ["run_id", "flow_id"]
    values = predictions.assign(_positive=predictions.model_prediction.ne("other"))
    grouped = values.groupby(keys, sort=True)
    flows = grouped.agg(window_count=("_positive", "size"),
                        predicted_bitcoin_window_fraction=("_positive", "mean"))
    flows["predicted_connection"] = np.where(
        flows.predicted_bitcoin_window_fraction.ge(0.5), "bitcoin_v2", "other")
    counts = values.groupby(keys + ["model_prediction"], sort=True).size().reset_index(name="count")
    activities = {}
    for run, flow, activity, count in counts.itertuples(index=False, name=None):
        activities.setdefault((run, flow), {})[activity] = int(count)
    flows["predicted_activity_counts"] = [json.dumps(activities[key], sort_keys=True)
                                         for key in flows.index]
    if "label_activity" in predictions:
        truth = predictions.assign(_actual=predictions.label_activity.ne("other")).groupby(keys)
        if truth["_actual"].nunique().gt(1).any():
            raise ValueError("inconsistent connection labels within a run/flow")
        flows["actual_connection"] = np.where(truth["_actual"].first().reindex(flows.index),
                                               "bitcoin_v2", "other")
    columns = ["run_id", "flow_id", "window_count", "predicted_connection",
               "predicted_bitcoin_window_fraction", "predicted_activity_counts"]
    if "actual_connection" in flows:
        columns.append("actual_connection")
    return flows.reset_index()[columns]


def evaluate_transport_windows(frame: pd.DataFrame, predicted, output_dir: Path, context: dict) -> dict:
    """Score detection over all known transports, including mixed-activity windows.

    Ambiguous activity is not unknown transport. This uses the same multiclass
    predictions folded to v2/other; it does not introduce a second classifier.
    """
    predicted = np.asarray(predicted, dtype=str)
    if len(predicted) != len(frame) or "label_transport" not in frame:
        raise ValueError("full-window detection requires predictions and transport ground truth")
    known = frame.label_transport.isin(["other", "bitcoin_v1", "bitcoin_v2"])
    if not known.any():
        raise ValueError("no known transport ground truth")
    columns = [c for c in ("run_id", "flow_id", "bucket_index", "timestamp", "label_activity",
                           "label_transport", "noise_family") if c in frame]
    rows = frame[columns].copy()
    rows["model_prediction"] = predicted
    rows.to_csv(output_dir / "all_window_predictions.csv", index=False)
    scored = rows.loc[known].assign(
        label_activity=np.where(frame.loc[known, "label_transport"].eq("bitcoin_v2"),
                                "bitcoin_v2_other", "other"))
    flows = aggregate_flows(scored)
    flows.to_csv(output_dir / "flow_predictions.csv", index=False)
    metrics = {
        **context,
        "observation_windows": len(frame),
        "scored_windows": int(known.sum()),
        "unknown_transport_windows_excluded": int((~known).sum()),
        "ambiguous_activity_windows_included": int((known & frame.label_activity.eq("ambiguous")).sum()),
        "window_detection": detection_metrics(frame.loc[known, "label_transport"].eq("bitcoin_v2"),
                                               predicted[known.to_numpy()] != "other"),
        "flow_detection": {"flows": len(flows), **detection_metrics(
            flows.actual_connection.eq("bitcoin_v2"), flows.predicted_connection.eq("bitcoin_v2"))},
        "policy": "All supported payload windows with known transport, including ambiguous activity; "
                  "same multiclass model, majority vote across all scored windows; ties vote v2.",
    }
    write_json(output_dir / "metrics.json", metrics)
    return metrics


def evaluate(
    test: pd.DataFrame,
    predicted,
    output_dir: Path,
    classes: list[str],
    context: dict,
    confidence=None,
) -> dict:
    truth = test["label_activity"].to_numpy(dtype=str)
    predicted = np.asarray(predicted, dtype=str)
    labels = sorted(set(classes) | set(truth))
    columns = [
        c
        for c in (
            "run_id",
            "flow_id",
            "bucket_index",
            "timestamp",
            "label_activity",
            "noise_family",
            "traffic_class",
        )
        if c in test
    ]
    predictions = test[columns].copy()
    predictions["model_prediction"] = predicted
    if confidence is not None:
        predictions["model_confidence"] = confidence
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    confusion = pd.DataFrame(
        confusion_matrix(truth, predicted, labels=labels), index=labels, columns=labels
    )
    confusion.index.name = "actual"
    confusion.to_csv(output_dir / "confusion_matrix.csv")
    flows = aggregate_flows(predictions)
    flows.to_csv(output_dir / "flow_predictions.csv", index=False)
    pd.crosstab(flows["actual_connection"], flows["predicted_connection"]).to_csv(
        output_dir / "flow_confusion_matrix.csv"
    )
    noise_report = pd.DataFrame(
        columns=["noise_family", "samples", "bitcoin_false_positives", "false_positive_rate"]
    )
    if "noise_family" in predictions:
        noise = predictions[predictions["label_activity"].eq("other")].copy()
        noise["noise_family"] = noise["noise_family"].fillna("unknown")
        noise["bitcoin_false_positive"] = noise["model_prediction"].ne("other")
        if not noise.empty:
            noise_report = (
                noise.groupby("noise_family", dropna=False)
                .agg(
                    samples=("bitcoin_false_positive", "size"),
                    bitcoin_false_positives=("bitcoin_false_positive", "sum"),
                )
                .reset_index()
            )
            noise_report["false_positive_rate"] = (
                noise_report["bitcoin_false_positives"] / noise_report["samples"]
            )
    noise_report.to_csv(output_dir / "confusion_by_noise_family.csv", index=False)
    metrics = {
        **context,
        "classes_trained": classes,
        "classes_in_test": sorted(set(truth)),
        "test_samples": len(test),
        "test_flows": len(flows),
        "test_class_counts": test["label_activity"].value_counts().to_dict(),
        "accuracy": float(accuracy_score(truth, predicted)),
        "error_rate": float(np.mean(truth != predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "macro_f1": float(
            f1_score(truth, predicted, labels=labels, average="macro", zero_division=0)
        ),
        "macro_f1_present_classes": float(
            f1_score(truth, predicted, labels=sorted(set(truth)), average="macro", zero_division=0)
        ),
        "absent_test_classes": sorted(set(labels) - set(truth)),
        "per_class": classification_report(
            truth, predicted, labels=labels, output_dict=True, zero_division=0
        ),
        "bitcoin_detection": detection_metrics(truth != "other", predicted != "other"),
        "flow_detection": {
            "flows": len(flows),
            **detection_metrics(
                flows["actual_connection"].eq("bitcoin_v2"),
                flows["predicted_connection"].eq("bitcoin_v2"),
            ),
        },
        "noise_confusion": noise_report.to_dict(orient="records"),
        "unseen_test_classes": sorted(set(truth) - set(classes)),
        "flow_vote_tie_policy": "bitcoin_v2 (legacy-compatible)",
    }
    write_json(output_dir / "metrics.json", metrics)
    return metrics

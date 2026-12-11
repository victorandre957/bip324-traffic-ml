import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from bip324_traffic_ml.features import FEATURE_COLUMNS, feature_frame
from bip324_traffic_ml.inference import predict
from bip324_traffic_ml.training.data import load_datasets, split_runs
from bip324_traffic_ml.training.xgboost import XGBoostConfig, train_xgboost
from bip324_traffic_ml.evaluation import detection_metrics, aggregate_flows, evaluate, evaluate_transport_windows
from helpers import activity_dataset


class TrainingTest(unittest.TestCase):
    def test_validation_only_and_randomized_ports_are_never_fit_accidentally(self):
        for restricted in ({"dataset_purpose": "validation-only", "p2p_port_mode": "fixed"},
                           {"dataset_purpose": "training", "p2p_port_mode": "randomized"}):
            with self.subTest(restricted=restricted), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                for i in range(3):
                    directory = root / str(i)
                    directory.mkdir()
                    activity_dataset(directory / "event_samples.csv", f"run-{i}")
                    info = restricted if i == 2 else {"dataset_purpose": "training"}
                    (directory / "preparation_summary.json").write_text(json.dumps(info))
                frame = load_datasets([root])
                self.assertEqual(frame.attrs["evaluation_only_runs"], ["run-2"])
                with self.assertRaisesRegex(ValueError, "cannot enter training"):
                    split_runs(frame, ["run-1"])
                split = split_runs(frame, ["run-2"])
                self.assertEqual(split.training_runs, ["run-0", "run-1"])

    def test_feature_allowlist_rejects_new_numeric_label_leakage(self):
        frame = pd.DataFrame([{c: 1 for c in FEATURE_COLUMNS}])
        for column in (
            "node_number",
            "event_timestamp",
            "label_new",
            "peer_id",
            "endpoint_a_port",
            "noise_family_code",
        ):
            frame[column] = 999
        self.assertEqual(list(feature_frame(frame)), list(FEATURE_COLUMNS))
        with self.assertRaisesRegex(ValueError, "missing passive features"):
            feature_frame(frame.drop(columns=[FEATURE_COLUMNS[0]]))
        frame[FEATURE_COLUMNS[0]] = np.inf
        with self.assertRaisesRegex(ValueError, "NaN or infinity"):
            feature_frame(frame)

    def test_phase_encoding_is_stable_when_categories_absent(self):
        frame = pd.DataFrame([{c: 1 for c in FEATURE_COLUMNS if not c.startswith("phase_")}])
        frame["phase"] = "steady_state"
        features = feature_frame(frame)
        self.assertEqual(features.phase_handshake.iloc[0], 0)
        self.assertEqual(features.phase_steady_state.iloc[0], 1)
        self.assertEqual(len(features.columns), 34)

    def test_all_datasets_used_and_duplicate_inputs_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for i in range(3):
                directory = root / str(i)
                directory.mkdir()
                activity_dataset(directory / "event_samples.csv", f"run-{i}")
            frame = load_datasets([root])
            split = split_runs(frame, ["run-2"])
            self.assertEqual(set(frame.iloc[split.train].run_id), {"run-0", "run-1"})
            self.assertEqual(set(frame.iloc[split.test].run_id), {"run-2"})
            with self.assertRaisesRegex(ValueError, "more than once"):
                load_datasets([root, root / "0/event_samples.csv"])

    def test_xgboost_roundtrip_prediction_without_labels(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            paths = [root / f"run-{i}.csv" for i in range(3)]
            for i, path in enumerate(paths):
                frame = activity_dataset(path, f"run-{i}")
            result = train_xgboost(
                paths, root / "model", ["run-2"], XGBoostConfig(trees=4, threads=1)
            )
            self.assertTrue(result["coverage_complete"])
            self.assertEqual(result["feature_count"], 34)
            self.assertEqual(result["test_flows"], 8)
            self.assertIn("false_positive_rate", result["flow_detection"])
            frame.drop(columns=["label_activity", "noise_family"]).to_csv(
                root / "observations.csv", index=False
            )
            predict(root / "observations.csv", root / "model", root / "predictions")
            scored = pd.read_csv(root / "model/test_predictions.csv")
            predicted = pd.read_csv(root / "predictions/window_predictions.csv")
            self.assertEqual(scored.model_prediction.tolist(), predicted.model_prediction.tolist())
            before = (root / "model/model.json").read_bytes()
            with self.assertRaises(FileExistsError):
                train_xgboost(paths, root / "model", ["run-2"], XGBoostConfig(trees=1, threads=1))
            self.assertEqual((root / "model/model.json").read_bytes(), before)

    def test_predict_everything_bitcoin_has_full_noise_false_positive_rate(self):
        metrics = detection_metrics([False, False, True], [True, True, True])
        self.assertEqual(metrics["false_positive_rate"], 1)
        self.assertEqual(metrics["false_negative_rate"], 0)
        self.assertAlmostEqual(metrics["precision"], 1 / 3)
        self.assertEqual(metrics["recall"], 1)
        self.assertIsNone(detection_metrics([False], [False])["recall"])
        rows = pd.DataFrame(
            {
                "run_id": ["a"] * 3,
                "flow_id": ["x"] * 3,
                "model_prediction": ["other", "other", "handshake"],
            }
        )
        self.assertEqual(aggregate_flows(rows).predicted_connection.iloc[0], "other")

    def test_absent_activity_classes_are_reported_separately(self):
        rows = pd.DataFrame({"run_id": ["a", "a"], "flow_id": ["noise", "bitcoin"],
                             "label_activity": ["other", "handshake"]})
        with tempfile.TemporaryDirectory() as d:
            report = evaluate(rows, ["other", "other"], Path(d),
                              ["other", "handshake", "block"], {})
        self.assertEqual(report["absent_test_classes"], ["block"])
        self.assertAlmostEqual(report["macro_f1"], (2 / 3) / 3)
        self.assertAlmostEqual(report["macro_f1_present_classes"], (2 / 3) / 2)

    def test_full_window_detection_scores_mixed_activity_but_not_unknown_transport(self):
        rows = pd.DataFrame({"run_id": ["a"] * 4, "flow_id": ["v2", "v2", "noise", "unknown"],
                             "label_activity": ["inventory", "ambiguous", "other", "ambiguous"],
                             "label_transport": ["bitcoin_v2", "bitcoin_v2", "other", "unknown"]})
        with tempfile.TemporaryDirectory() as d:
            report = evaluate_transport_windows(rows, ["inventory", "other", "handshake", "other"], Path(d), {})
        self.assertEqual(report["scored_windows"], 3)
        self.assertEqual(report["unknown_transport_windows_excluded"], 1)
        self.assertEqual(report["ambiguous_activity_windows_included"], 1)
        self.assertEqual(report["window_detection"]["false_negative"], 1)
        self.assertEqual(report["window_detection"]["false_positive"], 1)
        self.assertEqual(report["flow_detection"]["false_negative"], 0)  # tie votes v2

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch missing")
    def test_cnn_roundtrip_and_train_only_normalization(self):
        from bip324_traffic_ml.training.temporal import CNNConfig, _normalise, train_cnn

        normalized, means, _ = _normalise(
            np.array([[0.0], [1.0], [1e9]], dtype=np.float32), np.array([0, 1])
        )
        self.assertAlmostEqual(means[0], np.log(2) / 2, places=6)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            paths = [root / f"run-{i}.csv" for i in range(3)]
            for i, path in enumerate(paths):
                frame = activity_dataset(path, f"run-{i}")
            result = train_cnn(
                paths,
                root / "model",
                ["run-2"],
                CNNConfig(epochs=1, batch_size=16, threads=1, device="cpu", channels=8),
            )
            self.assertEqual(result["test_flows"], 8)
            frame.drop(columns=["label_activity", "noise_family"]).to_csv(
                root / "obs.csv", index=False
            )
            predict(root / "obs.csv", root / "model", root / "predictions", batch_size=16)
            truth = pd.read_csv(root / "model/test_predictions.csv")
            inferred = pd.read_csv(root / "predictions/window_predictions.csv")
            self.assertEqual(truth.model_prediction.tolist(), inferred.model_prediction.tolist())

    def test_hidden_partial_preparation_is_not_a_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            partial = root / ".seed-pending"
            partial.mkdir()
            activity_dataset(partial / "event_samples.csv", "unfinished")
            complete = root / "seed"
            complete.mkdir()
            activity_dataset(complete / "event_samples.csv", "complete")
            frame = load_datasets([root])
            self.assertEqual(set(frame.run_id), {"complete"})

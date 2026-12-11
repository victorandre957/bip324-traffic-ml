import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import evaluate_fresh as fresh


class FreshEvaluationTests(unittest.TestCase):
    def frame(self):
        frame = pd.DataFrame({
            "run_id": ["new-validation"] * 2, "flow_id": ["a", "b"],
            "bucket_index": [0, 0], "label_activity": ["inventory", "other"],
            "label_transport": ["bitcoin_v2", "other"],
        })
        frame.attrs["evaluation_only_runs"] = ["new-validation"]
        return frame

    def test_rejects_training_overlap(self):
        with self.assertRaisesRegex(ValueError, "Training overlap"):
            fresh.validate_holdout(self.frame(), {"example": {"training_runs": ["new-validation"]}})

    def test_rejects_missing_validation_marker(self):
        frame = self.frame()
        frame.attrs.clear()
        with self.assertRaisesRegex(ValueError, "validation-only"):
            fresh.validate_holdout(frame, {})

    def test_outputs_both_metrics_for_all_frozen_models(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "evaluation"
            with patch("sys.argv", ["evaluate_fresh.py", "--data-dir", directory,
                                    "--output-dir", str(output)]), \
                 patch.object(fresh, "load_datasets", return_value=self.frame()), \
                 patch.object(fresh, "infer", return_value=(np.array(["inventory", "other"]), None)):
                fresh.main()
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(len(summary["records"]), 4)
            for record in summary["records"]:
                self.assertFalse(record["retrained"])
                self.assertEqual(record["transport"]["flow_detection"]["false_positive"], 0)
                self.assertEqual(record["activity"]["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()

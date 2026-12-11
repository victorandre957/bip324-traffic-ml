import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd


class SteadyProtocolTest(unittest.TestCase):
    def test_custom_cohorts_preserve_all_window_detection_and_activity_scopes(self):
        root = Path(__file__).resolve().parents[2]
        spec = importlib.util.spec_from_file_location(
            "steady_protocol", root / "experiments/steady-update-20261124/run.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        rows = pd.DataFrame({
            "run_id": ["old", "old", "new", "new"], "flow_id": ["btc", "noise", "btc", "noise"],
            "bucket_index": [120] * 4, "label_activity": ["ambiguous", "other", "block", "other"],
            "label_transport": ["bitcoin_v2", "other", "bitcoin_v2", "other"],
            "noise_family": ["not_noise", "https", "not_noise", "https"],
        })
        cohorts = [("previous_profiles", ["old"]), ("steady", ["new"]), ("combined", ["old", "new"])]
        with tempfile.TemporaryDirectory() as directory:
            module.diagnostic.save_evaluations(rows, pd.Series(["block", "other", "block", "other"]).to_numpy(),
                ["block", "other"], Path(directory), {"condition": "fixture", "architecture": "fixture"}, cohorts)
            comparison = json.loads((Path(directory) / "comparison.json").read_text())
            self.assertEqual(set(comparison), {"previous_profiles", "steady", "combined"})
            detection = json.loads((Path(directory) / "combined/detection/metrics.json").read_text())
            activity = json.loads((Path(directory) / "combined/activity/metrics.json").read_text())
            self.assertEqual(detection["scored_windows"], 4)
            self.assertEqual(activity["test_samples"], 3)
            self.assertEqual(activity["per_class"]["block"]["support"], 1)

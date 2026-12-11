import importlib.util
import unittest

import numpy as np
import pandas as pd

from bip324_traffic_ml.diagnostics.handshake import (
    HISTORY_COLUMNS, OPENING_COLUMNS, post_prefix_view, selected_features,
)
from bip324_traffic_ml.features import FEATURE_COLUMNS


def observations():
    rows = []
    for run in ("train", "test"):
        for i, age in enumerate((0.0, 0.25, 30.0, 30.25, 31.0)):
            row = {c: float(i + 1) for c in FEATURE_COLUMNS}
            row.update(run_id=run, flow_id="same-id", bucket_index=int(age * 4),
                       seconds_from_flow_start=age, bytes_total=(i + 1) * 10.0,
                       label_activity="other", phase="steady_state")
            # Reverse direction resumes one row later than the forward one.
            row["packet_count_b_to_a"] = int(i >= 3)
            rows.append(row)
    return pd.DataFrame(rows)


class HandshakeDiagnosticTest(unittest.TestCase):
    def test_no_removed_packet_or_opening_value_survives_in_selected_inputs(self):
        frame = observations()
        before = frame.copy(deep=True)
        clean = post_prefix_view(frame)
        altered = frame.copy()
        altered.loc[altered.seconds_from_flow_start.lt(30), list(FEATURE_COLUMNS)] = 1e9
        altered.loc[frame.seconds_from_flow_start.lt(30), "seconds_from_flow_start"] = 0
        altered.loc[:, [c for c in HISTORY_COLUMNS if c != "seconds_from_flow_start"]] = 8e8
        # This changes labels and prefix evidence, never passive row selection.
        altered["label_activity"] = "handshake"
        changed = post_prefix_view(altered)
        np.testing.assert_array_equal(selected_features(clean, "post_prefix"),
                                      selected_features(changed, "post_prefix"))
        self.assertEqual(len(selected_features(clean, "post_prefix").columns), 22)
        pd.testing.assert_frame_equal(frame, before)

    def test_context_and_directional_gap_do_not_reference_prefix_or_other_run(self):
        clean = post_prefix_view(observations())
        for _, run in clean.groupby("run_id"):
            self.assertEqual(run.bytes_total_lag_1.tolist(), [0, 30, 40])
            self.assertEqual(run.bytes_previous_4_buckets.tolist(), [0, 30, 70])
            self.assertEqual(run.previous_bucket_gap_seconds_a_to_b.tolist(), [0, 4, 5])
            self.assertEqual(run.previous_bucket_gap_seconds_b_to_a.tolist(), [3, 0, 5])
    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch missing")
    def test_cnn_context_cannot_reach_removed_prefix(self):
        clean = post_prefix_view(observations())
        from bip324_traffic_ml.training.temporal import neighbor_indices
        neighbors = neighbor_indices(clean, 4)
        for row, context in enumerate(neighbors):
            for index in context[context < len(clean)]:
                self.assertEqual(clean.run_id.iloc[row], clean.run_id.iloc[index])
                self.assertGreaterEqual(clean.seconds_from_flow_start.iloc[index], 30)

    def test_opening_ablation_removes_only_five_features(self):
        frame = observations()
        selected = selected_features(frame, "without_opening")
        self.assertEqual(len(selected.columns), 29)
        self.assertFalse(set(OPENING_COLUMNS) & set(selected))
        self.assertIn("duration_seconds", selected)

    def test_bad_cutoff_and_empty_view_rejected(self):
        for cutoff in (0, -1, np.nan, np.inf, 100):
            with self.subTest(cutoff=cutoff), self.assertRaises(ValueError):
                post_prefix_view(observations(), cutoff)

"""Remove observed opening evidence without modifying the source observations.

The cutoff is passive and identical for Bitcoin and noise. Labels are never used
to choose retained rows or construct features. This is a representation ablation,
not a simulation of changing BIP324 packets on the wire.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..features import FEATURE_COLUMNS, feature_frame

OPENING_COLUMNS = (
    "entropy_first_payloads",
    "first_payload_a_to_b",
    "first_payload_b_to_a",
    "initial_flight_a_to_b",
    "initial_flight_b_to_a",
)
HISTORY_COLUMNS = OPENING_COLUMNS + (
    "seconds_from_flow_start",
    "phase_handshake",
    "phase_post_handshake_initial",
    "phase_steady_state",
    "duration_seconds",
    "packet_count",
    "payload_packet_count",
)
VARIANTS = {
    "without_opening": tuple(c for c in FEATURE_COLUMNS if c not in OPENING_COLUMNS),
    "post_prefix": tuple(c for c in FEATURE_COLUMNS if c not in HISTORY_COLUMNS),
}


def selected_features(frame: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Explicit allowlists: identifiers and labels can never become inputs."""
    return feature_frame(frame).loc[:, list(VARIANTS[variant])]


def post_prefix_view(frame: pd.DataFrame, cutoff_seconds: float = 30.0) -> pd.DataFrame:
    """Discard the opening of every flow and rebuild dependencies on that prefix.

    Original bucket IDs remain for pairing and CNN adjacency, but are not model
    inputs. Whole-flow measurements, age, phases and opening measurements must be
    excluded with selected_features(..., 'post_prefix'). Recomputing first payload
    entropy or total packet counts is impossible from the prepared windows alone.
    """
    if not np.isfinite(cutoff_seconds) or cutoff_seconds <= 0:
        raise ValueError("cutoff_seconds must be finite and positive")
    age = pd.to_numeric(frame["seconds_from_flow_start"], errors="raise")
    if not np.isfinite(age).all() or age.lt(0).any():
        raise ValueError("invalid observed flow age")
    rows = frame.loc[age.ge(cutoff_seconds)].copy()
    if rows.empty:
        raise ValueError("no payload windows remain after the passive cutoff")
    rows = rows.sort_values(["run_id", "flow_id", "bucket_index"], kind="stable")
    rows = rows.reset_index(drop=True)
    grouped = rows.groupby(["run_id", "flow_id"], sort=False)
    # Match the original feature contract's preceding nonempty-row shifts. Never
    # carry a shifted value from before the cutoff (or from another capture).
    for lag in (1, 2, 4):
        rows[f"bytes_total_lag_{lag}"] = grouped["bytes_total"].shift(lag).fillna(0)
        rows[f"bytes_total_lead_{lag}"] = grouped["bytes_total"].shift(-lag).fillna(0)
    for value, output in (("bytes_total", "bytes_previous_4_buckets"),
                          ("packets_total", "packets_previous_4_buckets")):
        rows[output] = grouped[value].transform(
            lambda values: values.shift(1).rolling(4, min_periods=1).sum()
        ).fillna(0)
    # The first retained payload in each direction may have a previous-gap value
    # referencing a removed packet. Later gaps are between two retained payloads.
    for direction in ("a_to_b", "b_to_a"):
        active = rows[f"packet_count_{direction}"].gt(0)
        first = rows.loc[active].groupby(["run_id", "flow_id"], sort=False).head(1).index
        rows.loc[first, f"previous_bucket_gap_seconds_{direction}"] = 0.0
    rows.attrs = frame.attrs.copy()
    return rows


def retention_audit(original: pd.DataFrame, retained: pd.DataFrame) -> dict:
    """Report changed population and handshake overlap; labels are audit only."""
    def describe(rows):
        result = {
            "windows": len(rows),
            "flows": len(rows[["run_id", "flow_id"]].drop_duplicates()),
            "activity_counts": rows.label_activity.value_counts().to_dict(),
        }
        if "label_transport" in rows:
            result["transport_windows"] = rows.label_transport.value_counts().to_dict()
            result["transport_flows"] = (
                rows[["run_id", "flow_id", "label_transport"]].drop_duplicates()
                .label_transport.value_counts().to_dict()
            )
        if "noise_family" in rows:
            result["noise_windows"] = rows.loc[
                rows.label_activity.eq("other"), "noise_family"
            ].fillna("unknown").value_counts().to_dict()
        if "label_handshake" in rows:
            result["handshake_flag_windows"] = int(rows.label_handshake.sum())
        return result

    return {"original": describe(original), "retained": describe(retained),
            "scope": "Only flows with payload at/after cutoff survive; short-flow results do not generalise."}

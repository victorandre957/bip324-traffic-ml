"""Flow/window activity targets and mixed-activity policy."""

from __future__ import annotations
from bisect import bisect_left
from typing import Iterable
import pandas as pd

from .schema import ACTIVITY_BY_LABEL, EVENT_LABEL_COLUMNS


def build_flow_samples(
    run_id: str,
    flows: pd.DataFrame,
    node_ips: dict[str, str],
    paired_sessions: pd.DataFrame,
    noise_ip_families: dict[str, str],
) -> pd.DataFrame:
    """Create one passive feature row and validation label per observed IP flow."""
    samples = flows.copy()
    samples["observed_is_tcp"] = samples["protocol"].eq("TCP").astype(int)
    bitcoin_ips = set(node_ips.values())
    samples["run_id"] = run_id
    samples["label_bip324"] = (
        samples["protocol"].eq("TCP")
        & samples["endpoint_a_ip"].isin(bitcoin_ips)
        & samples["endpoint_b_ip"].isin(bitcoin_ips)
    ).astype(int)
    samples["label_source"] = samples["label_bip324"].map(
        {0: "lab_background_topology", 1: "bitcoin_node_endpoints_default_v2"}
    )
    samples["label_transport"] = samples["label_bip324"].map({0: "other", 1: "bitcoin_v2"})
    for session in paired_sessions[paired_sessions["pairing_status"] == "matched"].itertuples(
        index=False
    ):
        mask = samples["flow_id"].astype(str) == str(session.flow_id)
        transport = str(session.transport_protocol)
        if transport in {"v1", "v2"}:
            samples.loc[mask, "label_bip324"] = int(transport == "v2")
            samples.loc[mask, "label_transport"] = f"bitcoin_{transport}"
            samples.loc[mask, "label_source"] = "connection_events_observed_transport"
    if "bitcoin_v2_candidate" in samples:
        samples["baseline_handshake"] = samples["bitcoin_v2_candidate"].astype(int)
    samples["noise_family"] = samples.apply(
        lambda row: _noise_family_for_flow(
            str(row.endpoint_a_ip), str(row.endpoint_b_ip), noise_ip_families
        ),
        axis=1,
    )
    samples["traffic_class"] = samples["noise_family"].map(
        lambda family: (f"noise_{family}" if family != "not_noise" else "unlabeled_non_bitcoin")
    )
    samples.loc[samples["label_transport"] == "bitcoin_v2", "traffic_class"] = "bitcoin_v2"
    samples.loc[samples["label_transport"] == "bitcoin_v1", "traffic_class"] = "bitcoin_v1"
    return samples


def _noise_family_for_flow(
    endpoint_a_ip: str, endpoint_b_ip: str, noise_ip_families: dict[str, str]
) -> str:
    families = {
        family
        for ip in (endpoint_a_ip, endpoint_b_ip)
        if (family := noise_ip_families.get(ip)) is not None
    }
    if not families:
        return "not_noise"
    if len(families) == 1:
        return next(iter(families))
    return "mixed_noise"


def label_windows(
    observations: pd.DataFrame,
    flow_samples: pd.DataFrame,
    paired_logs: pd.DataFrame,
    paired_sessions: pd.DataFrame,
    tolerance_seconds: float = 1.0,
) -> pd.DataFrame:
    """Attach targets to passive windows. All joins are explicitly many-to-one."""
    metadata = ["flow_id", "noise_family", "traffic_class", "label_transport"]
    samples = observations.merge(
        flow_samples[metadata], on="flow_id", how="left", validate="many_to_one"
    )
    for label in EVENT_LABEL_COLUMNS:
        samples[label] = 0
    v1_flow_ids = set(
        paired_sessions.loc[
            (paired_sessions["pairing_status"] == "matched")
            & (paired_sessions["transport_protocol"].astype(str) == "v1"),
            "flow_id",
        ].astype(str)
    )
    matched = paired_logs[
        (paired_logs["pairing_status"] == "matched")
        & ~paired_logs["flow_id"].astype(str).isin(v1_flow_ids)
    ].copy()
    sample_lookup = _sample_lookup(samples)
    assignments: list[tuple[int, str, float, str]] = []
    for log in matched.itertuples(index=False):
        sample_index = _nearest_sample_index(
            samples,
            str(log.flow_id),
            float(log.timestamp),
            maximum_distance_seconds=tolerance_seconds,
            lookup=sample_lookup,
        )
        if sample_index is not None:
            samples.loc[sample_index, str(log.label)] = 1
            assignments.append(
                (
                    sample_index,
                    str(log.flow_id),
                    float(log.timestamp),
                    str(log.message_type),
                )
            )
    _label_transaction_sequences(samples, assignments)
    samples["label_activity"] = activity_labels(samples)
    return samples


def activity_labels(samples: pd.DataFrame) -> pd.Series:
    """Assign one ground-truth class per observed window; retain ambiguous rows for audit."""
    labels = samples[list(ACTIVITY_BY_LABEL)].fillna(0).astype(bool).copy()
    # These specific labels imply their generic parent, rather than conflicting with it.
    labels.loc[labels["label_compact_block"], "label_block"] = False
    labels.loc[labels["label_transaction_sequence"], "label_transaction"] = False
    active_count = labels.sum(axis=1)
    result = (
        samples["label_transport"]
        .map({"other": "other", "bitcoin_v1": "other", "bitcoin_v2": "bitcoin_v2_other"})
        .fillna("ambiguous")
    )
    for column, activity in ACTIVITY_BY_LABEL.items():
        result.loc[
            (samples["label_transport"] == "bitcoin_v2") & labels[column] & (active_count == 1)
        ] = activity
    result.loc[(samples["label_transport"] == "bitcoin_v2") & (active_count > 1)] = "ambiguous"
    # A full-block transfer commonly shares a 250 ms window with the getdata
    # that requested it. In the validated coverage captures, block message
    # bytes dominate every such window, so retain the block class. Keep a
    # simultaneous handshake ambiguous because its phase is a distinct event.
    result.loc[
        (samples["label_transport"] == "bitcoin_v2")
        & labels["label_block"]
        & ~labels["label_handshake"],
    ] = "block"
    return result


def _sample_lookup(samples: pd.DataFrame) -> dict[str, tuple[list[float], list[int]]]:
    lookup: dict[str, tuple[list[float], list[int]]] = {}
    for flow_id, group in samples.groupby("flow_id", sort=False):
        ordered = group.sort_values("timestamp")
        lookup[str(flow_id)] = (
            ordered["timestamp"].astype(float).tolist(),
            ordered.index.astype(int).tolist(),
        )
    return lookup


def _nearest_sample_index(
    samples: pd.DataFrame,
    flow_id: str,
    timestamp: float,
    maximum_distance_seconds: float | None = None,
    lookup: dict[str, tuple[list[float], list[int]]] | None = None,
) -> int | None:
    times, indices = (lookup or _sample_lookup(samples)).get(flow_id, ([], []))
    if not times:
        return None
    position = bisect_left(times, timestamp)
    choices = [p for p in (position - 1, position) if 0 <= p < len(times)]
    nearest = min(choices, key=lambda p: abs(times[p] - timestamp))
    if (
        maximum_distance_seconds is not None
        and abs(times[nearest] - timestamp) > maximum_distance_seconds
    ):
        return None
    return indices[nearest]


def _label_transaction_sequences(
    samples: pd.DataFrame,
    assignments: Iterable[tuple[int, str, float, str]],
) -> None:
    by_flow: dict[str, list[tuple[int, float, str]]] = {}
    for sample_index, flow_id, timestamp, message_type in assignments:
        by_flow.setdefault(flow_id, []).append((sample_index, timestamp, message_type.lower()))
    for events in by_flow.values():
        ordered = sorted(events, key=lambda event: event[1])
        for position, (sample_index, tx_time, message_type) in enumerate(ordered):
            if message_type != "tx":
                continue
            previous = ordered[:position]
            requests = [
                event for event in previous if event[2] == "getdata" and tx_time - event[1] <= 5.0
            ]
            if not requests:
                continue
            request_time = requests[-1][1]
            has_inventory = any(
                event[2] == "inv" and 0 <= request_time - event[1] <= 5.0 for event in previous
            )
            if has_inventory:
                samples.loc[sample_index, "label_transaction_sequence"] = 1

"""Exact session and event association, with ambiguity preserved."""

from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

from .schema import LABEL_BY_EVENT, LABEL_BY_MESSAGE, parse_address


def pair_connection_sessions(lab_dir: Path, flows: pd.DataFrame) -> pd.DataFrame:
    """Pair transient connection labels with exact captured TCP flows."""
    event_path = lab_dir / "connection-events.jsonl"
    columns = [
        "session_id",
        "node",
        "peer_id",
        "connection_type",
        "transport_protocol",
        "flow_id",
        "connected_timestamp",
        "disconnected_timestamp",
        "pairing_status",
    ]
    if not event_path.exists():
        return pd.DataFrame(columns=columns)

    events = [
        json.loads(line)
        for line in event_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    end_by_session = {
        str(event["session_id"]): float(event["timestamp"])
        for event in events
        if event.get("action")
        in {
            "disconnected",
            "disconnect_unconfirmed",
            "disconnected_by_core",
            "capture_ended_while_connected",
        }
    }
    flow_endpoints = {
        str(row.flow_id): frozenset(
            (
                (str(row.endpoint_a_ip), int(row.endpoint_a_port)),
                (str(row.endpoint_b_ip), int(row.endpoint_b_port)),
            )
        )
        for row in flows.itertuples(index=False)
        if str(row.protocol) == "TCP"
    }
    flow_times = {
        str(row.flow_id): (float(row.start_time), float(row.end_time))
        for row in flows.itertuples(index=False)
    }
    rows = []
    for event in events:
        if event.get("action") != "connected":
            continue
        local = parse_address(event.get("local_address"))
        remote = parse_address(event.get("target_p2p_address"))
        connected_at = float(event["timestamp"])
        exact_endpoints = (
            frozenset(((local.ip, local.port), (remote.ip, remote.port)))
            if local is not None and remote is not None
            else None
        )
        candidates = [
            flow_id
            for flow_id, endpoints in flow_endpoints.items()
            if exact_endpoints == endpoints
            and _distance_from_interval(connected_at, *flow_times[flow_id]) <= 1.0
        ]
        observed_transport = event.get("transport_protocol")
        transport = (
            observed_transport
            if observed_transport in {"v1", "v2"}
            else event.get("requested_transport")
        )
        rows.append(
            {
                "session_id": str(event["session_id"]),
                "node": event.get("source"),
                "peer_id": event.get("peer_id"),
                "connection_type": event.get("connection_type"),
                "transport_protocol": transport,
                "flow_id": candidates[0] if len(candidates) == 1 else None,
                "connected_timestamp": connected_at,
                "disconnected_timestamp": end_by_session.get(
                    str(event["session_id"]),
                    float("inf"),
                ),
                "pairing_status": _pairing_status(len(candidates)),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _pairing_status(candidate_count: int) -> str:
    if candidate_count == 1:
        return "matched"
    if candidate_count > 1:
        return "ambiguous"
    return "unmatched"


def pair_logged_v2_sessions(
    logs: pd.DataFrame, flows: pd.DataFrame, node_ips: dict[str, str]
) -> pd.DataFrame:
    """Verify mid-capture sessions from Core's observed transport and peer ID.

    A pre-capture handshake is NOT an activity target. Require an explicit v2
    connection log, its exact remote IP/port, and later messages of the same peer
    inside a unique captured TCP flow. IP ownership, listener ports and the
    requested protocol alone do not establish negotiated transport.
    """
    columns = [
        "session_id",
        "node",
        "peer_id",
        "connection_type",
        "transport_protocol",
        "flow_id",
        "connected_timestamp",
        "disconnected_timestamp",
        "pairing_status",
        "pairing_source",
    ]
    tcp = flows[flows["protocol"].eq("TCP")]
    by_endpoint: dict[tuple[str, str, int], list] = {}
    for flow in tcp.itertuples(index=False):
        by_endpoint.setdefault(
            (
                str(flow.endpoint_a_ip),
                str(flow.endpoint_b_ip),
                int(flow.endpoint_b_port),
            ),
            [],
        ).append(flow)
        by_endpoint.setdefault(
            (
                str(flow.endpoint_b_ip),
                str(flow.endpoint_a_ip),
                int(flow.endpoint_a_port),
            ),
            [],
        ).append(flow)
    grouped = logs[logs["peer_id"].notna()].groupby(["node", "peer_id"], sort=False)
    rows = []
    for (node, peer_id), events in grouped:
        node_ip = node_ips.get(str(node))
        if not node_ip:
            continue
        events = events.sort_values("timestamp")
        connected = events[events["event_type"].eq("bip324_peer_connected")]
        for position, connection in enumerate(connected.itertuples(index=False)):
            peer = parse_address(connection.peer_addr)
            if peer is None or not peer.port:
                continue
            next_connection = (
                float(connected.iloc[position + 1]["timestamp"])
                if position + 1 < len(connected)
                else float("inf")
            )
            messages = events[
                events["message_type"].notna()
                & events["timestamp"].ge(float(connection.timestamp))
                & events["timestamp"].lt(next_connection)
                & events["peer_addr"].eq(connection.peer_addr)
            ]
            candidates = []
            for flow in by_endpoint.get((node_ip, peer.ip, peer.port), []):
                if (
                    float(flow.end_time) < float(connection.timestamp)
                    or float(flow.start_time) >= next_connection
                ):
                    continue
                if (
                    messages["timestamp"]
                    .between(float(flow.start_time), float(flow.end_time))
                    .any()
                ):
                    candidates.append(flow)
            selected = candidates[0] if len(candidates) == 1 else None
            rows.append(
                {
                    "session_id": f"log-v2-{node}-{int(peer_id)}-{float(connection.timestamp):.6f}",
                    "node": str(node),
                    "peer_id": int(peer_id),
                    "connection_type": "logged-peer",
                    "transport_protocol": "v2",
                    "flow_id": str(selected.flow_id) if selected else None,
                    "connected_timestamp": float(connection.timestamp),
                    "disconnected_timestamp": (
                        min(float(selected.end_time) + 1.0, next_connection)
                        if selected
                        else next_connection
                    ),
                    "pairing_status": _pairing_status(len(candidates)),
                    "pairing_source": "core_observed_v2_and_peer_messages",
                }
            )
    return pd.DataFrame(rows, columns=columns)


def _relevant_log_label(row: pd.Series) -> str | None:
    event_type = str(row.get("event_type", ""))
    message_type = str(row.get("message_type", "")).lower()
    return LABEL_BY_EVENT.get(event_type) or LABEL_BY_MESSAGE.get(message_type)


def pair_log_events(
    logs: pd.DataFrame,
    flows: pd.DataFrame,
    node_ips: dict[str, str],
    tolerance_seconds: float,
    session_pairs: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Associate relevant Core log events with endpoint- and time-matched flows."""
    flow_records = []
    for row in flows.itertuples(index=False):
        if hasattr(row, "protocol") and row.protocol != "TCP":
            continue
        flow_records.append(
            {
                "flow_id": str(row.flow_id),
                "start_time": float(row.start_time),
                "end_time": float(row.end_time),
                "ips": frozenset((str(row.endpoint_a_ip), str(row.endpoint_b_ip))),
                "ports": frozenset((int(row.endpoint_a_port), int(row.endpoint_b_port))),
            }
        )

    flows_by_ips: dict[frozenset[str], list[dict[str, object]]] = {}
    for flow in flow_records:
        flows_by_ips.setdefault(flow["ips"], []).append(flow)

    paired_rows = []
    for log_index, row in logs.iterrows():
        label = _relevant_log_label(row)
        if label is None:
            continue
        timestamp = float(row["timestamp"])
        session_flow_id = _flow_from_session(row, timestamp, session_pairs)
        if session_flow_id is not None:
            paired_rows.append(
                {
                    "log_index": int(log_index),
                    "timestamp": timestamp,
                    "node": row.get("node"),
                    "peer_addr": row.get("peer_addr"),
                    "event_type": row.get("event_type"),
                    "message_type": row.get("message_type"),
                    "message_size": row.get("message_size"),
                    "label": label,
                    "flow_id": session_flow_id,
                    "pairing_status": "matched",
                    "pairing_reason": "session_peer_id_and_exact_endpoints",
                    "candidate_count": 1,
                    "time_distance_seconds": 0.0,
                }
            )
            continue
        node_ip = node_ips.get(str(row.get("node", "")))
        peer = parse_address(row.get("peer_addr"))
        if not node_ip or peer is None:
            paired_rows.append(_unmatched_log(log_index, row, label, "missing_endpoint"))
            continue

        expected_ips = frozenset((node_ip, peer.ip))
        candidates = []
        for flow in flows_by_ips.get(expected_ips, []):
            distance = _distance_from_interval(timestamp, flow["start_time"], flow["end_time"])
            if distance > tolerance_seconds:
                continue
            port_penalty = 0 if peer.port == 0 or peer.port in flow["ports"] else 1
            candidates.append((port_penalty, distance, flow))

        if not candidates:
            paired_rows.append(_unmatched_log(log_index, row, label, "no_flow_in_time_window"))
            continue
        candidates.sort(key=lambda candidate: (candidate[0], candidate[1]))
        best_score = candidates[0][:2]
        equally_good = [candidate for candidate in candidates if candidate[:2] == best_score]
        status = "ambiguous" if len(equally_good) > 1 else "matched"
        selected = candidates[0][2]
        paired_rows.append(
            {
                "log_index": int(log_index),
                "timestamp": timestamp,
                "node": row.get("node"),
                "peer_addr": row.get("peer_addr"),
                "event_type": row.get("event_type"),
                "message_type": row.get("message_type"),
                "message_size": row.get("message_size"),
                "label": label,
                "flow_id": selected["flow_id"],
                "pairing_status": status,
                "pairing_reason": "endpoint_and_time",
                "candidate_count": len(candidates),
                "time_distance_seconds": best_score[1],
            }
        )
    return pd.DataFrame(
        paired_rows,
        columns=[
            "log_index",
            "timestamp",
            "node",
            "peer_addr",
            "event_type",
            "message_type",
            "message_size",
            "label",
            "flow_id",
            "pairing_status",
            "pairing_reason",
            "candidate_count",
            "time_distance_seconds",
        ],
    )


def _flow_from_session(
    log_row: pd.Series,
    timestamp: float,
    session_pairs: pd.DataFrame | None,
) -> str | None:
    if session_pairs is None or session_pairs.empty or pd.isna(log_row.get("peer_id")):
        return None
    try:
        peer_id = int(float(log_row.get("peer_id")))
    except (TypeError, ValueError):
        return None
    candidates = session_pairs[
        (session_pairs["pairing_status"] == "matched")
        & (session_pairs["node"].astype(str) == str(log_row.get("node")))
        & (pd.to_numeric(session_pairs["peer_id"], errors="coerce") == peer_id)
        & (session_pairs["connected_timestamp"] <= timestamp)
        & (session_pairs["disconnected_timestamp"] >= timestamp)
    ]
    return str(candidates.iloc[0]["flow_id"]) if len(candidates) == 1 else None


def _unmatched_log(log_index: int, row: pd.Series, label: str, reason: str) -> dict[str, object]:
    return {
        "log_index": int(log_index),
        "timestamp": float(row["timestamp"]),
        "node": row.get("node"),
        "peer_addr": row.get("peer_addr"),
        "event_type": row.get("event_type"),
        "message_type": row.get("message_type"),
        "message_size": row.get("message_size"),
        "label": label,
        "flow_id": None,
        "pairing_status": "unmatched",
        "pairing_reason": reason,
        "candidate_count": 0,
        "time_distance_seconds": None,
    }


def _distance_from_interval(timestamp: float, start: float, end: float) -> float:
    if start <= timestamp <= end:
        return 0.0
    return min(abs(timestamp - start), abs(timestamp - end))

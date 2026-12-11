"""Lab identities and existing feature tables used only for ground truth."""

from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

from .schema import parse_flow_key


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"required analysis artifact not found: {path}")
    return pd.read_csv(path)


def _single_analysis_scope(frame: pd.DataFrame) -> pd.DataFrame:
    if "dataset" not in frame.columns or frame.empty:
        return frame
    all_flows = frame[frame["dataset"].astype(str).str.endswith("-all-flows")]
    return all_flows if not all_flows.empty else frame


def load_flows(analysis_dir: Path) -> pd.DataFrame:
    """Load one copy of every passive flow and expand its endpoints."""
    flows = _single_analysis_scope(_read_csv(analysis_dir / "flow_features.csv")).copy()
    parsed = flows["key"].map(parse_flow_key)
    flows["protocol"] = parsed.map(lambda key: key.protocol)
    flows["endpoint_a_ip"] = parsed.map(lambda key: key.endpoint_a.ip)
    flows["endpoint_a_port"] = parsed.map(lambda key: key.endpoint_a.port)
    flows["endpoint_b_ip"] = parsed.map(lambda key: key.endpoint_b.ip)
    flows["endpoint_b_port"] = parsed.map(lambda key: key.endpoint_b.port)
    return flows.drop_duplicates(subset=["flow_id"], keep="first")


def load_node_ips(lab_dir: Path) -> dict[str, str]:
    """Load controlled node identities for labeling, never for features."""
    metadata_path = lab_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"required lab artifact not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    addresses = metadata.get("bitcoin_node_p2p_addresses", {})
    return {
        str(node): str(details["pod_ip"])
        for node, details in addresses.items()
        if isinstance(details, dict) and details.get("pod_ip")
    }


def load_noise_ip_families(lab_dir: Path) -> dict[str, str]:
    """Load lab-only noise families for evaluation, never for model features."""
    ip_map_path = lab_dir / "ip-map.txt"
    if not ip_map_path.exists():
        return {}
    families: dict[str, str] = {}
    for line in ip_map_path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) < 6 or not fields[0].startswith("noise-generator-noise-"):
            continue
        family = _noise_family_from_pod_name(fields[0])
        if family is not None:
            families[fields[5]] = family
    return families


def _noise_family_from_pod_name(name: str) -> str | None:
    suffix = name.removeprefix("noise-generator-noise-")
    for prefix, family in (
        ("obfs4-", "obfs4_shaped"),
        ("streaming-", "udp_streaming"),
        ("torrent-", "bittorrent"),
        ("https-", "https"),
        ("http-", "http"),
        ("tor-", "tor"),
    ):
        if suffix.startswith(prefix):
            return family
    return None

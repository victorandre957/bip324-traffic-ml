"""Ground-truth vocabulary and endpoint parsing; never classifier inputs."""

from __future__ import annotations
import ast
from dataclasses import dataclass
import pandas as pd

PREPARATION_VERSION = 4


LABEL_BY_EVENT = {
    "bip324_handshake": "label_handshake",
    "block_message": "label_block",
    "block_received": "label_block",
    "compact_block_message": "label_compact_block",
}


LABEL_BY_MESSAGE = {
    "inv": "label_inventory",
    "getdata": "label_request",
    "tx": "label_transaction",
}


ACTIVITY_BY_LABEL = {
    "label_handshake": "handshake",
    "label_block": "block",
    "label_compact_block": "compact_block",
    "label_inventory": "inventory",
    "label_request": "request",
    "label_transaction": "transaction",
    "label_transaction_sequence": "transaction",
}


EVENT_LABEL_COLUMNS = (
    "label_handshake",
    "label_block",
    "label_compact_block",
    "label_inventory",
    "label_request",
    "label_transaction",
    "label_transaction_sequence",
)


@dataclass(frozen=True)
class Endpoint:
    ip: str
    port: int


@dataclass(frozen=True)
class FlowKey:
    protocol: str
    endpoint_a: Endpoint
    endpoint_b: Endpoint

    @property
    def ips(self) -> frozenset[str]:
        return frozenset((self.endpoint_a.ip, self.endpoint_b.ip))

    @property
    def ports(self) -> frozenset[int]:
        return frozenset((self.endpoint_a.port, self.endpoint_b.port))


def parse_flow_key(raw_key: str) -> FlowKey:
    """Parse the structured flow key exported by traffic analysis."""
    value = ast.literal_eval(raw_key)
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"invalid flow key: {raw_key}")
    protocol, endpoint_a, endpoint_b = value
    return FlowKey(
        protocol=str(protocol).upper(),
        endpoint_a=Endpoint(str(endpoint_a[0]), int(endpoint_a[1])),
        endpoint_b=Endpoint(str(endpoint_b[0]), int(endpoint_b[1])),
    )


def parse_address(raw_address: object) -> Endpoint | None:
    """Parse an IPv4 or bracketed IPv6 endpoint from validation artifacts."""
    if raw_address is None or pd.isna(raw_address):
        return None
    value = str(raw_address).strip()
    if not value:
        return None
    if value.startswith("[") and "]:" in value:
        ip, port = value[1:].rsplit("]:", 1)
    elif ":" in value:
        ip, port = value.rsplit(":", 1)
    else:
        return Endpoint(value, 0)
    try:
        return Endpoint(ip, int(port))
    except ValueError:
        return Endpoint(value, 0)

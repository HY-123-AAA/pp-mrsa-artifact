import json
import os
import time
from typing import Any, Dict, Iterable, List, Optional


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def traffic_bucket(num_bytes: int) -> str:
    b = int(max(0, num_bytes))
    if b == 0:
        return "zero"
    if b < 1024:
        return "lt_1KB"
    if b < 1024 * 1024:
        return "lt_1MB"
    if b < 16 * 1024 * 1024:
        return "lt_16MB"
    return "ge_16MB"


class PPMetadataRecorder:
    def __init__(self, args):
        self.args = args
        self.enabled = _as_bool(getattr(args, "pp_privacy", False)) and _as_bool(
            getattr(args, "pp_metadata_log", True)
        )
        base = str(getattr(args, "data_dir", "data_dir/") or "data_dir/")
        self.dir = os.path.join(base, "pp_metadata")
        self.path = os.path.join(
            self.dir,
            f"{getattr(args, 'dataset', 'dataset')}_server_metadata.jsonl",
        )
        if self.enabled:
            os.makedirs(self.dir, exist_ok=True)

    def record(self, event_type: str, payload: Dict[str, Any]) -> None:
        if not self.enabled:
            return
        rec = {
            "type": str(event_type),
            "dataset": str(getattr(self.args, "dataset", "")),
            "ts": float(time.time()),
        }
        rec.update(payload or {})
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")


def summarize_upload_metadata(
    *,
    epoch: int,
    n_clients: int,
    recv_targets: Iterable[int],
    valid_clients: Iterable[int],
    skip_clients: Iterable[int],
    recv_meta: Optional[Dict[Any, Dict[str, Any]]] = None,
    scheduler_decision: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    valid = sorted(int(x) for x in valid_clients)
    skipped = sorted(int(x) for x in skip_clients)
    targets = sorted(int(x) for x in recv_targets)
    vector: List[int] = [1 if i in set(valid) else 0 for i in range(int(n_clients))]

    orders = {}
    upload_bytes = {}
    upload_buckets = {}
    message_types = {}
    recv_meta = recv_meta or {}
    for cid in sorted(set(valid) | set(skipped)):
        meta = recv_meta.get(cid, recv_meta.get(str(cid), {})) or {}
        if "recv_ts" in meta:
            orders[str(cid)] = float(meta["recv_ts"])
        if "upload_bytes" in meta:
            b = int(meta.get("upload_bytes", -1))
            upload_bytes[str(cid)] = b
            upload_buckets[str(cid)] = traffic_bucket(b)
        if "message_type" in meta:
            message_types[str(cid)] = str(meta.get("message_type"))

    return {
        "round": int(epoch) + 1,
        "epoch": int(epoch),
        "n_clients": int(n_clients),
        "target_count": int(len(targets)),
        "valid_count": int(len(valid)),
        "skip_count": int(len(skipped)),
        "valid_clients": valid,
        "skip_clients": skipped,
        "target_clients": targets,
        "participant_vector": vector,
        "recv_ts": orders,
        "upload_bytes": upload_bytes,
        "upload_buckets": upload_buckets,
        "message_types": message_types,
        "kcover": scheduler_decision or {},
    }

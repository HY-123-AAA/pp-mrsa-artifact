import csv
import hashlib
import json
import os
import time
from typing import Any, Dict, Iterable, Optional


CAUSES = (
    "emotion_shift",
    "safety_event",
    "route_context",
    "voice_context",
)

DEFAULT_TASK_TYPES = (
    "voice_context",
    "emotion_shift",
    "safety_event",
    "route_context",
)

DEFAULT_TASK_PROFILE_MAP = {
    "voice_context": "text",
    "route_context": "text",
    "emotion_shift": "multimodal",
    "safety_event": "safety",
    "cabin_control": "safety",
}

DEFAULT_TASK_LAYER_MAP = {
    "voice_context": "2|3",
    "route_context": "1|3",
    "emotion_shift": "0|1|2|3",
    "safety_event": "0|2|3",
    "cabin_control": "0|2|3",
}

DEFAULT_TASK_HEAD_MAP = {
    "voice_context": "intent",
    "route_context": "route",
    "emotion_shift": "emotion",
    "safety_event": "safety",
    "cabin_control": "safety",
}

TASK_ALIASES = {
    "voice_context": {"voice", "speech", "intent", "intention", "text", "voice_context"},
    "route_context": {"route", "navigation", "map", "poi", "route_context"},
    "emotion_shift": {"emotion", "driver_emotion", "emotion_shift", "fatigue", "drowsiness"},
    "safety_event": {"safety", "warning", "collision", "risk", "safety_event"},
    "cabin_control": {"cabin", "control", "seat", "ac", "cabin_control"},
}


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def _norm_token(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = text.replace("-", "_").replace(" ", "_")
    return text


def _split_list(value: Any, fallback: Iterable[str]) -> list:
    if value is None:
        return list(fallback)
    if isinstance(value, (list, tuple)):
        out = [str(v).strip() for v in value if str(v).strip()]
        return out or list(fallback)
    text = str(value).strip()
    if not text:
        return list(fallback)
    out = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
    return out or list(fallback)


def _parse_kv_map(value: Any, fallback: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    out = dict(fallback or {})
    if value is None:
        return out
    if isinstance(value, dict):
        for key, val in value.items():
            key_norm = _norm_token(key)
            if key_norm:
                out[key_norm] = val
        return out

    text = str(value).strip()
    if not text:
        return out
    for pair in text.replace(";", ",").split(","):
        pair = pair.strip()
        if not pair or ":" not in pair:
            continue
        key, val = pair.split(":", 1)
        key_norm = _norm_token(key)
        if key_norm:
            out[key_norm] = val.strip()
    return out


def _parse_layer_spec(value: Any):
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        out = []
        for item in value:
            try:
                out.append(int(item))
            except Exception:
                continue
        return sorted(set(out))

    spec = str(value or "").strip().lower()
    if not spec:
        return []
    if spec in ("all", "full", "*"):
        return "all"
    if spec.startswith("last"):
        return spec

    for ch in ",;/ ":
        spec = spec.replace(ch, "|")
    out = []
    for item in spec.split("|"):
        item = item.strip()
        if not item:
            continue
        try:
            out.append(int(item))
        except Exception:
            continue
    return sorted(set(out))


def _split_aliases(value: Any) -> set:
    if value is None:
        return set()
    if isinstance(value, (list, tuple, set)):
        return {_norm_token(v) for v in value if _norm_token(v)}
    text = str(value).strip()
    if not text:
        return set()
    raw = text.replace("/", "|").replace(";", "|").replace(",", "|")
    return {_norm_token(p) for p in raw.split("|") if _norm_token(p)}


def _stable_u01(*parts: Any) -> float:
    text = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    raw = int.from_bytes(digest[:8], "big", signed=False)
    return raw / float(1 << 64)


def _stable_choice(options, *parts: Any) -> str:
    if not options:
        return ""
    idx = int(_stable_u01(*parts) * len(options))
    if idx >= len(options):
        idx = len(options) - 1
    return str(options[idx])


def _read_cause_from_file(args, cid: int, round_id: int) -> Optional[str]:
    path = str(getattr(args, "pp_cause_file", "") or "").strip()
    if not path:
        return None
    if not os.path.exists(path):
        return None

    try:
        with open(path, "r", encoding="utf-8") as f:
            if path.lower().endswith(".jsonl"):
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if int(rec.get("cid", rec.get("client_id", -1))) != int(cid):
                        continue
                    rec_round = rec.get("round", rec.get("t", None))
                    if rec_round is not None and int(rec_round) != int(round_id):
                        continue
                    return str(rec.get("cause", rec.get("label", "")) or "")
            else:
                reader = csv.DictReader(f)
                for rec in reader:
                    if int(rec.get("cid", rec.get("client_id", -1))) != int(cid):
                        continue
                    rec_round = rec.get("round", rec.get("t", None))
                    if rec_round not in (None, "") and int(rec_round) != int(round_id):
                        continue
                    return str(rec.get("cause", rec.get("label", "")) or "")
    except Exception:
        return None
    return None


def _read_task_from_file(args, round_id: int) -> Optional[Dict[str, Any]]:
    path = str(getattr(args, "pp_task_file", "") or "").strip()
    if not path or not os.path.exists(path):
        return None

    def _record_to_task(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        rec_round = rec.get("round", rec.get("t", None))
        if rec_round not in (None, "") and int(rec_round) != int(round_id):
            return None
        task = str(rec.get("task", rec.get("tau", rec.get("cause", ""))) or "").strip()
        if not task:
            return None
        profile = str(
            rec.get("profile", rec.get("adapter_profile", rec.get("adapter", ""))) or ""
        ).strip()
        layer_spec = rec.get(
            "adapter_layers",
            rec.get("layers", rec.get("layer_mask", rec.get("adapter_mask", ""))),
        )
        task_head = str(
            rec.get("task_head", rec.get("head", rec.get("output_head", ""))) or ""
        ).strip()
        return {
            "round": int(round_id),
            "task": _norm_token(task),
            "profile": _norm_token(profile) if profile else "",
            "adapter_layer_spec": layer_spec,
            "adapter_layers": _parse_layer_spec(layer_spec),
            "task_head": _norm_token(task_head) if task_head else "",
            "source": "file",
        }

    try:
        with open(path, "r", encoding="utf-8") as f:
            if path.lower().endswith(".jsonl"):
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    item = _record_to_task(json.loads(line))
                    if item is not None:
                        return item
            else:
                reader = csv.DictReader(f)
                for rec in reader:
                    item = _record_to_task(rec)
                    if item is not None:
                        return item
    except Exception:
        return None
    return None


def task_descriptor_for_round(args, round_id: int) -> Dict[str, Any]:
    task_types = _split_list(getattr(args, "pp_task_types", ""), DEFAULT_TASK_TYPES)
    task_types = [_norm_token(t) for t in task_types if _norm_token(t)]
    if not task_types:
        task_types = list(DEFAULT_TASK_TYPES)

    file_desc = _read_task_from_file(args, round_id)
    schedule = _norm_token(getattr(args, "pp_task_schedule", "round_robin") or "round_robin")
    if file_desc is not None:
        task = _norm_token(file_desc.get("task", ""))
        profile = _norm_token(file_desc.get("profile", ""))
        adapter_layer_spec = file_desc.get("adapter_layer_spec", file_desc.get("adapter_layers", ""))
        adapter_layers = file_desc.get("adapter_layers", _parse_layer_spec(adapter_layer_spec))
        task_head = _norm_token(file_desc.get("task_head", ""))
        source = "file"
    elif schedule == "fixed":
        task = task_types[0]
        profile = ""
        adapter_layer_spec = ""
        adapter_layers = []
        task_head = ""
        source = "fixed"
    elif schedule == "synthetic":
        task = _stable_choice(task_types, getattr(args, "seed", 0), "task", round_id)
        profile = ""
        adapter_layer_spec = ""
        adapter_layers = []
        task_head = ""
        source = "synthetic"
    else:
        task = task_types[(max(1, int(round_id)) - 1) % len(task_types)]
        profile = ""
        adapter_layer_spec = ""
        adapter_layers = []
        task_head = ""
        source = "round_robin"

    profile_map = _parse_kv_map(
        getattr(args, "pp_task_profile_map", ""),
        DEFAULT_TASK_PROFILE_MAP,
    )
    if not profile:
        profile = _norm_token(profile_map.get(task, "default"))
    if not profile:
        profile = "default"

    layer_map = _parse_kv_map(
        getattr(args, "pp_task_layer_map", ""),
        DEFAULT_TASK_LAYER_MAP,
    )
    if adapter_layer_spec in (None, "", []):
        adapter_layer_spec = layer_map.get(task, "")
        adapter_layers = _parse_layer_spec(adapter_layer_spec)
    else:
        adapter_layers = _parse_layer_spec(adapter_layer_spec)

    head_map = _parse_kv_map(
        getattr(args, "pp_task_head_map", ""),
        DEFAULT_TASK_HEAD_MAP,
    )
    if not task_head:
        task_head = _norm_token(head_map.get(task, "default"))
    if not task_head:
        task_head = "default"

    return {
        "round": int(round_id),
        "task": str(task),
        "profile": str(profile),
        "adapter_layer_spec": adapter_layer_spec,
        "adapter_layers": adapter_layers,
        "task_head": str(task_head),
        "schedule": str(schedule),
        "source": str(source),
        "task_types": list(task_types),
    }


def task_sidecar_path(args) -> str:
    base = str(getattr(args, "data_dir", "data_dir/") or "data_dir/")
    return os.path.join(base, f"{getattr(args, 'dataset', 'dataset')}_pp_task.json")


def write_task_sidecar(args, round_id: int, descriptor: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    desc = dict(descriptor or task_descriptor_for_round(args, round_id))
    desc["round"] = int(round_id)
    desc["ts"] = float(time.time())

    fn = task_sidecar_path(args)
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    tmp = fn + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(desc, f, ensure_ascii=False, sort_keys=True)
    os.replace(tmp, fn)

    if _as_bool(getattr(args, "pp_metadata_log", True)):
        meta_dir = os.path.join(
            str(getattr(args, "data_dir", "data_dir/") or "data_dir/"),
            "pp_metadata",
        )
        os.makedirs(meta_dir, exist_ok=True)
        log_fn = os.path.join(meta_dir, f"{getattr(args, 'dataset', 'dataset')}_task_schedule.jsonl")
        with open(log_fn, "a", encoding="utf-8") as f:
            f.write(json.dumps(desc, ensure_ascii=False, sort_keys=True) + "\n")
    return desc


def read_task_sidecar(args, round_id: Optional[int] = None) -> Dict[str, Any]:
    fn = task_sidecar_path(args)
    try:
        with open(fn, "r", encoding="utf-8") as f:
            desc = json.load(f)
        if round_id is None or int(desc.get("round", -1)) == int(round_id):
            return desc
    except Exception:
        pass
    if round_id is None:
        round_id = 1
    return task_descriptor_for_round(args, int(round_id))


def _task_aliases(args, task: str) -> set:
    task_norm = _norm_token(task)
    aliases = {task_norm}
    aliases |= set(TASK_ALIASES.get(task_norm, set()))
    label_map = _parse_kv_map(getattr(args, "pp_task_label_map", ""), {})
    aliases |= _split_aliases(label_map.get(task_norm, ""))
    return {_norm_token(v) for v in aliases if _norm_token(v)}


def _cause_matches_task(args, cause: str, task: str) -> bool:
    cause_norm = _norm_token(cause)
    if not cause_norm or cause_norm == "none":
        return False
    aliases = _task_aliases(args, task)
    if cause_norm in aliases:
        return True
    return any(alias and (alias in cause_norm or cause_norm in alias) for alias in aliases)


def _label_stats_match_task(args, local_label_stats: Optional[Dict[str, Any]], task: str) -> bool:
    if not isinstance(local_label_stats, dict):
        return False
    counts = local_label_stats.get("label_counts", {})
    if not isinstance(counts, dict) or not counts:
        return False
    aliases = _task_aliases(args, task)
    for label, count in counts.items():
        try:
            if int(count) <= 0:
                continue
        except Exception:
            continue
        label_norm = _norm_token(label)
        if label_norm in aliases:
            return True
        if any(alias and (alias in label_norm or label_norm in alias) for alias in aliases):
            return True
    return False


def infer_local_cause(
    args,
    cid: int,
    round_id: int,
    task_info: Optional[Dict[str, Any]] = None,
) -> str:
    mode = str(getattr(args, "pp_cause_mode", "synthetic") or "synthetic").strip().lower()
    if mode == "off":
        return "generic"
    if mode == "from_file":
        file_cause = _read_cause_from_file(args, cid, round_id)
        if file_cause:
            return file_cause
        mode = "synthetic"

    if mode == "synthetic":
        event_rate = float(getattr(args, "pp_synthetic_event_rate", 1.0))
        event_rate = min(1.0, max(0.0, event_rate))
        if _stable_u01(getattr(args, "seed", 0), "event", cid, round_id) > event_rate:
            return "none"
        if task_info is not None and _as_bool(getattr(args, "pp_synthetic_task_conditioned", True)):
            task = _norm_token(task_info.get("task", ""))
            if task:
                return task
        return _stable_choice(CAUSES, getattr(args, "seed", 0), "cause", cid, round_id)

    return "generic"


def timing_jitter_seconds(args, cid: int, round_id: int) -> float:
    max_jitter = float(getattr(args, "pp_timing_jitter_s", 0.0) or 0.0)
    if max_jitter <= 0:
        return 0.0
    return max_jitter * _stable_u01(getattr(args, "seed", 0), "jitter", cid, round_id)


def decide_participation(
    args,
    cid: int,
    round_id: int,
    selected: bool,
    train_weight: float = 0.0,
    task_info: Optional[Dict[str, Any]] = None,
    local_label_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    enabled = _as_bool(getattr(args, "pp_privacy", False))
    task_info = dict(task_info or task_descriptor_for_round(args, round_id))
    task = _norm_token(task_info.get("task", ""))
    profile = _norm_token(task_info.get("profile", "default") or "default")

    cause = infer_local_cause(args, cid, round_id, task_info=task_info) if enabled else "disabled"
    cause_norm = _norm_token(cause)
    cause_non_empty = bool(cause_norm) and cause_norm != "none"
    cause_task_hit = _cause_matches_task(args, cause, task)
    label_task_hit = _label_stats_match_task(args, local_label_stats, task)

    eligibility_mode = _norm_token(getattr(args, "pp_eligibility_mode", "task_match") or "task_match")
    strict_task_eligibility = bool(
        enabled
        and _as_bool(getattr(args, "pp_full_adapter_upload", True))
        and _as_bool(getattr(args, "pp_task_strict_eligibility", True))
    )
    if not enabled:
        eligible = bool(selected)
    elif strict_task_eligibility:
        eligible = bool(selected) and bool(cause_non_empty) and bool(cause_task_hit or label_task_hit)
    elif eligibility_mode in ("always", "selected"):
        eligible = bool(selected)
    elif eligibility_mode in ("any_event", "event"):
        eligible = bool(selected) and bool(cause_non_empty)
    elif eligibility_mode in ("label", "label_stats", "dataset"):
        eligible = bool(selected) and bool(label_task_hit)
    else:
        eligible = bool(selected) and bool(cause_non_empty) and bool(cause_task_hit or label_task_hit)

    p = float(getattr(args, "pp_self_select_p", 1.0) or 0.0)
    p = min(1.0, max(0.0, p))
    draw = _stable_u01(getattr(args, "seed", 0), "self_select", cid, round_id)
    participate = bool(selected) if not enabled else bool(eligible and draw <= p)

    return {
        "enabled": bool(enabled),
        "cid": int(cid),
        "round": int(round_id),
        "server_selected": bool(selected),
        "eligible": bool(eligible),
        "participate": bool(participate),
        "cause": str(cause),
        "task": str(task),
        "adapter_profile": str(profile),
        "adapter_layers": task_info.get("adapter_layers", []),
        "task_head": str(task_info.get("task_head", "default") or "default"),
        "eligibility_mode": str(eligibility_mode),
        "strict_task_eligibility": bool(strict_task_eligibility),
        "cause_task_hit": bool(cause_task_hit),
        "label_task_hit": bool(label_task_hit),
        "eligible_score": 1.0 if eligible else 0.0,
        "self_select_p": float(p),
        "self_select_draw": float(draw),
        "train_weight": float(train_weight),
    }


def build_client_metadata_event(
    args,
    decision: Dict[str, Any],
    message_type: str,
    upload_mode: str,
    upload_bytes: int = 0,
) -> Dict[str, Any]:
    return {
        "type": "client_upload_metadata",
        "round": int(decision.get("round", -1)),
        "client_id": int(decision.get("cid", -1)),
        "message_type": str(message_type),
        "upload_mode": str(upload_mode),
        "participate": bool(decision.get("participate", False)),
        "server_selected": bool(decision.get("server_selected", False)),
        "upload_bytes": int(upload_bytes),
        "time_bucket": int(time.time() // 10),
        "dataset": str(getattr(args, "dataset", "")),
        "task": str(decision.get("task", "")),
        "adapter_profile": str(decision.get("adapter_profile", "")),
        "adapter_layers": decision.get("adapter_layers", []),
        "task_head": str(decision.get("task_head", "default") or "default"),
    }


def write_private_participation_label(args, decision: Dict[str, Any]) -> None:
    if not _as_bool(getattr(args, "pp_privacy", False)):
        return
    if not _as_bool(getattr(args, "pp_private_label_log", True)):
        return

    base = str(getattr(args, "data_dir", "data_dir/") or "data_dir/")
    path = os.path.join(base, "pp_metadata")
    os.makedirs(path, exist_ok=True)
    fn = os.path.join(path, f"{getattr(args, 'dataset', 'dataset')}_private_labels.jsonl")
    rec = {
        "type": "private_participation_label",
        "round": int(decision.get("round", -1)),
        "client_id": int(decision.get("cid", -1)),
        "task": str(decision.get("task", "")),
        "adapter_profile": str(decision.get("adapter_profile", "")),
        "adapter_layers": decision.get("adapter_layers", []),
        "task_head": str(decision.get("task_head", "default") or "default"),
        "cause": str(decision.get("cause", "")),
        "eligibility_mode": str(decision.get("eligibility_mode", "")),
        "strict_task_eligibility": bool(decision.get("strict_task_eligibility", False)),
        "cause_task_hit": bool(decision.get("cause_task_hit", False)),
        "label_task_hit": bool(decision.get("label_task_hit", False)),
        "eligible_score": float(decision.get("eligible_score", 0.0)),
        "server_selected": bool(decision.get("server_selected", False)),
        "eligible": bool(decision.get("eligible", False)),
        "participate": bool(decision.get("participate", False)),
        "ts": float(time.time()),
    }
    with open(fn, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")

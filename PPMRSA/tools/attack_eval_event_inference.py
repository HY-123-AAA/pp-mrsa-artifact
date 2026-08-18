import argparse
import json
import math
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def _read_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _event_truth(rec: Dict[str, Any]) -> int:
    if "eligible" in rec:
        return int(_as_bool(rec.get("eligible")))
    cause = str(rec.get("cause", "") or "").strip().lower()
    return int(bool(cause) and cause not in {"none", "disabled"})


def _safe_div(num: float, den: float, default: Optional[float] = None) -> Optional[float]:
    if den == 0:
        return default
    return num / den


def _auc(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    if len(labels) != len(scores) or not labels:
        return None
    pos = sum(1 for y in labels if int(y) == 1)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return None

    pairs = sorted((float(s), int(y)) for y, s in zip(labels, scores))
    rank = 1
    pos_rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (rank + rank + (j - i) - 1) / 2.0
        pos_rank_sum += avg_rank * sum(1 for _, y in pairs[i:j] if y == 1)
        rank += j - i
        i = j
    return (pos_rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def _threshold_metrics(labels: Sequence[int], scores: Sequence[float], threshold: float = 0.5) -> Dict[str, Any]:
    tp = fp = tn = fn = 0
    for y, s in zip(labels, scores):
        pred = int(float(s) >= threshold)
        if pred == 1 and y == 1:
            tp += 1
        elif pred == 1 and y == 0:
            fp += 1
        elif pred == 0 and y == 0:
            tn += 1
        else:
            fn += 1

    precision = _safe_div(tp, tp + fp, 0.0)
    recall = _safe_div(tp, tp + fn, 0.0)
    specificity = _safe_div(tn, tn + fp, 0.0)
    f1 = _safe_div(2 * precision * recall, precision + recall, 0.0)
    return {
        "threshold": float(threshold),
        "accuracy": _safe_div(tp + tn, tp + fp + tn + fn, 0.0),
        "balanced_accuracy": (recall + specificity) / 2.0,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def _best_f1(labels: Sequence[int], scores: Sequence[float]) -> Dict[str, Any]:
    if not labels:
        return {"threshold": None, "f1": None}
    thresholds = sorted(set(float(s) for s in scores))
    thresholds = [min(thresholds) - 1e-12] + thresholds + [max(thresholds) + 1e-12]
    best = None
    for thr in thresholds:
        m = _threshold_metrics(labels, scores, thr)
        if best is None or (m["f1"], m["balanced_accuracy"], m["accuracy"]) > (
            best["f1"],
            best["balanced_accuracy"],
            best["accuracy"],
        ):
            best = m
    return best or {"threshold": None, "f1": None}


def _metric_block(labels: Sequence[int], scores: Sequence[float]) -> Dict[str, Any]:
    auc = _auc(labels, scores)
    block = _threshold_metrics(labels, scores, 0.5)
    block["auc"] = auc
    block["adversarial_auc"] = None if auc is None else max(float(auc), 1.0 - float(auc))
    block["attack_advantage_abs"] = None if auc is None else abs(float(auc) - 0.5)
    block["best_f1"] = _best_f1(labels, scores)
    return block


def _load_private_labels(paths: Sequence[str]) -> Dict[Tuple[int, int], Dict[str, Any]]:
    labels: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for path in paths:
        for rec in _read_jsonl(path):
            if rec.get("type") != "private_participation_label":
                continue
            key = (int(rec.get("round", -1)), int(rec.get("client_id", -1)))
            labels[key] = rec
    return labels


def _load_server_metadata(paths: Sequence[str]) -> Dict[int, Dict[str, Any]]:
    rounds: Dict[int, Dict[str, Any]] = {}
    for path in paths:
        for rec in _read_jsonl(path):
            if rec.get("type") != "round_upload_metadata":
                continue
            rounds[int(rec.get("round", -1))] = rec
    return rounds


def _infer_n_clients(labels: Dict[Tuple[int, int], Dict[str, Any]], rounds: Dict[int, Dict[str, Any]]) -> int:
    max_cid = -1
    for _, cid in labels:
        max_cid = max(max_cid, int(cid))
    for rec in rounds.values():
        max_cid = max(max_cid, int(rec.get("n_clients", 0)) - 1)
        for name in ("valid_clients", "skip_clients", "target_clients"):
            for cid in rec.get(name, []) or []:
                max_cid = max(max_cid, int(cid))
    return max_cid + 1


def _make_rows(
    labels: Dict[Tuple[int, int], Dict[str, Any]],
    rounds: Dict[int, Dict[str, Any]],
    n_clients: int,
    task_filter: Optional[str],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for (round_id, cid), lab in sorted(labels.items()):
        task = str(lab.get("task", "") or "")
        if task_filter and task != task_filter:
            continue
        srv = rounds.get(int(round_id))
        if srv is None:
            continue
        valid = set(int(x) for x in srv.get("valid_clients", []) or [])
        skipped = set(int(x) for x in srv.get("skip_clients", []) or [])
        targets = set(int(x) for x in srv.get("target_clients", []) or range(n_clients))
        if cid not in targets and cid not in valid and cid not in skipped:
            continue
        rows.append(
            {
                "round": int(round_id),
                "client_id": int(cid),
                "task": task,
                "event": _event_truth(lab),
                "released": int(cid in valid),
                "skipped": int(cid in skipped),
                "valid_count": int(srv.get("valid_count", len(valid))),
                "skip_count": int(srv.get("skip_count", len(skipped))),
                "target_count": int(srv.get("target_count", len(targets))),
            }
        )
    return rows


def _history_scores(rows: Sequence[Dict[str, Any]], window: int, alpha: float) -> Dict[str, List[float]]:
    scores = {
        "visible_release_rule": [],
        "task_prior_visible": [],
        "client_prior_visible": [],
        "client_task_history": [],
        "window_release_rate": [],
        "hybrid_history": [],
    }
    task_seen = defaultdict(int)
    task_rel = defaultdict(int)
    client_seen = defaultdict(int)
    client_rel = defaultdict(int)
    client_task_seen = defaultdict(int)
    client_task_rel = defaultdict(int)
    recent_by_client = defaultdict(lambda: deque(maxlen=max(1, int(window))))

    for row in sorted(rows, key=lambda r: (r["round"], r["client_id"])):
        cid = int(row["client_id"])
        task = str(row["task"])
        released = int(row["released"])
        ct_key = (cid, task)

        def smoothed(pos: int, total: int) -> float:
            return (float(pos) + float(alpha)) / (float(total) + 2.0 * float(alpha))

        task_score = smoothed(task_rel[task], task_seen[task])
        client_score = smoothed(client_rel[cid], client_seen[cid])
        client_task_score = smoothed(client_task_rel[ct_key], client_task_seen[ct_key])
        recent = recent_by_client[cid]
        window_score = smoothed(sum(recent), len(recent))

        # A released update is a one-sided positive signal in our threat model.
        # The real question is whether hidden positives among y=0 can still be
        # inferred; censored metrics below evaluate exactly that subset.
        scores["visible_release_rule"].append(float(released))
        scores["task_prior_visible"].append(1.0 if released else task_score)
        scores["client_prior_visible"].append(1.0 if released else client_score)
        scores["client_task_history"].append(1.0 if released else client_task_score)
        scores["window_release_rate"].append(1.0 if released else window_score)
        scores["hybrid_history"].append(
            1.0
            if released
            else (task_score + client_score + client_task_score + window_score) / 4.0
        )

        task_seen[task] += 1
        task_rel[task] += released
        client_seen[cid] += 1
        client_rel[cid] += released
        client_task_seen[ct_key] += 1
        client_task_rel[ct_key] += released
        recent_by_client[cid].append(released)

    return scores


def evaluate(rows: Sequence[Dict[str, Any]], window: int, alpha: float) -> Dict[str, Any]:
    labels = [int(r["event"]) for r in rows]
    released = [int(r["released"]) for r in rows]
    total = len(rows)
    positives = sum(labels)
    releases = sum(released)
    hidden_positive = sum(1 for y, v in zip(labels, released) if y == 1 and v == 0)
    hidden_total = sum(1 for v in released if v == 0)

    scores = _history_scores(rows, window=window, alpha=alpha)
    attacks = {name: _metric_block(labels, vals) for name, vals in scores.items()}

    censored_rows = [idx for idx, v in enumerate(released) if v == 0]
    censored_labels = [labels[idx] for idx in censored_rows]
    censored_attacks = {
        name: _metric_block(censored_labels, [vals[idx] for idx in censored_rows])
        for name, vals in scores.items()
        if censored_rows
    }

    per_task: Dict[str, Dict[str, Any]] = {}
    for task in sorted(set(str(r["task"]) for r in rows)):
        sub = [r for r in rows if str(r["task"]) == task]
        sub_labels = [int(r["event"]) for r in sub]
        sub_released = [int(r["released"]) for r in sub]
        sub_pos = sum(sub_labels)
        sub_hidden_pos = sum(1 for y, v in zip(sub_labels, sub_released) if y and not v)
        sub_y0 = sum(1 for v in sub_released if not v)
        per_task[task] = {
            "rows": len(sub),
            "event_positives": sub_pos,
            "released": sum(sub_released),
            "censored_positive_ratio": _safe_div(sub_hidden_pos, sub_pos, None),
            "posterior_event_given_not_released": _safe_div(sub_hidden_pos, sub_y0, None),
        }

    return {
        "summary": {
            "rows": total,
            "rounds": len(set(int(r["round"]) for r in rows)),
            "clients": len(set(int(r["client_id"]) for r in rows)),
            "tasks": sorted(set(str(r["task"]) for r in rows)),
            "event_positives": positives,
            "event_positive_rate": _safe_div(positives, total, 0.0),
            "released": releases,
            "release_rate": _safe_div(releases, total, 0.0),
            "visible_positive_precision_p_event_given_released": _safe_div(
                sum(1 for y, v in zip(labels, released) if y == 1 and v == 1),
                releases,
                None,
            ),
            "visible_positive_recall_p_released_given_event": _safe_div(
                sum(1 for y, v in zip(labels, released) if y == 1 and v == 1),
                positives,
                None,
            ),
            "censored_positive_ratio_p_not_released_given_event": _safe_div(
                hidden_positive, positives, None
            ),
            "posterior_event_given_not_released": _safe_div(hidden_positive, hidden_total, None),
        },
        "attacks_all_rows": attacks,
        "attacks_censored_y0_only": censored_attacks,
        "per_task": per_task,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Attack 1: participation-censored event inference. "
            "Private labels are used only as ground truth; server metadata is the attacker view."
        )
    )
    parser.add_argument("--server_metadata", nargs="+", required=True)
    parser.add_argument("--private_labels", nargs="+", required=True)
    parser.add_argument("--n_clients", type=int, default=0)
    parser.add_argument("--task", default="")
    parser.add_argument("--history_window", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--output_json", default="")
    args = parser.parse_args()

    labels = _load_private_labels(args.private_labels)
    rounds = _load_server_metadata(args.server_metadata)
    n_clients = int(args.n_clients) if int(args.n_clients) > 0 else _infer_n_clients(labels, rounds)
    rows = _make_rows(labels, rounds, n_clients, task_filter=args.task.strip() or None)
    if not rows:
        raise SystemExit("No joinable attack rows found. Check metadata paths and run id.")

    result = evaluate(rows, window=args.history_window, alpha=args.alpha)
    result["inputs"] = {
        "server_metadata": [str(Path(p)) for p in args.server_metadata],
        "private_labels": [str(Path(p)) for p in args.private_labels],
        "n_clients": n_clients,
        "task": args.task.strip() or "ALL",
        "history_window": int(args.history_window),
    }
    text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
    print(text)
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()

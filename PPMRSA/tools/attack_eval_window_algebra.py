import argparse
import ast
import json
import re
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


PRE_RELEASE_RE = re.compile(
    r"\[Server\]\[PP\]\[pre-release\]\s+round=(?P<round>\d+).*?S_t=(?P<set>\[[^\]]*\])"
)


def _read_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _parse_client_list(raw: Any) -> List[int]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple, set)):
        return sorted(int(x) for x in raw)
    text = str(raw).strip()
    if not text:
        return []
    try:
        value = ast.literal_eval(text)
    except Exception:
        value = [x.strip() for x in text.split(",") if x.strip()]
    if isinstance(value, int):
        return [int(value)]
    return sorted(int(x) for x in value)


def _load_from_server_metadata(paths: Sequence[str]) -> Dict[int, List[int]]:
    rounds: Dict[int, List[int]] = {}
    for path in paths:
        for rec in _read_jsonl(path):
            if rec.get("type") != "round_upload_metadata":
                continue
            round_id = int(rec.get("round", -1))
            rounds[round_id] = _parse_client_list(rec.get("valid_clients", []))
    return rounds


def _load_from_log(paths: Sequence[str]) -> Dict[int, List[int]]:
    rounds: Dict[int, List[int]] = {}
    for path in paths:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                m = PRE_RELEASE_RE.search(line)
                if not m:
                    continue
                round_id = int(m.group("round"))
                rounds[round_id] = _parse_client_list(m.group("set"))
    return rounds


def _infer_n_clients(round_sets: Dict[int, List[int]], explicit: int) -> int:
    if explicit and explicit > 0:
        return int(explicit)
    max_cid = -1
    for clients in round_sets.values():
        for cid in clients:
            max_cid = max(max_cid, int(cid))
    return max_cid + 1


def _vectors(round_sets: Dict[int, List[int]], n_clients: int) -> List[Tuple[int, List[int]]]:
    rows = []
    for round_id in sorted(round_sets):
        vec = [0 for _ in range(n_clients)]
        for cid in round_sets[round_id]:
            if 0 <= int(cid) < n_clients:
                vec[int(cid)] = 1
        rows.append((int(round_id), vec))
    return rows


def _coef_values(name: str) -> List[int]:
    mode = str(name or "ternary").strip().lower()
    if mode == "binary":
        return [0, 1]
    if mode in {"signed", "ternary", "pm1"}:
        return [-1, 0, 1]
    raise ValueError(f"Unsupported coefficient mode: {name}")


def _support(vec: Sequence[int]) -> int:
    return sum(1 for x in vec if int(x) != 0)


def analyze(
    rows: Sequence[Tuple[int, List[int]]],
    *,
    n_clients: int,
    window: int,
    cover_k: int,
    coef_mode: str,
    full_windows_only: bool,
    max_examples: int,
) -> Dict[str, Any]:
    coef_values = _coef_values(coef_mode)
    support_hist = Counter()
    singleton_by_client = Counter()
    unsafe_by_support = Counter()
    examples = []
    combos_checked = 0
    nonzero_combos = 0
    singleton_combos = 0
    unsafe_combos = 0
    windows_checked = 0
    windows_with_singleton = 0
    windows_with_unsafe = 0
    min_nonzero_support = None

    for end_idx in range(len(rows)):
        start_idx = max(0, end_idx - int(window) + 1)
        window_rows = list(rows[start_idx : end_idx + 1])
        if full_windows_only and len(window_rows) < int(window):
            continue
        windows_checked += 1
        local_singleton = False
        local_unsafe = False
        rounds = [r for r, _ in window_rows]
        vecs = [v for _, v in window_rows]
        for coefs in product(coef_values, repeat=len(vecs)):
            if not any(int(c) != 0 for c in coefs):
                continue
            combos_checked += 1
            acc = [0 for _ in range(n_clients)]
            for coef, vec in zip(coefs, vecs):
                if int(coef) == 0:
                    continue
                for cid in range(n_clients):
                    acc[cid] += int(coef) * int(vec[cid])
            supp = _support(acc)
            support_hist[str(supp)] += 1
            if supp == 0:
                continue
            nonzero_combos += 1
            min_nonzero_support = supp if min_nonzero_support is None else min(min_nonzero_support, supp)
            if supp < int(cover_k):
                unsafe_combos += 1
                local_unsafe = True
                unsafe_by_support[str(supp)] += 1
            if supp == 1:
                singleton_combos += 1
                local_singleton = True
                isolated = [cid for cid, value in enumerate(acc) if int(value) != 0]
                for cid in isolated:
                    singleton_by_client[str(cid)] += 1
                if len(examples) < int(max_examples):
                    examples.append(
                        {
                            "window_rounds": list(rounds),
                            "coefficients": list(int(c) for c in coefs),
                            "combined_vector": list(int(x) for x in acc),
                            "isolated_clients": isolated,
                        }
                    )
        if local_singleton:
            windows_with_singleton += 1
        if local_unsafe:
            windows_with_unsafe += 1

    singleton_rate = None
    unsafe_rate = None
    if combos_checked > 0:
        singleton_rate = singleton_combos / combos_checked
        unsafe_rate = unsafe_combos / combos_checked

    return {
        "summary": {
            "rounds": len(rows),
            "n_clients": int(n_clients),
            "window": int(window),
            "cover_k": int(cover_k),
            "coef_mode": str(coef_mode),
            "windows_checked": int(windows_checked),
            "combos_checked": int(combos_checked),
            "nonzero_combos": int(nonzero_combos),
            "singleton_combos": int(singleton_combos),
            "singleton_rate": singleton_rate,
            "unsafe_combos_support_lt_k": int(unsafe_combos),
            "unsafe_rate_support_lt_k": unsafe_rate,
            "windows_with_singleton": int(windows_with_singleton),
            "windows_with_unsafe_support_lt_k": int(windows_with_unsafe),
            "min_nonzero_support": min_nonzero_support,
            "passes_no_singleton": bool(singleton_combos == 0),
            "passes_window_k_cover": bool(unsafe_combos == 0),
        },
        "support_histogram": dict(sorted(support_hist.items(), key=lambda kv: int(kv[0]))),
        "unsafe_by_support": dict(sorted(unsafe_by_support.items(), key=lambda kv: int(kv[0]))),
        "singleton_by_client": dict(sorted(singleton_by_client.items(), key=lambda kv: int(kv[0]))),
        "singleton_examples": examples,
        "round_sets": {str(round_id): [cid for cid, v in enumerate(vec) if v] for round_id, vec in rows},
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Attack 2: multi-round algebraic isolation over released participation sets."
        )
    )
    parser.add_argument("--server_metadata", nargs="*", default=[])
    parser.add_argument("--log_file", nargs="*", default=[])
    parser.add_argument("--n_clients", type=int, default=0)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--cover_k", type=int, default=2)
    parser.add_argument("--coef_mode", choices=["ternary", "binary", "signed", "pm1"], default="ternary")
    parser.add_argument("--full_windows_only", action="store_true")
    parser.add_argument("--max_examples", type=int, default=5)
    parser.add_argument("--output_json", default="")
    args = parser.parse_args()

    round_sets: Dict[int, List[int]] = {}
    if args.server_metadata:
        round_sets.update(_load_from_server_metadata(args.server_metadata))
    if args.log_file:
        round_sets.update(_load_from_log(args.log_file))
    if not round_sets:
        raise SystemExit("No released round sets found. Provide --server_metadata or --log_file.")

    n_clients = _infer_n_clients(round_sets, args.n_clients)
    rows = _vectors(round_sets, n_clients)
    result = analyze(
        rows,
        n_clients=n_clients,
        window=args.window,
        cover_k=args.cover_k,
        coef_mode=args.coef_mode,
        full_windows_only=bool(args.full_windows_only),
        max_examples=args.max_examples,
    )
    result["inputs"] = {
        "server_metadata": [str(Path(p)) for p in args.server_metadata],
        "log_file": [str(Path(p)) for p in args.log_file],
        "n_clients": int(n_clients),
    }
    text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
    print(text)
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()

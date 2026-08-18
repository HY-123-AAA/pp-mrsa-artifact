import math
import random
from itertools import combinations, product
from typing import Any, Dict, Iterable, List, Sequence, Tuple


class KCoveredScheduler:
    """Windowed k-cover checker for client-level participation privacy.

    A released round is safe only when the visible participation vector does
    not create singleton evidence in the current round, in recent participation
    patterns, or in bounded multi-round algebraic combinations.
    """

    def __init__(
        self,
        cover_k: int = 2,
        window: int = 5,
        action: str = "suppress",
        scope: str = "window_algebra",
        pattern_k: int = 0,
        algebra_coef: str = "ternary",
        fairness: bool = True,
    ):
        self.cover_k = max(1, int(cover_k))
        self.window = max(1, int(window))
        self.action = str(action or "suppress").strip().lower()
        scope = str(scope or "window_algebra").strip().lower()
        if scope not in {"round", "window_diff", "window_algebra"}:
            scope = "window_algebra"
        self.scope = scope
        self.pattern_k = max(1, int(pattern_k or self.cover_k))
        self.algebra_coef = str(algebra_coef or "ternary").strip().lower()
        self.fairness = bool(fairness)
        self.history: List[List[int]] = []
        self.global_release_counts: List[int] = []
        self.global_release_rounds = 0

    def check(self, participant_vector: Iterable[int], round_id: int) -> Dict[str, Any]:
        decision = self.evaluate(participant_vector, round_id)
        if bool(decision.get("release", True)):
            self.commit(participant_vector)
            decision["history_len"] = int(len(self.history))
        return decision

    def evaluate(self, participant_vector: Iterable[int], round_id: int) -> Dict[str, Any]:
        current = [int(bool(x)) for x in participant_vector]

        if self.scope == "round":
            unsafe = self._round_unsafe(current, int(round_id))
            return self._decision(round_id, unsafe)

        candidates = self._window_with_current(current)
        unsafe: List[Dict[str, Any]] = []
        unsafe.extend(self._single_round_unsafe(candidates, round_id))
        unsafe.extend(self._pattern_unsafe(candidates, round_id))

        if self.scope == "window_diff":
            unsafe.extend(self._pairwise_diff_unsafe(candidates, round_id))
        else:
            unsafe.extend(self._algebra_unsafe(candidates, round_id))

        return self._decision(round_id, unsafe)

    def commit(self, participant_vector: Iterable[int]) -> None:
        current = [int(bool(x)) for x in participant_vector]
        self._record_global_release(current)
        self.history.append(current)
        if len(self.history) > self.window:
            self.history = self.history[-self.window :]

    def select_release_set(
        self,
        candidate_ids: Iterable[int],
        n_clients: int,
        round_id: int,
        min_size: int = None,
    ) -> Tuple[List[int], Dict[str, Any]]:
        """Return the largest candidate subset that is safe to release.

        This is used by the two-stage participation flow: clients first send a
        lightweight intent, then only the selected safe subset uploads the full
        adapter. Exhaustive search is fine for the 8-client ESWA/NDSS setting.
        """

        n_clients = max(0, int(n_clients))
        candidates = sorted(
            {
                int(cid)
                for cid in candidate_ids
                if 0 <= int(cid) < n_clients
            }
        )
        required = max(1, int(min_size if min_size is not None else self.cover_k))

        if len(candidates) == 0:
            vector = [0] * n_clients
            decision = self.evaluate(vector, round_id)
            decision["selected_clients"] = []
            decision["candidate_clients"] = []
            decision["release_reason"] = "empty_candidate_set"
            return [], decision

        best_failure = None
        fairness_counts = self._fairness_counts(n_clients)
        window_counts = self._history_counts(n_clients)
        for size in range(len(candidates), required - 1, -1):
            best_subset = None
            best_decision = None
            best_score = None
            for subset in combinations(candidates, size):
                vector = [0] * n_clients
                for cid in subset:
                    vector[int(cid)] = 1
                decision = self.evaluate(vector, round_id)
                if bool(decision.get("safe", False)):
                    score = self._fairness_score(subset, fairness_counts, n_clients)
                    if (
                        best_subset is None
                        or (self.fairness and score < best_score)
                    ):
                        best_subset = tuple(int(cid) for cid in subset)
                        best_decision = decision
                        best_score = score
                if best_failure is None:
                    best_failure = decision
            if best_subset is not None:
                selected = [int(cid) for cid in best_subset]
                decision = dict(best_decision)
                decision["selected_clients"] = selected
                decision["candidate_clients"] = list(candidates)
                decision["release_reason"] = "max_safe_fair_subset" if self.fairness else "max_safe_subset"
                decision["fairness"] = {
                    "enabled": bool(self.fairness),
                    "scope": "global_release_counts",
                    "global_counts": list(fairness_counts),
                    "window_counts": list(window_counts),
                    "global_rounds": int(self.global_release_rounds),
                    "selected_global_sum": int(sum(fairness_counts[cid] for cid in selected)),
                    "post_range": int(best_score[0]) if best_score is not None else 0,
                    "post_square_sum": int(best_score[1]) if best_score is not None else 0,
                }
                return selected, decision

        decision = dict(best_failure or self.evaluate([0] * n_clients, round_id))
        decision["safe"] = False
        decision["release"] = False
        decision["selected_clients"] = []
        decision["candidate_clients"] = list(candidates)
        decision["release_reason"] = "no_safe_subset"
        return [], decision

    def _record_global_release(self, current: Sequence[int]) -> None:
        if len(self.global_release_counts) < len(current):
            self.global_release_counts.extend(
                [0 for _ in range(len(current) - len(self.global_release_counts))]
            )
        for cid, value in enumerate(current):
            self.global_release_counts[cid] += int(bool(value))
        self.global_release_rounds += 1

    def _fairness_counts(self, n_clients: int) -> List[int]:
        n_clients = max(0, int(n_clients))
        counts = [0 for _ in range(n_clients)]
        for cid, value in enumerate(self.global_release_counts[:n_clients]):
            counts[cid] = int(value)
        return counts

    def _history_counts(self, n_clients: int) -> List[int]:
        counts = [0 for _ in range(max(0, int(n_clients)))]
        for row in self.history:
            for cid, value in enumerate(row[: len(counts)]):
                counts[cid] += int(bool(value))
        return counts

    def _fairness_score(
        self,
        subset: Sequence[int],
        history_counts: Sequence[int],
        n_clients: int,
    ) -> Tuple[int, int, int, Tuple[int, ...]]:
        post = [int(x) for x in history_counts[: max(0, int(n_clients))]]
        for cid in subset:
            if 0 <= int(cid) < len(post):
                post[int(cid)] += 1
        if post:
            post_range = max(post) - min(post)
            post_square_sum = sum(v * v for v in post)
        else:
            post_range = 0
            post_square_sum = 0
        selected_history_sum = sum(int(history_counts[int(cid)]) for cid in subset)
        return (
            int(post_range),
            int(post_square_sum),
            int(selected_history_sum),
            tuple(int(cid) for cid in subset),
        )

    def _window_with_current(self, current: List[int]) -> List[List[int]]:
        if self.window <= 1:
            return [current]
        return self.history[-(self.window - 1) :] + [current]

    def _round_unsafe(self, current: List[int], round_id: int) -> List[Dict[str, Any]]:
        support = int(sum(current))
        if 0 < support < self.cover_k:
            return [
                {
                    "kind": "round",
                    "round": int(round_id),
                    "support": support,
                    "required": int(self.cover_k),
                }
            ]
        return []

    def _single_round_unsafe(
        self, candidates: Sequence[Sequence[int]], round_id: int
    ) -> List[Dict[str, Any]]:
        unsafe: List[Dict[str, Any]] = []
        start_round = int(round_id) - len(candidates) + 1
        for idx, row in enumerate(candidates):
            support = int(sum(int(bool(x)) for x in row))
            if 0 < support < self.cover_k:
                unsafe.append(
                    {
                        "kind": "round",
                        "round": int(start_round + idx),
                        "support": support,
                        "required": int(self.cover_k),
                    }
                )
        return unsafe

    def _pattern_unsafe(
        self, candidates: Sequence[Sequence[int]], round_id: int
    ) -> List[Dict[str, Any]]:
        if not candidates:
            return []
        n_clients = len(candidates[0])
        pattern_counts: Dict[Tuple[int, ...], int] = {}
        for cid in range(n_clients):
            pattern = tuple(int(row[cid]) for row in candidates)
            if not any(pattern):
                continue
            pattern_counts[pattern] = pattern_counts.get(pattern, 0) + 1

        unsafe: List[Dict[str, Any]] = []
        for pattern, count in pattern_counts.items():
            if 0 < count < self.pattern_k:
                unsafe.append(
                    {
                        "kind": "pattern",
                        "round": int(round_id),
                        "pattern": "".join(str(x) for x in pattern),
                        "support": int(count),
                        "required": int(self.pattern_k),
                    }
                )
        return unsafe

    def _pairwise_diff_unsafe(
        self, candidates: Sequence[Sequence[int]], round_id: int
    ) -> List[Dict[str, Any]]:
        unsafe: List[Dict[str, Any]] = []
        for i in range(len(candidates)):
            for j in range(i):
                diff = [int(a) - int(b) for a, b in zip(candidates[i], candidates[j])]
                unsafe.extend(
                    self._coef_vector_unsafe(
                        diff,
                        round_id,
                        kind="window_diff",
                        coef_desc=f"{i}-{j}",
                    )
                )
        return unsafe

    def _algebra_unsafe(
        self, candidates: Sequence[Sequence[int]], round_id: int
    ) -> List[Dict[str, Any]]:
        unsafe: List[Dict[str, Any]] = []
        m = len(candidates)
        if m == 0:
            return unsafe

        if self.algebra_coef != "ternary":
            coefs_iter = product((-1, 0, 1), repeat=m)
        else:
            coefs_iter = product((-1, 0, 1), repeat=m)

        seen = set()
        for coefs in coefs_iter:
            if not any(coefs):
                continue
            # Skip sign-duplicated checks: a and -a produce equivalent evidence.
            first_nonzero = next((x for x in coefs if x != 0), 0)
            if first_nonzero < 0:
                continue
            key = tuple(int(x) for x in coefs)
            if key in seen:
                continue
            seen.add(key)

            vec = []
            for cid in range(len(candidates[0])):
                value = 0
                for coef, row in zip(coefs, candidates):
                    value += int(coef) * int(row[cid])
                vec.append(value)

            unsafe.extend(
                self._coef_vector_unsafe(
                    vec,
                    round_id,
                    kind="window_algebra",
                    coef_desc=",".join(str(int(x)) for x in coefs),
                )
            )
        return unsafe

    def _coef_vector_unsafe(
        self,
        vec: Sequence[int],
        round_id: int,
        *,
        kind: str,
        coef_desc: str,
    ) -> List[Dict[str, Any]]:
        groups: Dict[int, int] = {}
        for value in vec:
            value = int(value)
            if value == 0:
                continue
            groups[value] = groups.get(value, 0) + 1

        unsafe: List[Dict[str, Any]] = []
        for coef, count in groups.items():
            if 0 < count < self.cover_k:
                unsafe.append(
                    {
                        "kind": str(kind),
                        "round": int(round_id),
                        "coef": int(coef),
                        "coef_desc": str(coef_desc),
                        "support": int(count),
                        "required": int(self.cover_k),
                    }
                )
        return unsafe

    def _decision(self, round_id: int, unsafe: List[Dict[str, Any]]) -> Dict[str, Any]:
        safe = len(unsafe) == 0
        release = safe or self.action == "release"
        return {
            "round": int(round_id),
            "safe": bool(safe),
            "release": bool(release),
            "cover_k": int(self.cover_k),
            "pattern_k": int(self.pattern_k),
            "window": int(self.window),
            "history_len": int(len(self.history)),
            "action": str(self.action),
            "scope": str(self.scope),
            "unsafe_evidence": unsafe[:16],
            "unsafe_count": int(len(unsafe)),
        }


class MultiRoundSecAggCodebookScheduler:
    """Multi-RoundSecAgg-style structured user selection baseline.

    This baseline follows the public Multi-RoundSecAgg artifact's codebook
    design at the participation-set level:

    - clients are partitioned into bins of size T0;
    - each codeword selects K/T0 bins, i.e. K clients;
    - each round chooses a low-usage codeword, like UserSelection_Codebook.

    In the NDSS task-driven setting, a client still has to be a real local
    candidate first. Therefore the released set is the intersection between
    the selected codeword and the current intent candidates. No window-algebra
    k-cover check is applied here; attack scripts evaluate the resulting
    leakage offline.
    """

    def __init__(
        self,
        n_clients: int,
        select_k: int = 4,
        bin_size: int = 2,
        min_size: int = 2,
        action: str = "suppress",
        seed: int = 0,
    ):
        self.n_clients = max(0, int(n_clients))
        self.select_k = max(1, min(int(select_k), max(1, self.n_clients)))
        self.bin_size = max(1, int(bin_size))
        self.min_size = max(1, int(min_size))
        self.action = str(action or "suppress").strip().lower()
        self.seed = int(seed)
        self.history: List[List[int]] = []
        self.global_release_counts: List[int] = [0 for _ in range(self.n_clients)]
        self.global_release_rounds = 0
        self.codebook = self._make_codebook()

    def check(self, participant_vector: Iterable[int], round_id: int) -> Dict[str, Any]:
        current = [int(bool(x)) for x in participant_vector]
        decision = self.evaluate(current, round_id)
        if bool(decision.get("release", True)):
            self.commit(current)
            decision["history_len"] = int(len(self.history))
        return decision

    def evaluate(self, participant_vector: Iterable[int], round_id: int) -> Dict[str, Any]:
        current = [int(bool(x)) for x in participant_vector]
        support = int(sum(current))
        safe = support == 0 or support >= self.min_size
        return {
            "round": int(round_id),
            "safe": bool(safe),
            "release": bool(safe or self.action == "release"),
            "cover_k": int(self.min_size),
            "pattern_k": int(self.min_size),
            "window": 0,
            "history_len": int(len(self.history)),
            "action": str(self.action),
            "scope": "multiround_secagg_codebook",
            "unsafe_evidence": [] if safe else [
                {
                    "kind": "round",
                    "round": int(round_id),
                    "support": support,
                    "required": int(self.min_size),
                }
            ],
            "unsafe_count": 0 if safe else 1,
        }

    def commit(self, participant_vector: Iterable[int]) -> None:
        current = [int(bool(x)) for x in participant_vector]
        if len(self.global_release_counts) < len(current):
            self.global_release_counts.extend(
                [0 for _ in range(len(current) - len(self.global_release_counts))]
            )
        for cid, value in enumerate(current):
            self.global_release_counts[cid] += int(bool(value))
        self.global_release_rounds += 1
        self.history.append(current)

    def select_release_set(
        self,
        candidate_ids: Iterable[int],
        n_clients: int,
        round_id: int,
        min_size: int = None,
    ) -> Tuple[List[int], Dict[str, Any]]:
        n_clients = max(0, int(n_clients))
        candidates = sorted(
            {int(cid) for cid in candidate_ids if 0 <= int(cid) < n_clients}
        )
        required = max(1, int(min_size if min_size is not None else self.min_size))
        if n_clients != self.n_clients:
            self.n_clients = n_clients
            self.global_release_counts = self.global_release_counts[:n_clients] + [
                0 for _ in range(max(0, n_clients - len(self.global_release_counts)))
            ]
            self.codebook = self._make_codebook()

        if not candidates:
            decision = self.evaluate([0] * n_clients, round_id)
            decision.update(
                {
                    "selected_clients": [],
                    "candidate_clients": [],
                    "release_reason": "empty_candidate_set",
                    "codebook_row": -1,
                    "planned_clients": [],
                }
            )
            return [], decision

        cand_set = set(candidates)
        rows = []
        for row_idx, row in enumerate(self.codebook):
            planned = [cid for cid, value in enumerate(row[:n_clients]) if int(value)]
            selected = [cid for cid in planned if cid in cand_set]
            overlap = len(selected)
            if overlap <= 0:
                continue
            usage_score = sum(self.global_release_counts[cid] for cid in planned)
            selected_usage = sum(self.global_release_counts[cid] for cid in selected)
            rows.append(
                (
                    -overlap,
                    usage_score,
                    selected_usage,
                    self._stable_tiebreak(row_idx, round_id),
                    row_idx,
                    planned,
                    selected,
                )
            )

        viable = [item for item in rows if len(item[6]) >= required]
        if viable:
            viable.sort()
            _, usage_score, selected_usage, _, row_idx, planned, selected = viable[0]
            vector = [0] * n_clients
            for cid in selected:
                vector[cid] = 1
            decision = self.evaluate(vector, round_id)
            decision.update(
                {
                    "selected_clients": list(selected),
                    "candidate_clients": list(candidates),
                    "release_reason": "multiround_secagg_codebook_intersection",
                    "codebook_row": int(row_idx),
                    "planned_clients": list(planned),
                    "codebook_select_k": int(self.select_k),
                    "codebook_bin_size": int(self.bin_size),
                    "planned_usage_sum": int(usage_score),
                    "selected_usage_sum": int(selected_usage),
                }
            )
            return list(selected), decision

        rows.sort()
        if rows:
            _, usage_score, selected_usage, _, row_idx, planned, selected = rows[0]
        else:
            usage_score = 0
            selected_usage = 0
            row_idx = -1
            planned = []
            selected = []
        decision = self.evaluate([0] * n_clients, round_id)
        decision.update(
            {
                "safe": False,
                "release": False if self.action != "release" else True,
                "selected_clients": [],
                "candidate_clients": list(candidates),
                "release_reason": "no_codebook_intersection_meets_min_size",
                "codebook_row": int(row_idx),
                "planned_clients": list(planned),
                "best_intersection_clients": list(selected),
                "codebook_select_k": int(self.select_k),
                "codebook_bin_size": int(self.bin_size),
                "planned_usage_sum": int(usage_score),
                "selected_usage_sum": int(selected_usage),
            }
        )
        return [], decision

    def _make_codebook(self) -> List[List[int]]:
        n = max(0, int(self.n_clients))
        if n <= 0:
            return []

        bin_size = max(1, int(self.bin_size))
        bins = []
        for start in range(0, n, bin_size):
            bins.append(list(range(start, min(start + bin_size, n))))

        bins_per_row = max(1, int(math.ceil(float(self.select_k) / float(bin_size))))
        bins_per_row = min(bins_per_row, len(bins))

        codebook = []
        for combo in combinations(range(len(bins)), bins_per_row):
            row = [0 for _ in range(n)]
            for bin_idx in combo:
                for cid in bins[bin_idx]:
                    row[cid] = 1
            codebook.append(row)

        if not codebook:
            codebook = [[1 for _ in range(n)]]
        return codebook

    def _stable_tiebreak(self, row_idx: int, round_id: int) -> float:
        rng = random.Random((self.seed + 1000003 * int(round_id) + 9176 * int(row_idx)))
        return rng.random()

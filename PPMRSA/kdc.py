# -*- coding: utf-8 -*-
"""
KDC 进程（最小改动接入 server/client）

- 接收 S^t（本轮参与客户端集合）
- 按论文参数执行 eshe.HE_Setup / eshe.HE_KeyGen
  * log q = 478, log p = 460, log n = 15 (=> n = 2^15)
  * χ_s：三值分布（库已实现 ternary_poly）；将“参数 64”作为 Bs 传入
  * χ_e：N(0, 1.22)（库内部 sigma = sqrt(1.22)）
  * 精度 log q0 = 16 为打包侧 EP 模块参数，此处不涉及
- 采样 a0 ∈ R_q（KeyGen 得到）、S_i ~ ternary、S=ΣS_i、B ~ U[0,1]
- 计算 S_sp = S - Σ_{i∈S^t} S_i (mod q)
- 分发：
  * 客户端 i∈S^t: {a0, S_i, S, B, pp}
  * 服务器:        {a0, S_sp, S, B, pp}
- 接收 {(C_i,P_i)}，生成轻量承诺（SHA256 前16字节），用 HMAC-SHA256 签名，下发给各客户端
"""

# ===== 你项目里常见的 import（保持风格一致）=====
import os
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from collections import OrderedDict
import time
from utils.util import logging
import random
import tenseal as ts
from threading import Thread
from encryption.ckks import ckks_enc, ckks_dec
from encryption.bfv import bfv_enc, bfv_dec
from encryption.paillier import paillier_enc, paillier_dec

import utils.min_hash as min_lsh

import pickle
from multiprocessing import shared_memory

# ===== KDC 自身依赖 =====
import struct
import hashlib
import hmac
import secrets
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

# Ed25519 签名/序列化
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives import serialization

# ===== ESHE Python 包装 =====
import eshe_py as eshe  # HE_Setup / HE_KeyGen
# ===== ESHE RNG 兼容层 =====
# 不同 eshe_py 构建版本对 RNG 的绑定方式不一致：
# - 有的版本允许直接传 int(seed)
# - 有的版本要求传入一个 RNG engine 实例（如 mt19937_64）
# 这里做一次兼容封装，避免 TypeError 打印巨量参数刷屏。

def _eshe_build_rng(seed: int):
    candidates = [
        "make_rng", "rng_from_seed", "RNG", "rng",
        "MT19937_64", "mt19937_64", "MT19937", "mt19937",
        "RandomEngine", "PRG", "prg",
    ]
    for name in candidates:
        if hasattr(eshe, name):
            ctor = getattr(eshe, name)
            try:
                return ctor(int(seed))
            except Exception:
                try:
                    return ctor(seed)
                except Exception:
                    continue
    return None

import os
import contextlib

@contextlib.contextmanager
def _silence_fds():
    devnull = os.open(os.devnull, os.O_WRONLY)
    old_stdout = os.dup(1)
    old_stderr = os.dup(2)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(old_stdout, 1)
        os.dup2(old_stderr, 2)
        os.close(old_stdout)
        os.close(old_stderr)
        os.close(devnull)

def _eshe_call_with_seed_or_rng(fn, *args, seed: int):
    """
    统一用 seed/可选 RNG 调用 eshe_py 的 pybind 接口，并避免 pybind11 在 TypeError 中
    打印巨量实参（刷屏大整数）。

    兼容策略（按顺序尝试）：
    1) fn(*args, seed=int(seed))  (keyword seed)
    2) fn(*args, int(seed))       (positional seed)
    3) fn(*args)                  (不传 seed，交给库内部 RNG)
    4) 若可构造 RNG：fn(*args, rng) 或 fn(*args, rng=rng)
    """
    last_exc = None

    with _silence_fds():
        try:
            return fn(*args, seed=int(seed))
        except TypeError as e:
            last_exc = e

        try:
            return fn(*args, int(seed))
        except TypeError as e:
            last_exc = e

        try:
            return fn(*args)
        except TypeError as e:
            last_exc = e

        rng = _eshe_build_rng(int(seed))
        if rng is not None:
            try:
                return fn(*args, rng)
            except TypeError as e:
                last_exc = e
            try:
                return fn(*args, rng=rng)
            except TypeError as e:
                last_exc = e

    msg = str(last_exc).splitlines()[0] if last_exc is not None else "unknown TypeError"
    raise TypeError(f"eshe_py call failed (signature mismatch). {msg}") from None




import threading
import json
import math
import queue as py_queue


# ------------------ 配置与工具 ------------------
@dataclass
class KDCConfig:
    # —— 论文强制参数 —— #
    n_bits: int = 15
    p_bits: int = 460
    q_bits: int = 478
    Bs: int = 64
    Be: int = 122
    k_bits: int = 256

    # HMAC 私钥
    hmac_secret: bytes = secrets.token_bytes(32)

    # 数据目录与数据集（供从磁盘读取 S^t / P_i）
    data_dir: str = "./data"
    dataset: str = "default"

    @property
    def n(self) -> int:
        return 1 << self.n_bits


def _encode_cid_8b(cid) -> bytes:
    """将 cid 规范为8字节：int→8B大端；否则sha256(cid)[:8]"""
    try:
        x = int(cid)
        if x < 0 or x > (1 << 64) - 1:
            raise ValueError
        return x.to_bytes(8, "big", signed=False)
    except Exception:
        return hashlib.sha256(str(cid).encode("utf-8")).digest()[:8]


def _ser_P_deterministic(P) -> bytes:
    """
    规范化序列化 P：
    - float: IEEE754 双精度大端
    - int:   8B 大端无符号
    - list/tuple: 递归编码后拼接
    - 其他:   JSON 严格转字符串
    """
    def enc(x):
        if isinstance(x, float):
            if math.isnan(x):
                x = float("nan")
            return struct.pack(">d", x)
        if isinstance(x, int):
            return int(x).to_bytes(8, "big", signed=False)
        if isinstance(x, (list, tuple)):
            return b"".join(enc(t) for t in x)
        return json.dumps(x, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    return enc(P)


def _read_selected_from_disk(path: str):
    with open(path, "rb") as f:
        blob = f.read()
    obj = pickle.loads(blob)
    if not (isinstance(obj, (list, tuple)) and len(obj) == 2):
        raise ValueError("selected file format invalid")
    return list(obj[0]), list(obj[1])


def _vec_mod_q(v: List[int], q: int) -> List[int]:
    return [((int(x) % q) + q) % q for x in v]


def _vec_add(a: List[int], b: List[int], q: int) -> List[int]:
    return [((int(x) + int(y)) % q) for x, y in zip(a, b)]


def _vec_sub(a: List[int], b: List[int], q: int) -> List[int]:
    return [((int(x) - int(y)) % q) for x, y in zip(a, b)]


def _int_be(x: int, nbytes: int = 8) -> bytes:
    return int(x).to_bytes(nbytes, "big", signed=False)


def _xor_bytes(a: bytes, b: bytes) -> bytes:
    L = max(len(a), len(b))
    a = a.ljust(L, b"\x00")
    b = b.ljust(L, b"\x00")
    return bytes(x ^ y for x, y in zip(a, b))


def _ser_poly_head(poly, q_bits: int, take: int = 32) -> bytes:
    qbytes = (int(q_bits) + 7) // 8
    buf = bytearray()
    for x in poly[: min(take, len(poly))]:
        buf.extend(int(x).to_bytes(qbytes, "big", signed=False))
    return bytes(buf)


def _poly_sha256_hex(poly) -> str:
    arr = [int(x) for x in list(poly)]
    h = hashlib.sha256()
    for x in arr:
        h.update(str(int(x)).encode("utf-8"))
        h.update(b",")
    return h.hexdigest()


def _poly_debug_summary(name: str, poly, head: int = 8, tail: int = 8) -> str:
    arr = [int(x) for x in list(poly)]
    poly_hash = _poly_sha256_hex(arr)
    head_vals = arr[:head]
    tail_vals = arr[-tail:] if len(arr) > tail else arr
    return (
        f"{name}: len={len(arr)}, sha256={poly_hash[:16]}, "
        f"head={head_vals}, tail={tail_vals}"
    )


def _bytes_debug_summary(name: str, b) -> str:
    if isinstance(b, bytes):
        bb = b
    elif isinstance(b, bytearray):
        bb = bytes(b)
    elif isinstance(b, list):
        bb = bytes(int(x) & 0xFF for x in b)
    else:
        bb = str(b).encode("utf-8")
    return (
        f"{name}: len={len(bb)}, sha256={hashlib.sha256(bb).hexdigest()[:16]}, "
        f"hex={bb.hex()}"
    )


def _sum_si_map_mod_q(si_map, q: int):
    vals = list(si_map.values())
    if len(vals) == 0:
        return []
    acc = [0] * len(vals[0])
    for si in vals:
        acc = _vec_add(acc, [int(x) for x in list(si)], q)
    return acc


def _read_selected_map(data_dir: str, dataset: str):
    selected_file = os.path.join(data_dir, dataset + "selected")
    with open(selected_file, "rb") as f:
        blob = f.read()
    obj = pickle.loads(blob)
    if not (isinstance(obj, (list, tuple)) and len(obj) == 2):
        raise ValueError("selected file format invalid")
    client_selected, new_weights = list(obj[0]), list(obj[1])

    if len(client_selected) != len(new_weights):
        raise ValueError("selected file length mismatch: ids vs weights")

    clients_weights_map = dict(zip(client_selected, new_weights))
    return client_selected, clients_weights_map


# ============ 关键修复：兼容 eshe_py.Keys 不是 dict 的取值 ============
def _pick(obj, name, default=None):
    """从 dict 或对象中取字段（兼容 dict / obj.attr / obj.attr() / obj.get_xxx() ）"""
    if obj is None:
        return default

    # dict
    if isinstance(obj, dict):
        return obj.get(name, default)

    # 支持 obj["xx"] 的情况（如果实现了 __getitem__）
    try:
        return obj[name]
    except Exception:
        pass

    # 属性 / 方法
    if hasattr(obj, name):
        v = getattr(obj, name)
        return v() if callable(v) else v

    # 常见 getter 命名
    for cand in (f"get_{name}", f"get{name}", name.upper(), name.lower()):
        if hasattr(obj, cand):
            v = getattr(obj, cand)
            return v() if callable(v) else v

    return default


def _pick_any(obj, names, default=None):
    """按候选名依次尝试，取到第一个非 None 的值"""
    for n in names:
        v = _pick(obj, n, None)
        if v is not None:
            return v
    return default


# ------------------ 主进程入口 ------------------
def kdc_process(args, kwargs_IPC):
    """
    IPC 期望：
      - kdc_server_q        : server→KDC 的请求队列
      - kdc_server_resp_q   : KDC→server 的响应队列
      - kdc_cli_queues      : dict[client_id -> mp.Queue]，KDC→各客户端队列
    """
    kdc_server_q = kwargs_IPC.get("kdc_server_q")
    kdc_server_resp_q = kwargs_IPC.get("kdc_server_resp_q")
    kdc_cli_queues = kwargs_IPC.get("kdc_cli_queues")
    kdc_mask_q = kwargs_IPC.get("kdc_mask_q")

    if kdc_server_q is None or kdc_server_resp_q is None or kdc_cli_queues is None:
        raise RuntimeError("KDC: 缺少 IPC 句柄（kdc_server_q / kdc_server_resp_q / kdc_cli_queues）")

    cfg = KDCConfig()
    cfg.data_dir = args.data_dir
    cfg.dataset = args.dataset
    print(f"[KDC] cfg.data_dir={cfg.data_dir}, cfg.dataset={cfg.dataset}")

    server_id: Optional[str] = None
    S_t: List = []
    clients_weights_map: Dict = {}
    round_t: int = 0

    pp = None
    pp_params = None  # <<<<<< 加这一行
    keys = None
    q_mod = None
    a0 = None
    S = None
    Si_map: Dict = {}
    B: bytes = b""

    weights: Dict = {}
    commitments: Dict = {}

    ed25519_sk = None
    ed25519_pk_hex = ""

    pkg_mask_lock = threading.Lock()
    pkg_mask_meta: Dict[int, Dict] = {}
    pkg_mask_records: Dict[int, Dict[int, List[int]]] = {}
    pkg_mask_results: Dict[int, Dict] = {}
    pkg_mask_stop = threading.Event()

    def _norm_pkg_mask(mask, batch_num: int) -> List[int]:
        batch_num = max(0, int(batch_num))
        out = []
        if mask is None:
            mask = []
        try:
            src = list(mask)
        except Exception:
            src = []
        for x in src[:batch_num]:
            out.append(1 if int(x) != 0 else 0)
        if len(out) < batch_num:
            out.extend([0] * (batch_num - len(out)))
        return out

    def _normalize_weight_map_for_participants(weight_map: Dict, participants: List[int]) -> Dict[int, float]:
        participants = [int(x) for x in list(participants)]
        if len(participants) == 0:
            return {}
        vals = {}
        for cid in participants:
            v = None
            if isinstance(weight_map, dict):
                v = weight_map.get(cid, weight_map.get(str(cid), None))
            try:
                v = float(v)
            except Exception:
                v = 0.0
            if not np.isfinite(v) or v < 0.0:
                v = 0.0
            vals[int(cid)] = float(v)
        den = float(sum(vals.values()))
        if den <= 0.0:
            uni = 1.0 / float(len(participants))
            return {int(cid): float(uni) for cid in participants}
        return {int(cid): float(vals[int(cid)] / den) for cid in participants}

    def _compute_pkg_lambda_weights(participants: List[int], records: Dict[int, List[int]], valid_mask: List[int], batch_num: int) -> Dict[str, Dict[int, float]]:
        """
        Package-level visibility-constrained contribution-aware weighting:
          1) p_sk is the SP-side partial aggregation weight from sketch similarity.
          2) KGC computes f_c over the global valid package-position set K_t.
          3) p_cov = (f_c + xi) / sum_c(f_c + xi).
          4) lambda = rho * p_sk + (1-rho) * p_cov.
        The SP only receives K_t; f_c / p_cov / lambda are only sent to the
        corresponding client.
        """
        participants = [int(x) for x in list(participants)]
        batch_num = int(batch_num)
        if len(participants) == 0:
            return {"partial": {}, "coverage_score": {}, "coverage": {}, "lambda": {}}

        rho = float(getattr(args, "kgc_pkg_weight_fusion_rho", 0.5))
        rho = max(0.0, min(1.0, rho))
        vartheta = float(getattr(args, "kgc_pkg_weight_smooth_eps", 1e-12))
        vartheta = max(0.0, vartheta)
        xi = float(getattr(args, "kgc_pkg_weight_smooth_xi", 1e-6))
        xi = max(0.0, xi)

        partial_w = _normalize_weight_map_for_participants(clients_weights_map, participants)
        valid_mask = _norm_pkg_mask(valid_mask, batch_num)
        valid_idx = [idx for idx, bit in enumerate(valid_mask) if int(bit) != 0]
        denom_valid = float(len(valid_idx)) + vartheta

        coverage_score: Dict[int, float] = {}
        for cid in participants:
            mask = _norm_pkg_mask(records.get(int(cid), []), batch_num)
            if len(valid_idx) == 0:
                score = 0.0
            else:
                hit = sum(1 for idx in valid_idx if idx < len(mask) and int(mask[idx]) != 0)
                score = float(hit) / float(denom_valid)
            coverage_score[int(cid)] = float(score)

        cov_vals = {int(cid): float(coverage_score[int(cid)] + xi) for cid in participants}
        cov_den = float(sum(cov_vals.values()))
        if cov_den <= 0.0:
            coverage_w = {int(cid): 1.0 / float(len(participants)) for cid in participants}
        else:
            coverage_w = {int(cid): float(cov_vals[int(cid)] / cov_den) for cid in participants}

        lambda_w = {
            int(cid): float(rho * partial_w[int(cid)] + (1.0 - rho) * coverage_w[int(cid)])
            for cid in participants
        }

        return {
            "partial": partial_w,
            "coverage_score": coverage_score,
            "coverage": coverage_w,
            "lambda": lambda_w,
        }

    def _register_pkg_mask_round(t_values):
        participants = [int(x) for x in list(S_t)]
        now = time.time()
        with pkg_mask_lock:
            for t_val in set(int(x) for x in t_values):
                meta = pkg_mask_meta.setdefault(
                    int(t_val),
                    {
                        "participants": participants,
                        "skipped_clients": [],
                        "created_at": now,
                        "first_seen_at": None,
                        "batch_num": 0,
                        "done": False,
                    },
                )
                meta["participants"] = participants
                meta["created_at"] = now
                meta["done"] = False

    def _broadcast_pkg_mask_result(t_val: int, result: Dict):
        for cid in result.get("participants", []):
            q_cli = kdc_cli_queues.get(int(cid))
            if q_cli is None:
                continue
            q_cli.put(
                {
                    "type": "pkg_mask_result",
                    "t": int(t_val),
                    "cid": int(cid),
                    "valid_mask": list(result.get("valid_mask", [])),
                    "support_counts": list(result.get("support_counts", [])),
                    "min_support": int(result.get("min_support", 1)),
                    "received_clients": list(result.get("received_clients", [])),
                    "partial_weight": float((result.get("partial_weights", {}) or {}).get(int(cid), 0.0)),
                    "coverage_score": float((result.get("coverage_scores", {}) or {}).get(int(cid), 0.0)),
                    "coverage_weight": float((result.get("coverage_weights", {}) or {}).get(int(cid), 0.0)),
                    "lambda_weight": float((result.get("lambda_weights", {}) or {}).get(int(cid), 0.0)),
                    "weight_fusion_rho": float(getattr(args, "kgc_pkg_weight_fusion_rho", 0.5)),
                }
            )

    def _try_finalize_pkg_mask_round(t_val: int, force: bool = False):
        with pkg_mask_lock:
            meta = pkg_mask_meta.get(int(t_val))
            if meta is None or bool(meta.get("done", False)):
                return

            records = pkg_mask_records.get(int(t_val), {})
            participants = [int(x) for x in meta.get("participants", [])]
            skipped = set(int(x) for x in meta.get("skipped_clients", []))
            expected = participants if participants else sorted(int(x) for x in records.keys())
            expected = [int(cid) for cid in expected if int(cid) not in skipped]
            if force:
                expected = sorted(int(x) for x in records.keys())

            if (not force) and len(records) < len(expected):
                return
            if len(records) == 0:
                return

            batch_num = int(meta.get("batch_num", 0) or 0)
            if batch_num <= 0:
                batch_num = max(len(v) for v in records.values())

            support_counts = [0] * batch_num
            for cid in expected:
                if cid not in records:
                    continue
                mask = _norm_pkg_mask(records[cid], batch_num)
                for idx, bit in enumerate(mask):
                    if bit:
                        support_counts[idx] += 1

            min_support = int(getattr(args, "kgc_pkg_min_support", 2))
            min_support = max(1, min(min_support, max(1, len(expected))))
            valid_mask = [1 if cnt >= min_support else 0 for cnt in support_counts]

            weight_info = _compute_pkg_lambda_weights(expected, records, valid_mask, batch_num)

            result = {
                "participants": expected,
                "received_clients": sorted(int(x) for x in records.keys()),
                "valid_mask": valid_mask,
                "support_counts": support_counts,
                "min_support": min_support,
                "partial_weights": weight_info.get("partial", {}),
                "coverage_scores": weight_info.get("coverage_score", {}),
                "coverage_weights": weight_info.get("coverage", {}),
                "lambda_weights": weight_info.get("lambda", {}),
            }
            pkg_mask_results[int(t_val)] = result
            meta["done"] = True

        _broadcast_pkg_mask_result(int(t_val), result)
        support_counts = [int(x) for x in result.get("support_counts", [])]
        support_nonzero = int(sum(1 for x in support_counts if int(x) > 0))
        support_min = int(min(support_counts)) if support_counts else 0
        weight_head = []
        try:
            for cid in list(result.get("participants", []))[:8]:
                cid_i = int(cid)
                weight_head.append((
                    cid_i,
                    round(float((result.get("partial_weights", {}) or {}).get(cid_i, 0.0)), 6),
                    round(float((result.get("coverage_scores", {}) or {}).get(cid_i, 0.0)), 6),
                    round(float((result.get("coverage_weights", {}) or {}).get(cid_i, 0.0)), 6),
                    round(float((result.get("lambda_weights", {}) or {}).get(cid_i, 0.0)), 6),
                ))
        except Exception:
            weight_head = []
        support_max = int(max(support_counts)) if support_counts else 0
        support_head = support_counts[:16]
        logging(
            f"[KDC][pkg-mask] t={int(t_val)} finalized: "
            f"received={len(result['received_clients'])}/{len(result['participants'])}, "
            f"valid={int(sum(result['valid_mask']))}/{len(result['valid_mask'])}, "
            f"min_support={int(result['min_support'])}, "
            f"support_nonzero={support_nonzero}, "
            f"support_min={support_min}, support_max={support_max}, "
            f"support_head={support_head}, "
            f"rho={float(getattr(args, 'kgc_pkg_weight_fusion_rho', 0.5)):.4f}, "
            f"weight_head(cid,p_sk,f_t,p_cov,lambda_t)={weight_head}",
            args,
        )

    def _pkg_mask_loop():
        if kdc_mask_q is None:
            return
        timeout_s = float(getattr(args, "kgc_pkg_mask_timeout_s", 300))
        while not pkg_mask_stop.is_set():
            try:
                msg = kdc_mask_q.get(timeout=0.2)
            except py_queue.Empty:
                now = time.time()
                stale_rounds = []
                with pkg_mask_lock:
                    for t_val, meta in pkg_mask_meta.items():
                        if bool(meta.get("done", False)):
                            continue
                        first_seen = meta.get("first_seen_at")
                        if first_seen is not None and (now - float(first_seen)) >= timeout_s:
                            stale_rounds.append(int(t_val))
                for t_val in stale_rounds:
                    _try_finalize_pkg_mask_round(t_val, force=True)
                continue
            except Exception:
                continue

            if not isinstance(msg, dict):
                continue
            if msg.get("type") == "pkg_mask_skip":
                try:
                    t_val = int(msg.get("t"))
                    cid = int(msg.get("cid"))
                except Exception:
                    continue

                with pkg_mask_lock:
                    meta = pkg_mask_meta.setdefault(
                        t_val,
                        {
                            "participants": [int(x) for x in list(S_t)],
                            "skipped_clients": [],
                            "created_at": time.time(),
                            "first_seen_at": time.time(),
                            "batch_num": 0,
                            "done": False,
                        },
                    )
                    skipped_clients = set(int(x) for x in meta.get("skipped_clients", []))
                    skipped_clients.add(int(cid))
                    meta["skipped_clients"] = sorted(skipped_clients)

                _try_finalize_pkg_mask_round(t_val, force=False)
                continue

            if msg.get("type") != "pkg_mask_submit":
                continue

            try:
                t_val = int(msg.get("t"))
                cid = int(msg.get("cid"))
                batch_num = int(msg.get("batch_num", 0) or 0)
                mask = _norm_pkg_mask(msg.get("mask", []), batch_num)
            except Exception:
                continue

            with pkg_mask_lock:
                meta = pkg_mask_meta.setdefault(
                    t_val,
                    {
                        "participants": [int(x) for x in list(S_t)],
                        "skipped_clients": [],
                        "created_at": time.time(),
                        "first_seen_at": None,
                        "batch_num": batch_num,
                        "done": False,
                    },
                )
                if not meta.get("participants"):
                    meta["participants"] = [int(x) for x in list(S_t)]
                if meta.get("first_seen_at") is None:
                    meta["first_seen_at"] = time.time()
                meta["batch_num"] = max(int(meta.get("batch_num", 0) or 0), batch_num)

                participants = set(int(x) for x in meta.get("participants", []))
                if participants and cid not in participants:
                    continue

                pkg_mask_records.setdefault(t_val, {})[cid] = mask

            _try_finalize_pkg_mask_round(t_val, force=False)

    # logging(
    # f"[KDC] ready. Using STRICT paper params: n=2^{cfg.n_bits}, p_bits={cfg.p_bits}, q_bits={cfg.q_bits}, Bs={cfg.Bs}, Be={cfg.Be}"
    # )

    # ===== 生成 Ed25519 公私钥对（仅启动一次）=====
    ed25519_sk = Ed25519PrivateKey.generate()
    ed25519_pk = ed25519_sk.public_key()
    ed25519_pk_raw = ed25519_pk.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    ed25519_pk_hex = ed25519_pk_raw.hex()

    pkg_mask_thread = None
    if bool(getattr(args, "kgc_pkg_coord", True)) and kdc_mask_q is not None:
        pkg_mask_thread = threading.Thread(target=_pkg_mask_loop, daemon=True)
        pkg_mask_thread.start()

    # 向服务器公布公钥（服务器用它来验证签名）
    kdc_server_resp_q.put(
        {
            "type": "kdc_pk_announce_ed25519",
            "pk_kdc_hex": ed25519_pk_hex,
            "sig_alg": "Ed25519",
        }
    )

    # 启动时若已有 selected 文件，先读一遍（可选）
    try:
        selected_file = os.path.join(cfg.data_dir, cfg.dataset + "selected")
        if os.path.exists(selected_file):
            clients_share, clients_weights = _read_selected_from_disk(selected_file)
            S_t = list(clients_share)
            # logging(f"[KDC] loaded selected once: |S^t|={len(S_t)}")
            kdc_server_resp_q.put(
                {
                    "type": "selected_info",
                    "t": round_t,
                    "clients_share": clients_share,
                    "clients_weights": clients_weights,
                }
            )
    except Exception as e:
        logging(f"[KDC] load selected failed: {e}")

    # =========================
    # ESHE Setup/KeyGen（一次性） + 每轮子集密钥派生
    #
    # 你当前日志里每轮都打印 "[KDC] ESHE ready"，说明你在每一轮 start_round_from_file 都在重新 KeyGen。
    # 但 client_new.py 只在进程启动时接收一次 client_bundle，之后不会更新 a0/S_i/S/B。
    # 这会导致：
    #   - 客户端仍用“旧密钥”加密
    #   - 服务器用“新密钥”解密
    # 解密不会报错，但明文会变成随机噪声，表现就是 acc≈10% 且 loss 巨大/乱跳。
    #
    # 正确做法（符合 ESAFL/ESHE 论文 Fig.2 的初始化语义）：
    #   - HE_Setup / HE_KeyGen 只做一次（初始化阶段）
    #   - 每轮仅更新 t（并由 PRG 生成 a_t）
    #   - 若你开启了 client selection（每轮只选子集 S^t），则服务器解密应使用子集密钥 s_{S^t}=Σ_{i∈S^t}s_i
    #     （否则会多减掉未参与客户端的 a_t*s_i，解出来是错的）
    # =========================

    # 一次性生成的全局 keys（覆盖全部客户端 0..N_total-1）
    keys_total = None
    Si_total_map: Dict[int, List[int]] = {}  # cid -> s_i (mod q)
    S_total: List[int] = None  # Σ_{all} s_i (mod q) （备用）
    N_total: int = int(getattr(args, 'n_clients', 0) or 0)

    def _he_setup_and_keygen_once():
        """只在初始化时调用一次：生成 pp/a0/B 以及全体客户端的 s_i。"""
        nonlocal pp, pp_params, keys_total, q_mod, a0, B, S_total, N_total

        if N_total <= 0:
            raise RuntimeError("KDC: args.n_clients missing/invalid; cannot init ESHE keys")

        n = cfg.n
        p_bits = getattr(args, "p_bits", cfg.p_bits)
        q_bits = getattr(args, "q_bits", cfg.q_bits)
        Bs = getattr(args, "Bs", cfg.Bs)
        Be = getattr(args, "Be", cfg.Be)
        k_bits = getattr(args, "k_bits", cfg.k_bits)

        pp = eshe.HE_Setup(int(n), int(p_bits), int(q_bits), int(Bs), int(Be))
        pp_params = {
            "n": int(n),
            "p_bits": int(p_bits),
            "q_bits": int(q_bits),
            "Bs": int(Bs),
            "Be": int(Be),
        }

        # 关键：不要从 pp 读取 q（会返回 NTL::ZZ 导致 pybind 转换失败）
        q_mod = 1 << int(q_bits)

        # KeyGen（一次性，覆盖全部客户端）
        rng_seed = secrets.randbits(64)
        keys_total = _eshe_call_with_seed_or_rng(eshe.HE_KeyGen, pp, int(N_total), int(k_bits), seed=int(rng_seed))

        # 取 a0 / s / s_i / B_bits
        a0_raw = _pick_any(keys_total, ["a0", "A0"], None)
        S_raw = _pick_any(keys_total, ["s", "S", "s_agg", "S_sum", "s_sum"], None)
        s_i_raw = _pick_any(keys_total, ["s_i", "s_i_list", "si", "si_list", "s_list"], None)
        if s_i_raw is None and hasattr(keys_total, "si_size") and hasattr(keys_total, "si_at"):
            try:
                m = int(keys_total.si_size())
                s_i_raw = [list(keys_total.si_at(i)) for i in range(m)]
            except Exception:
                s_i_raw = None

        if a0_raw is None or S_raw is None or s_i_raw is None:
            try:
                avail = [x for x in dir(keys_total) if not x.startswith("_")]
            except Exception:
                avail = []
            raise RuntimeError(
                f"KDC: cannot extract keys fields (one-time). a0={a0_raw is not None}, S={S_raw is not None}, s_i={s_i_raw is not None}. keys_dir={avail[:50]}"
            )

        a0 = list(a0_raw)
        S_total = list(S_raw)

        s_i_list = list(s_i_raw)
        if len(s_i_list) != int(N_total):
            raise RuntimeError(f"KDC: len(s_i_list)={len(s_i_list)} != N_total={N_total}")

        Si_total_map.clear()
        for cid in range(int(N_total)):
            Si_total_map[int(cid)] = list(s_i_list[cid])

        _bb = _pick_any(keys_total, ["B_bits", "b_bits", "B", "bbits"], b"")
        if isinstance(_bb, (list, bytearray)):
            _bb = bytes(_bb)
        elif not isinstance(_bb, (bytes, bytearray)):
            _bb = b""
        B = bytes(_bb)

        # logging(f"[KDC] ESHE init OK (ONE-TIME): n={len(S_total)}, N_total={N_total}")

    def _derive_round_keys_for_subset():
        """每轮根据 S^t（参与集合）派生：S_round=Σ_{i∈S^t} s_i，并填充 Si_map。"""
        nonlocal S, Si_map

        if keys_total is None:
            _he_setup_and_keygen_once()

        # 聚合子集密钥：S_round = Σ_{cid∈S_t} s_cid
        S_round = [0] * len(S_total)
        for cid in S_t:
            si = Si_total_map.get(int(cid))
            if si is None:
                raise RuntimeError(f"KDC: missing s_i for cid={cid} (N_total={N_total})")
            S_round = _vec_add(S_round, si, q_mod)

        S = list(S_round)

        # 为本轮参与客户端填充 Si_map（便于 client_bundle 下发）
        Si_map.clear()
        for cid in S_t:
            Si_map[int(cid)] = list(Si_total_map[int(cid)])

        # logging(f"[KDC] ESHE round key ready: n={len(S)}, |S^t|={len(S_t)}")
        # logging(f"[KDC][KEYDBG] {_poly_debug_summary('a0', a0)}")
        # logging(f"[KDC][KEYDBG] {_poly_debug_summary('S', S)}")
        # logging(f"[KDC][KEYDBG] {_bytes_debug_summary('B', B)}")
        # for cid in S_t:
        # logging(f"[KDC][KEYDBG] cid={int(cid)} {_poly_debug_summary('S_i', Si_map[int(cid)])}")

        # S_from_si = _sum_si_map_mod_q(Si_map, q_mod)
        # logging(f"[KDC][KEYCHK] {_poly_debug_summary('sum_S_i_mod_q', S_from_si)}")
        # logging(
        # f"[KDC][KEYCHK] hash(sum(S_i) mod q)={_poly_sha256_hex(S_from_si)[:16]} "
        # f"hash(S)={_poly_sha256_hex(S)[:16]} "
        # f"equal={S_from_si == [int(x) for x in list(S)]}"
        # )

    def _make_server_bundle():
        # 关键：带上 N（用于 EP_Setup 的 pad 计算），否则 server 默认 N=1 会导致解包全错。
        # 关键：ESHE(topk) 场景下，每个 batch 的“参与客户端集合”可能不同（因为每个客户端的 topk mask 不同）。
        #       若服务器解密时始终用全体 S^t 的聚合密钥 S=Σ_{i∈S^t}s_i，会把“没参与该 batch 的客户端”也算进去，
        #       解密会出现系统性偏差（表现为 acc≈10% 且 loss 巨大/乱跳）。
        #       因此这里把本轮参与客户端的 s_i（Si_map）一并下发给服务器，使其能按 batch 计算 s_sum_batch。
        return {
            "a0": a0,
            "S": S,
            "B": B,
            "pp_params": pp_params,
            "N": int(N_total),
            "S_t": list(map(int, S_t)),
            "Si_map": {int(cid): list(Si_map[int(cid)]) for cid in S_t},
        }

    def _make_client_bundle(cid):
        return {
            "a0": a0,
            "S_i": Si_map[int(cid)],
            "S": S,
            "B": B,
            "pp_params": pp_params,
            "N": int(N_total),
        }

    def _make_commitments_and_push_per_client_t(t_map: Dict[str, int]):
        if ed25519_sk is None or not ed25519_pk_hex:
            raise RuntimeError("KDC: Ed25519 密钥未初始化")

        DS = b"fedphe/commitment-v1"
        St_bytes = ",".join(sorted(map(str, S_t))).encode("utf-8")

        ci_map = {}
        cnt = 0
        t_map_used = {}

        for cid in S_t:
            P = clients_weights_map.get(cid)
            if P is None:
                logging(f"[KDC][warn] no P for cid={cid}, skip")
                continue

            t_val = int(t_map.get(str(cid), round_t))
            t_bytes = t_val.to_bytes(8, "big", signed=False)

            h_c = hashlib.sha256()
            h_c.update(DS)
            h_c.update(_ser_P_deterministic(P))
            h_c.update(t_bytes)
            h_c.update(St_bytes)
            c_full = h_c.digest()
            c16 = c_full[:16]

            r_i = secrets.token_bytes(16)
            cid_bytes = _encode_cid_8b(cid)
            msg = b"".join([DS, t_bytes, cid_bytes, c16, r_i])

            v_ed25519 = ed25519_sk.sign(msg)
            v_hmac = hmac.new(cfg.hmac_secret, msg, hashlib.sha256).digest()

            commitments[cid] = {"c": c16, "v_ed25519": v_ed25519, "v_hmac": v_hmac, "r": r_i, "t": t_val}

            q_cli = kdc_cli_queues.get(cid)
            if q_cli is not None:
                q_cli.put(
                    {
                        "type": "commitment",
                        "cid": cid,
                        "P": P,
                        "v_ed25519_hex": v_ed25519.hex(),
                        "v_hmac_hex": v_hmac.hex(),
                        "t": t_val,
                        "c_hex": c16.hex(),
                        "r_hex": r_i.hex(),
                        "pk_kdc_hex": ed25519_pk_hex,
                        "sig_alg": "Ed25519+HMAC-SHA256",
                    }
                )
                cnt += 1
            else:
                logging(f"[KDC][warn] no queue for cid={cid}, skip commitment")

            ci_map[cid] = c16.hex()
            t_map_used[str(cid)] = t_val

        if bool(getattr(args, "kgc_pkg_coord", True)) and len(t_map_used) > 0:
            _register_pkg_mask_round(t_map_used.values())

        kdc_server_resp_q.put(
            {
                "type": "commitments_announce",
                "ci_map": ci_map,
                "t_map": t_map_used,
                "pk_kdc_hex": ed25519_pk_hex,
                "sig_alg": "Ed25519",
            }
        )
        # logging(f"[KDC] pushed commitments to {cnt} clients; announced {len(ci_map)} commitments to server")

    # —— 主消息循环 —— #
    while True:
        try:
            req = kdc_server_q.get()
        except (KeyboardInterrupt, SystemExit):
            break

        if not isinstance(req, dict) or "op" not in req:
            kdc_server_resp_q.put({"type": "error", "msg": "invalid request"})
            continue

        op = req["op"]

        if op == "start_round_from_file":
            try:
                t_map = req.get("t_map", {})
                t_map = {str(k): int(v) for k, v in t_map.items()}

                # 读本轮参与集合与权重
                S_t, clients_weights_map = _read_selected_map(cfg.data_dir, cfg.dataset)
                round_t += 1

                _derive_round_keys_for_subset()

                kdc_server_resp_q.put({"type": "server_bundle", "bundle": _make_server_bundle()})
                kdc_server_resp_q.put({"type": "ack", "for": "start_round_from_file"})

                for cid in S_t:
                    q_cli = kdc_cli_queues.get(cid)
                    if q_cli is not None:
                        q_cli.put({"type": "client_bundle", "bundle": _make_client_bundle(cid)})
                    else:
                        logging(f"[KDC][warn] no queue for cid={cid}, skip client_bundle")

                _make_commitments_and_push_per_client_t(t_map)

            except Exception as e:
                logging(f"[KDC] start_round_from_file failed: {e}")
                kdc_server_resp_q.put({"type": "error", "msg": f"start_round_from_file failed: {e}"})

        elif op == "pull_server_bundle":
            if a0 is None or S is None:
                kdc_server_resp_q.put({"type": "error", "msg": "server bundle not ready"})
            else:
                kdc_server_resp_q.put({"type": "server_bundle", "bundle": _make_server_bundle()})

        elif op == "shutdown":
            pkg_mask_stop.set()
            if pkg_mask_thread is not None:
                try:
                    pkg_mask_thread.join(timeout=1.0)
                except Exception:
                    pass
            kdc_server_resp_q.put({"type": "ack", "for": "shutdown"})
            logging("[KDC] shutdown by server request")
            break

        else:
            kdc_server_resp_q.put({"type": "error", "msg": f"unknown op: {op}"})

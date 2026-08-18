import os
import json
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from collections import OrderedDict
import time
import random
from threading import Thread
from utils.util import logging
import tenseal as ts
import pickle
import utils.min_hash as lsh
import time
from functools import reduce
from multiprocessing import Pool, cpu_count
from utils import sampling
from sklearn.cluster import KMeans
from encryption.paillier import paillier_dec, paillier_enc
from encryption.bfv import bfv_dec
from client_new import params_tolist, round_params_tolist, params_tomodel, params_tomodel_round, test_epoch
from utils.util import model_init
from models.qwen2_5_vl_fedbiot import build_qwen_vl_fedbiot_model, server_offsite_align
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.exceptions import InvalidSignature
import hashlib




import math
import queue
from utils.util import logging

import eshe_py as eshe

VLM_DATASETS = ("DRIVER_EMOTION", "MNIST_VLM", "MIVS", "NUSCENES_QA")

try:
    from privacy.pp_metadata import PPMetadataRecorder, summarize_upload_metadata
    from privacy.pp_scheduler import KCoveredScheduler, MultiRoundSecAggCodebookScheduler
except Exception:
    PPMetadataRecorder = None
    summarize_upload_metadata = None
    KCoveredScheduler = None
    MultiRoundSecAggCodebookScheduler = None

try:
    from privacy.pp_events import write_task_sidecar
except Exception:
    write_task_sidecar = None


def _is_pp_skip_msg(msg):
    return (
        isinstance(msg, (list, tuple))
        and len(msg) >= 2
        and isinstance(msg[1], dict)
        and msg[1].get("type") == "pp_skip"
    )


def _is_pp_intent_msg(msg):
    return (
        isinstance(msg, (list, tuple))
        and len(msg) >= 2
        and isinstance(msg[1], dict)
        and msg[1].get("type") == "pp_intent"
    )


def _write_next_pp_task_sidecar(args, round_id: int):
    if write_task_sidecar is None:
        return None
    if not (
        bool(getattr(args, "pp_privacy", False))
        or bool(getattr(args, "pp_task_adaptive_adapter", False))
    ):
        return None
    try:
        desc = write_task_sidecar(args, int(round_id))
        logging(
            f"[Server][PP][task] next_round={int(round_id)} "
            f"task={desc.get('task')} profile={desc.get('profile')} "
            f"layers={desc.get('adapter_layers')} head={desc.get('task_head')}",
            args,
        )
        return desc
    except Exception as task_e:
        logging(
            f"[Server][PP][task][warn] failed to write next task sidecar "
            f"round={int(round_id)} err={repr(task_e)}",
            args,
        )
        return None


def _safe_eshe_build_info():
    try:
        if hasattr(eshe, "build_info"):
            return eshe.build_info()
        return "eshe_py build_info() not found"
    except Exception as e:
        return f"eshe_py build_info() error: {repr(e)}"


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
        si_list = [int(x) for x in list(si)]
        if len(si_list) != len(acc):
            raise RuntimeError(f"[Server][KEYCHK] inconsistent S_i length: {len(si_list)} vs {len(acc)}")
        acc = [((int(x) + int(y)) % q) for x, y in zip(acc, si_list)]
    return acc

# ESHE CKKS helpers (used for optional server-side decrypt in topk mode)
from encryption.ckks import ckksConfig, _get_eshe_keys_obj

# === [ADD] imports for auth check ===
import hashlib, struct

def _bytes_from_any(x):
    """
    server_new.py 里用于把 KDC 下发的 B 转成 bytes。
    KDC 里 B 可能是 bytes / bytearray / list[int] 三种之一。
    """
    if isinstance(x, bytes):
        return x
    if isinstance(x, bytearray):
        return bytes(x)
    if isinstance(x, list):
        return bytes(x)
    raise TypeError(f"Unexpected B type: {type(x)}")


def _h(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()


def _as_bytes_P(P) -> bytes:
    if isinstance(P, bytes):
        return P
    if isinstance(P, str):
        return P.encode("utf-8")
    if isinstance(P, int):
        return int(P).to_bytes(32, "big", signed=False)  # 定长 32B
    return str(P).encode("utf-8")


def _xor32(a: bytes, b: bytes) -> bytes:
    """XOR 两个 32 字节串。"""
    if len(a) != 32 or len(b) != 32:
        raise ValueError(f"_xor32 expects 32-byte inputs, got {len(a)},{len(b)}")
    return bytes(x ^ y for x, y in zip(a, b))


def _ser_P_to_bytes(P) -> bytes:
    """把 P（int/float/其他）序列化为稳定字节；用于哈希对齐。"""
    try:
        if isinstance(P, (int, np.integer)):
            return int(P).to_bytes(8, "big", signed=False)
        if isinstance(P, float):
            return struct.pack(">d", float(P))  # IEEE754 8B
        # 兜底：字符串化
        return str(P).encode("utf-8")
    except Exception:
        return str(P).encode("utf-8")


# === [FIX] KDC commitment auth verification (Ed25519) ===
# Root cause of your run being "stuck" and then dropping all clients:
# 1) Call site passes fallback_t / fallback_cid keyword args, but old _auth_verify_kdc_commitment
#    did NOT accept them -> TypeError -> all clients treated as bad -> dropped.
# 2) Old verify logic used 4-byte t/cid and VerifyKey; but KDC signs with 8-byte t/cid and Ed25519.
#    That mismatch makes verification always fail even if no TypeError.
#
# This block makes server-side verification byte-for-byte consistent with kdc.py/client_new.py:
#   msg = DS || t(8B) || cid(8B) || c16 || r16
# and keeps backward compatibility of field names.

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.exceptions import InvalidSignature

_KDC_COMMIT_DS = b"fedphe/commitment-v1"

def _u64_be(x) -> bytes:
    return int(x).to_bytes(8, "big", signed=False)

def _auth_verify_kdc_commitment(
    kdc_pk_hex: str,
    auth: dict,
    expected_c_hex: str = None,
    fallback_t: int = None,
    fallback_cid: int = None,
) -> bool:
    """
    Verify a KDC-signed commitment auth.
    auth should contain:
      - t, cid (or use fallback_t/fallback_cid)
      - c_hex (16B hex), r_hex (16B hex)
      - sig_ed25519_hex (or v_ed25519_hex / v_hex)

    Signed message format (must match kdc.py):
      DS || t(8B) || cid(8B) || c16 || r16
    """
    if not isinstance(auth, dict):
        return False

    try:
        # fill missing t/cid from fallbacks (server already knows current round & cid)
        t = auth.get("t")
        cid = auth.get("cid")
        if t is None:
            t = fallback_t
        if cid is None:
            cid = fallback_cid
        if t is None or cid is None:
            return False
        t = int(t)
        cid = int(cid)

        c_hex = auth.get("c_hex") or auth.get("c16_hex") or ""
        r_hex = auth.get("r_hex") or auth.get("r16_hex") or ""
        sig_hex = auth.get("sig_ed25519_hex") or auth.get("v_ed25519_hex") or auth.get("v_hex") or ""

        # [FIX] 增强鲁棒性：忽略大小写，并处理 None 的情况
        if expected_c_hex is not None and c_hex:
            if str(c_hex).lower() != str(expected_c_hex).lower():
                # 打印出不匹配的值便于调试，而不是直接返回 False 导致实验中断
                print(f"[Server][Auth] CID {cid} commitment mismatch: got {c_hex}, expect {expected_c_hex}")
                return False

        if not (kdc_pk_hex and c_hex and r_hex and sig_hex):
            return False

        c16 = bytes.fromhex(c_hex)[:16]
        r16 = bytes.fromhex(r_hex)[:16]
        sig = bytes.fromhex(sig_hex)
        pk = Ed25519PublicKey.from_public_bytes(bytes.fromhex(kdc_pk_hex))

        msg = _KDC_COMMIT_DS + _u64_be(t) + _u64_be(cid) + c16 + r16
        pk.verify(sig, msg)
        return True
    except InvalidSignature:
        return False
    except Exception:
        return False

def _auth_check_soft_xor(
    kdc_pk_hex: str,
    auth: dict,
    expected_c_hex: str = None,
    fallback_t: int = None,
    fallback_cid: int = None,
) -> bool:
    """
    Backward compatible wrapper for old call sites.
    """
    return _auth_verify_kdc_commitment(
        kdc_pk_hex=kdc_pk_hex,
        auth=auth,
        expected_c_hex=expected_c_hex,
        fallback_t=fallback_t,
        fallback_cid=fallback_cid,
    )



def _ct_to_int_list(ct):
    if ct is None:
        return None
    if isinstance(ct, int) and ct == 0:
        return 0
    if isinstance(ct, list):
        if len(ct) == 0:
            return ct
        if isinstance(ct[0], int):
            return ct
        return [int(x) for x in ct]
    if isinstance(ct, np.ndarray):
        ct = ct.tolist()
        if len(ct) == 0:
            return ct
        if isinstance(ct[0], int):
            return ct
        return [int(x) for x in ct]
    if isinstance(ct, (bytes, bytearray)):
        return list(ct)
    try:
        ct = list(ct)
        if len(ct) == 0:
            return ct
        if isinstance(ct[0], int):
            return ct
        return [int(x) for x in ct]
    except Exception:
        return ct


def _ct_head_summary(name, ct, head=8):
    if ct is None or (isinstance(ct, int) and ct == 0):
        return f"{name}: empty"
    arr = _ct_to_int_list(ct)
    if arr is None or (isinstance(arr, int) and arr == 0):
        return f"{name}: empty"
    return f"{name}: len={len(arr)}, head={[int(x) for x in arr[:head]]}"


def _resolve_q_mod(pp_like, pp_obj):
    """
    这里不能再用 pp.q。
    依据当前日志，eshe_py 绑定里的 pp.q 返回的是 64，
    这不是 HE 密文聚合时应使用的大模数 q，会把密文错误地做 mod 64。

    当前先统一按 q_bits 构造聚合模数，至少保证不会再把密文截断到 0~63。
    """
    if isinstance(pp_like, dict) and "q_bits" in pp_like:
        try:
            q_bits = int(pp_like["q_bits"])
            q_mod = (1 << q_bits)
            return q_mod, f"2^q_bits({q_bits})"
        except Exception as e:
            raise RuntimeError(f"_resolve_q_mod failed to parse q_bits from pp_like: {repr(e)}")

    raise RuntimeError(
        "_resolve_q_mod failed: pp_params missing q_bits, cannot determine aggregation modulus safely."
    )


def _eshe_debug_decode_one_ct(ct_raw, s_vec, kdc_ctx, batch_size, t_round, log_fn=None):
    """
    仅用于调试：
    用某个客户端自己的 s_i 在服务器端直接解一条单客户端 Ct，
    看看“单客户端密文本身”是否就是好的。

    额外支持：
    - 打印 HE_Dec / EP_DcdUnpk 的边界日志
    - 通过环境变量 FEDPHE_ESHE_DEBUG_SINGLE_CT_STAGE 控制只跑到哪一步
      * full    : HE_Dec + EP_DcdUnpk（默认）
      * he_only : 只跑 HE_Dec，不跑 EP_DcdUnpk
    """
    def _dbg(msg: str):
        if log_fn is not None:
            try:
                log_fn(msg)
                return
            except Exception:
                pass
        print(msg, flush=True)

    if eshe is None:
        raise RuntimeError("eshe_py not available")

    pp_like = kdc_ctx.get("pp") or kdc_ctx.get("pp_params")
    if pp_like is None:
        raise RuntimeError("kdc_ctx missing pp/pp_params for debug decode")

    cfg = ckksConfig()
    N = int(kdc_ctx.get("N") or 1)
    stage_mode = str(os.environ.get("FEDPHE_ESHE_DEBUG_SINGLE_CT_STAGE", "full")).strip().lower()

    _dbg(
        f"[Server][SingleCtDbg] enter t_round={int(t_round)} "
        f"batch_size={int(batch_size)} stage={stage_mode}"
    )

    pp = pp_like
    if isinstance(pp_like, dict):
        pp = eshe.HE_Setup(
            int(pp_like["n"]),
            int(pp_like["p_bits"]),
            int(pp_like["q_bits"]),
            int(pp_like["Bs"]),
            int(pp_like["Be"]),
        )

    try:
        E = eshe.EP_Setup(int(cfg.n), int(cfg.q0_bits), 0, 0, pp, N)
    except TypeError:
        E = eshe.EP_Setup(int(cfg.n), int(cfg.q0_bits), 0, 0, pp)

    a0_list = [int(x) for x in list(kdc_ctx.get("a0", []))]
    s_list = [int(x) for x in list(s_vec)]
    B_bytes = _bytes_from_any(kdc_ctx.get("B", b""))

    _dbg(
        f"[Server][SingleCtDbg] before Keys_from_parts "
        f"|a0|={len(a0_list)} |s_i|={len(s_list)} B_len={len(B_bytes)}"
    )

    # 关键保护：缺 a0 / B 时直接报错，不再继续把坏材料送进 HE_Dec
    if len(a0_list) == 0:
        raise RuntimeError(
            "[Server][SingleCtDbg] missing a0 in kdc_ctx; "
            "enc_tools['kdc'] was not populated with server_state['a0']"
        )

    if len(B_bytes) == 0:
        raise RuntimeError(
            "[Server][SingleCtDbg] missing B in kdc_ctx; "
            "enc_tools['kdc'] was not populated with server_state['B']"
        )

    if len(s_list) == 0:
        raise RuntimeError("[Server][SingleCtDbg] missing s_i for single-ct debug decode")

    K_dbg = eshe.Keys_from_parts(
        a0_list,
        s_list,
        bytes(B_bytes),
    )

    _dbg("[Server][SingleCtDbg] after Keys_from_parts")

    Ct = _ct_to_int_list(ct_raw)
    if Ct is None or (isinstance(Ct, int) and Ct == 0):
        _dbg("[Server][SingleCtDbg] Ct is empty, return zeros")
        return [0.0] * int(batch_size)

    _dbg(
        f"[Server][SingleCtDbg] before HE_Dec "
        f"ct_len={len(Ct)} t_round={int(t_round)}"
    )

    M_poly = eshe.HE_Dec(pp, Ct, int(t_round), K_dbg)

    M_poly_list = M_poly if isinstance(M_poly, list) else list(M_poly)

    _dbg(
        f"[Server][SingleCtDbg] after HE_Dec "
        f"M_poly_len={len(M_poly_list)} head={[int(x) for x in M_poly_list[:8]]}"
    )

    if stage_mode in ("he_only", "he-dec-only", "hedec-only"):
        _dbg("[Server][SingleCtDbg] skip EP_DcdUnpk because stage=he_only")
        return [0.0] * int(batch_size)

    n_val = int(getattr(E, "n", getattr(pp, "n", cfg.n)))
    h = max(1, n_val // 2)
    plain_size = int(batch_size)
    chunks = int(math.ceil(plain_size / float(h)))

    ppt = eshe.PackedPlaintext()
    ppt.m = M_poly_list
    ppt.T = int(getattr(E, "T", 1))
    ppt.chunks = int(chunks)
    ppt.slot_count_per_poly = int(h)

    _dbg(
        f"[Server][SingleCtDbg] before EP_DcdUnpk "
        f"T={int(ppt.T)} chunks={int(ppt.chunks)} slot_count_per_poly={int(ppt.slot_count_per_poly)}"
    )

    M_real_raw = eshe.EP_DcdUnpk(E, pp, ppt)

    _dbg(
        f"[Server][SingleCtDbg] after EP_DcdUnpk "
        f"raw_len={len(M_real_raw)} head={[float(x) for x in list(M_real_raw)[:8]]}"
    )

    if len(M_real_raw) > plain_size:
        M_real_raw = M_real_raw[:plain_size]

    ESHE_EP_SCALE = float(kdc_ctx.get("ep_scale", os.environ.get("ESHE_EP_SCALE", "128.0")))
    if ESHE_EP_SCALE <= 0:
        ESHE_EP_SCALE = 128.0

    M_real = [float(x) / ESHE_EP_SCALE for x in M_real_raw]

    if len(M_real) < plain_size:
        M_real = M_real + [0.0] * (plain_size - len(M_real))
    else:
        M_real = M_real[:plain_size]

    _dbg(
        f"[Server][SingleCtDbg] return decoded_len={len(M_real)} "
        f"decoded[:8]={[float(x) for x in M_real[:8]]}"
    )

    return M_real


def _poly_add_mod(acc, ct, q_mod):
    """逐元素 (acc + ct) mod q；acc 可能是 0/None（首次赋值）"""
    ct = _ct_to_int_list(ct)
    if ct is None or (isinstance(ct, int) and ct == 0):
        return acc

    q_mod = int(q_mod)
    use_pow2_mask = (q_mod > 0) and ((q_mod & (q_mod - 1)) == 0)
    q_mask = (q_mod - 1) if use_pow2_mask else None

    if acc in (0, None):
        # 拷贝一份，避免引用同一对象
        if use_pow2_mask:
            return [int(x) & q_mask for x in ct]
        return [int(x) % q_mod for x in ct]

    # 断言长度一致（R_q 里长度应当都是 n）
    if len(acc) != len(ct):
        raise ValueError(f"cipher length mismatch: {len(acc)} vs {len(ct)}")

    if use_pow2_mask:
        return [(int(x) + int(y)) & q_mask for x, y in zip(acc, ct)]

    return [(int(x) + int(y)) % q_mod for x, y in zip(acc, ct)]

def ckks_dec_eshe_plain(cipher_list, kdc_ctx, sum_masks, batch_size, t_round):
    """
    Server-side ESHE CKKS decryption for topk branch.

    方案一（统一轮密钥 S）
    ----------------------
    1) 每个被选中的客户端对每个 batch 都上传一条 ESHE 密文；batch 内部再做更细粒度稀疏。
    2) 因此每个 batch 的密文参与客户端集合恒等于本轮客户端集合，服务器统一使用整轮 S 解密即可。
    3) 不再为每个 batch 重建 s_batch，也不再依赖 Si_map / S_t 参与解密。
    """

    if eshe is None:
        raise RuntimeError("eshe_py not available; cannot ckks_dec_eshe_plain")
    if kdc_ctx is None:
        raise RuntimeError("ckks_dec_eshe_plain requires kdc_ctx")

    pp_like = kdc_ctx.get("pp") or kdc_ctx.get("pp_params")
    if pp_like is None:
        raise RuntimeError("kdc_ctx missing pp/pp_params")

    cfg = ckksConfig()
    N = int(kdc_ctx.get("N") or 1)

    # 统一 PublicParams
    pp = pp_like
    if isinstance(pp_like, dict):
        try:
            pp = eshe.HE_Setup(
                int(pp_like["n"]),
                int(pp_like["p_bits"]),
                int(pp_like["q_bits"]),
                int(pp_like["Bs"]),
                int(pp_like["Be"]),
            )
        except Exception as e:
            raise RuntimeError(f"failed to build ESHE PublicParams from pp_params: {e}")
        kdc_ctx["pp"] = pp

    # 统一 EP 参数
    E = kdc_ctx.get("_eshe_E", None)
    if E is None:
        try:
            E = eshe.EP_Setup(int(cfg.n), int(cfg.q0_bits), 0, 0, pp, N)
        except TypeError:
            E = eshe.EP_Setup(int(cfg.n), int(cfg.q0_bits), 0, 0, pp)
        kdc_ctx["_eshe_E"] = E

    a0_list = [int(x) for x in list(kdc_ctx.get("a0", []))]
    S_round = kdc_ctx.get("S", None)
    if S_round is None:
        raise RuntimeError("ckks_dec_eshe_plain: missing round aggregate secret S in kdc_ctx")
    S_round = [int(x) for x in list(S_round)]
    B_bytes = _bytes_from_any(kdc_ctx.get("B", b""))

    n_val = int(getattr(E, "n", getattr(pp, "n", cfg.n)))
    h = max(1, n_val // 2)
    plain_size = int(batch_size)
    chunks = int(math.ceil(plain_size / float(h)))

    def _ensure_int_list(Ct):
        if Ct is None:
            return None
        if isinstance(Ct, int) and Ct == 0:
            return 0
        if isinstance(Ct, list):
            if len(Ct) == 0:
                return Ct
            if isinstance(Ct[0], int):
                return Ct
            return [int(x) for x in Ct]
        if isinstance(Ct, np.ndarray):
            Ct = Ct.tolist()
            if len(Ct) == 0:
                return Ct
            if isinstance(Ct[0], int):
                return Ct
            return [int(x) for x in Ct]
        if isinstance(Ct, (bytes, bytearray)):
            return list(Ct)
        try:
            Ct = list(Ct)
            if len(Ct) == 0:
                return Ct
            if isinstance(Ct[0], int):
                return Ct
            return [int(x) for x in Ct]
        except Exception:
            return Ct

    def _strict_build_key(s_vec):
        if not hasattr(eshe, "Keys_from_parts"):
            raise RuntimeError("eshe_py does not expose Keys_from_parts; cannot safely rebuild ESHE Keys")

        try:
            return eshe.Keys_from_parts(
                [int(x) for x in a0_list],
                [int(x) for x in s_vec],
                bytes(B_bytes),
            )
        except Exception as e:
            raise RuntimeError(f"Keys_from_parts failed: {repr(e)}")

    ESHE_EP_SCALE = float(kdc_ctx.get("ep_scale", os.environ.get("ESHE_EP_SCALE", "128.0")))
    if ESHE_EP_SCALE <= 0:
        ESHE_EP_SCALE = 128.0

    plain_list = []
    debug_printed = False

    # Use per-batch contributor secrets when available. This is required when
    # participation privacy lets a selected client locally skip a round.
    K_dec_round = _strict_build_key(S_round)

    dec_key_mode = str(
        os.environ.get(
            "FEDPHE_ESHE_DEC_KEY_MODE",
            "auto",
        )
    ).strip().lower()

    if dec_key_mode not in (
        "round",
        "per_batch",
        "auto",
    ):
        raise RuntimeError(
            f"unsupported FEDPHE_ESHE_DEC_KEY_MODE="
            f"{dec_key_mode!r}; expected round/per_batch/auto"
        )

    pkg_mask_mode_runtime = str(
        os.environ.get(
            "FEDPHE_PKG_MASK_MODE",
            "",
        )
    ).strip().lower()

    # Local client-specific package masks cannot use the round-wide
    # aggregate secret. Their ciphertext contributor set varies by batch.
    if (
        pkg_mask_mode_runtime == "local"
        and dec_key_mode not in ("per_batch", "auto")
    ):
        raise RuntimeError(
            "Local Top-k ESHE requires "
            "FEDPHE_ESHE_DEC_KEY_MODE=per_batch or auto; "
            f"actual={dec_key_mode!r}"
        )

    s_sum_mask_list = kdc_ctx.get(
        "s_sum_mask",
        None,
    )

    pp_skip_clients_runtime = kdc_ctx.get("pp_skip_clients", [])
    try:
        has_pp_skip = len(pp_skip_clients_runtime) > 0
    except Exception:
        has_pp_skip = False

    if (
        dec_key_mode == "round"
        and has_pp_skip
        and isinstance(s_sum_mask_list, (list, tuple))
        and len(s_sum_mask_list) > 0
    ):
        print(
            f"[Server][ESHE][dec-key-mode][override] "
            f"t={int(t_round)} forced_round_ignored_due_to_pp_skip "
            f"skip_clients={list(pp_skip_clients_runtime)}; use auto",
            flush=True,
        )
        dec_key_mode = "auto"

    if (
        dec_key_mode == "per_batch"
        and not isinstance(
            s_sum_mask_list,
            (list, tuple),
        )
    ):
        raise RuntimeError(
            "per-batch ESHE decryption requested, "
            "but kdc_ctx['s_sum_mask'] is missing"
        )

    # Several packages may share the same contributor subset.
    # Cache reconstructed keys inside the current decryption call.
    per_batch_key_cache = {}
    dec_mode_logged = False

    for batch, Ct_raw in enumerate(cipher_list):
        if Ct_raw is None or (isinstance(Ct_raw, int) and Ct_raw == 0) or (float(sum_masks[batch]) == 0.0):
            plain_list.extend([0.0] * plain_size)
            continue

        Ct = _ensure_int_list(Ct_raw)
        if Ct is None or (isinstance(Ct, int) and Ct == 0):
            plain_list.extend([0.0] * plain_size)
            continue

        if bool(kdc_ctx.get("pkg_coord_embedded_weights", False)):
            denom = 1.0
        else:
            denom = float(sum_masks[batch])
            if denom == 0.0:
                denom = 1.0

        key_src = "S_round"
        K_dec = K_dec_round

        if dec_key_mode in ("per_batch", "auto"):
            s_batch = None

            if (
                isinstance(
                    s_sum_mask_list,
                    (list, tuple),
                )
                and batch < len(s_sum_mask_list)
            ):
                s_batch = s_sum_mask_list[batch]

            if s_batch is not None:
                s_batch_tuple = tuple(
                    int(x)
                    for x in list(s_batch)
                )

                if len(s_batch_tuple) == 0:
                    raise RuntimeError(
                        f"empty per-batch ESHE secret: "
                        f"batch={batch}, t={t_round}"
                    )

                K_dec = per_batch_key_cache.get(
                    s_batch_tuple
                )

                if K_dec is None:
                    K_dec = _strict_build_key(
                        s_batch_tuple
                    )
                    per_batch_key_cache[
                        s_batch_tuple
                    ] = K_dec

                key_src = f"s_sum_mask[{batch}]"

            elif dec_key_mode == "per_batch":
                raise RuntimeError(
                    f"active ESHE batch is missing "
                    f"its contributor secret sum: "
                    f"batch={batch}, t={t_round}"
                )

        if not dec_mode_logged:
            print(
                f"[Server][ESHE][dec-key-mode] "
                f"t={int(t_round)} "
                f"mode={dec_key_mode} "
                f"pkg_mask_mode={pkg_mask_mode_runtime} "
                f"first_active_batch={batch} "
                f"key_src={key_src} "
                f"s_sum_mask_len="
                f"{len(s_sum_mask_list) if isinstance(s_sum_mask_list, (list, tuple)) else 0}",
                flush=True,
            )
            dec_mode_logged = True

        M_poly = eshe.HE_Dec(
            pp,
            Ct,
            int(t_round),
            K_dec,
        )

        ppt = eshe.PackedPlaintext()
        ppt.m = M_poly if isinstance(M_poly, list) else list(M_poly)
        ppt.T = int(getattr(E, "T", 1))
        ppt.chunks = int(chunks)
        ppt.slot_count_per_poly = int(h)
        M_real_raw = eshe.EP_DcdUnpk(E, pp, ppt)

        M_real = [float(x) / float(ESHE_EP_SCALE) / float(denom) for x in list(M_real_raw)]
        if len(M_real) < plain_size:
            M_real.extend([0.0] * (plain_size - len(M_real)))
        else:
            M_real = M_real[:plain_size]

        # if int(kdc_ctx.get("ep_debug", 0)) != 0 and (not debug_printed):
        # try:
        # m_poly_dbg = M_poly if isinstance(M_poly, list) else list(M_poly)
        # print(
        # f"[UserCheck][ServerDecPoly] t={t_round} batch={batch} "
        # f"E.T={int(getattr(E, 'T', -1))} "
        # f"chunks={int(chunks)} "
        # f"slot_count_per_poly={int(h)} "
        # f"key_src={key_src} "
        # f"M_poly[:16]={m_poly_dbg[:16]}"
        # )
        # print(f"[Server][HE-DEC-POLY] t={t_round} batch={batch} M_poly[:8]={m_poly_dbg[:8]}")
        # print(f"[Compare][ServerDecPoly] t={t_round} batch={batch} M_poly[:16]={m_poly_dbg[:16]}")
        # print(
        # f"[Server][EP-DEC-RAW] t={t_round} batch={batch} "
        # f"M_real_raw[:8]={[float(x) for x in M_real_raw[:8]]} "
        # f"sum_mask={float(sum_masks[batch])}"
        # )
        # print(
        # f"[Server][EP-DEC-FINAL] t={t_round} batch={batch} "
        # f"ep_scale={float(ESHE_EP_SCALE):.4f} "
        # f"decoded_avg[:8]={[float(x) for x in M_real[:8]]}"
        # )
        # print(
        # f"[Compare][ServerDecFloat] t={t_round} batch={batch} "
        # f"decoded_avg[:16]={[float(x) for x in M_real[:16]]}"
        # )
        # print(
        # f"[SimpleCompare][ServerDec] t={t_round} batch={batch} "
        # f"decoded_avg[:8]={[float(x) for x in M_real[:8]]}"
        # )
        # debug_printed = True
        # except Exception:
        # pass

        plain_list.extend(M_real)

    return plain_list


# 切分索引 & 并行压缩
def chunks_idx(l, n):
    d, r = divmod(len(l), n)
    for i in range(n):
        si = (d + 1) * (i if i < r else r) + d * (0 if i < r else i - r)
        yield si, si + (d + 1 if i < r else d)


# 把一段“小整数数组”（每个元素占 num_bits）压成一个大整数：
# res <<= num_bits：左移空出位宽；
# res += element：把当前元素写在低位。
# 返回 (res, l)，其中 l 是该段长度，供上游合并时计算整体位移。
def _compress(flatten_array, num_bits):
    res = 0
    l = len(flatten_array)
    for element in flatten_array:
        res <<= num_bits
        res += element

    return res, l


# 多进程把数组切 10 份并行 _compress，最后按每段长度对应的位偏移拼回一个超大整数。
# flatten_array：可切片的一维“整数序列”（list/ndarray 等）。
# num_bits：每个元素占用的位数（比如 12 位、16 位）。
# res_bytes：大端（big-endian）字节序的压缩结果（bytes）。
# l：元素长度（len(flatten_array)），调用方可据此解压。
def compress_multi(flatten_array, num_bits):
    l = len(flatten_array)  # 取数组长度 l。后续用于切片、计算位数、求最终字节数。
    MAGIC_N_JOBS = 10  # 并行进程数量常量（“魔数”），固定开 10 个进程做分段压缩。
    pool_inputs = []  # 准备给多进程的参数列表。
    sizes = []  # 记录每个分段（切片）的长度，后面合并位串时要用到。
    pool = Pool(MAGIC_N_JOBS)  # 创建 multiprocessing.Pool，开启 10 个子进程。用多进程是因为要绕过 GIL，整型位移/加法在 Python 层可以并行分段做。

    for begin, end in chunks_idx(range(l),
                                 MAGIC_N_JOBS):  # chunks_idx(range(l), MAGIC_N_JOBS)：把区间 [0, l) 尽量均匀切成 10 段，逐段返回 (begin, end) 索引。
        sizes.append(end - begin)  # 记录当前这段的元素个数，后面合并位串时需要知道各段长度来计算位偏移。

        pool_inputs.append([flatten_array[begin:end],
                            num_bits])  # 取原数组在这段上的切片 flatten_array[begin:end]，连同每个元素占的位数 num_bits，一起组成该段的任务参数，放进 pool_inputs，准备给并行进程去处理。

    pool_outputs = pool.starmap(_compress,
                                pool_inputs)  # 用进程池把 pool_inputs 里的参数逐个传给 _compress(子数组, num_bits)，并行执行。starmap 会按顺序把列表里的每个 [子数组, num_bits] 拆开当作两个实参去调用 _compress。
    pool.close()
    pool.join()

    res = 0  # 初始化全局位串的大整数为 0，下面要把每段拼接到 res 里。

    for idx, output in enumerate(pool_outputs):
        # 当前段之后所有段的元素数列表；np.sum(...) 求出它们的总元素数；乘以 num_bits 得到“当前段需要左移多少位”。
        # 直觉：把“前面的段”放在高位，“后面的段”放在低位；要让当前段的位空出给后面的段，因此左移“后面总位数”。
        # << ...：把当前段的大整数左移到正确的“位区间”。
        # res += ...：累加到全局大整数 res 上。
        res += output[0] << (int(np.sum(sizes[idx + 1:])) * num_bits)

    num_bytes = (num_bits * l - 1) // 8 + 1  # 向上取整除以 8
    res = res.to_bytes(num_bytes, 'big')  # 把 Python 大整数 res 转成 字节串。
    return res, l


# 设备选择
def device_init(args):
    use_cuda = args.cuda and torch.cuda.is_available()
    use_mps = args.mps and torch.backends.mps.is_available()

    if use_cuda:
        try:
            cuda_count = int(torch.cuda.device_count())
        except Exception:
            cuda_count = 0

        if cuda_count <= 0:
            server_device = torch.device("cpu")
            teacher_device = server_device
        else:
            server_gpu_id = int(getattr(args, "server_gpu_id", 0))
            teacher_gpu_id = int(getattr(args, "teacher_gpu_id", server_gpu_id))

            # 防止设备号越界
            server_gpu_id = max(0, min(server_gpu_id, cuda_count - 1))
            teacher_gpu_id = max(0, min(teacher_gpu_id, cuda_count - 1))

            server_device = torch.device(f"cuda:{server_gpu_id}")
            teacher_device = torch.device(f"cuda:{teacher_gpu_id}")

            try:
                torch.cuda.set_device(server_gpu_id)
            except Exception:
                pass

    elif use_mps:
        server_device = torch.device("mps")
        teacher_device = server_device
    else:
        server_device = torch.device("cpu")
        teacher_device = server_device

    return server_device, teacher_device


# 并发接收：更新/精度
def recv_msg(idx, pipe, lock, recv_list, rec, participation_list, recv_meta=None, timeout_s=600):
    recv_list[idx] = 1
    try:
        if pipe.poll(timeout_s):
            msg = pipe.recv()
            participation_list[idx] += 1
            rec[idx] = msg
            if recv_meta is not None:
                try:
                    upload_bytes = len(pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL))
                except Exception:
                    upload_bytes = -1
                recv_meta[idx] = {
                    "recv_ts": float(time.time()),
                    "client_idx": int(idx),
                    "upload_bytes": int(upload_bytes),
                    "message_type": "pp_skip" if _is_pp_skip_msg(msg) else "update",
                }
        else:
            rec[idx] = {"error": "Timeout", "client_idx": idx, "detail": f"no message within {timeout_s}s"}
    except EOFError:
        rec[idx] = {"error": "EOFError", "client_idx": idx, "detail": "client process died or pipe closed"}
    except Exception as e:
        rec[idx] = {"error": type(e).__name__, "client_idx": idx, "detail": repr(e)}
    finally:
        recv_list[idx] = 0
    return


def recv_pp_intent(idx, pipe, recv_list, rec, recv_meta=None, timeout_s=600):
    recv_list[idx] = 1
    try:
        if pipe.poll(timeout_s):
            msg = pipe.recv()
            rec[idx] = msg
            if recv_meta is not None:
                try:
                    upload_bytes = len(pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL))
                except Exception:
                    upload_bytes = -1
                recv_meta[idx] = {
                    "recv_ts": float(time.time()),
                    "client_idx": int(idx),
                    "upload_bytes": int(upload_bytes),
                    "message_type": "pp_intent" if _is_pp_intent_msg(msg) else "unknown",
                }
        else:
            rec[idx] = {"error": "Timeout", "client_idx": idx, "detail": f"no PP intent within {timeout_s}s"}
    except EOFError:
        rec[idx] = {"error": "EOFError", "client_idx": idx, "detail": "client process died or pipe closed"}
    except Exception as e:
        rec[idx] = {"error": type(e).__name__, "client_idx": idx, "detail": repr(e)}
    finally:
        recv_list[idx] = 0
    return


def recv_acc(idx, pipe, recv_acc_list, acc_rec, timeout_s=600):
    """
    Receive one client's (acc, loss) report with a timeout.
    In HE/encrypted mode, decrypt+test can easily exceed 30s, so keep this large.
    """
    recv_acc_list[idx] = 1
    try:
        if pipe.poll(timeout_s):
            acc_rec[str(idx)] = pipe.recv()
        else:
            acc_rec[str(idx)] = {"error": "Timeout", "detail": f"Timeout no acc within {timeout_s}s"}
    except EOFError:
        acc_rec[str(idx)] = {"error": "EOFError", "detail": "pipe closed before sending acc"}
    except Exception as e:
        acc_rec[str(idx)] = {"error": type(e).__name__, "detail": repr(e)}
    finally:
        recv_acc_list[idx] = 0
    return


def recv_round_time(idx, pipe, recv_time_list, time_rec, timeout_s=600):
    """
    Receive one client's round-timing ack.
    The client sends this message immediately after it has loaded the plaintext
    global model and reset the optimizer, i.e. before local evaluation / selection.
    """
    recv_time_list[idx] = 1
    try:
        if pipe.poll(timeout_s):
            time_rec[str(idx)] = pipe.recv()
        else:
            time_rec[str(idx)] = {"error": "Timeout", "detail": f"Timeout no round_time within {timeout_s}s"}
    except EOFError:
        time_rec[str(idx)] = {"error": "EOFError", "detail": "pipe closed before sending round_time"}
    except Exception as e:
        time_rec[str(idx)] = {"error": type(e).__name__, "detail": repr(e)}
    finally:
        recv_time_list[idx] = 0
    return


# 评测（备用版本）
def test_epoch1(model, device, data_loaders):
    model.to(device)
    model.eval()
    correct = 0
    total_data = 0
    test_loss = 0
    with torch.no_grad():
        for data_loader in data_loaders:
            for data, target in data_loader:
                output = model(data.to(device))
                # test_loss += F.nll_loss(output, target.to(device), reduction='sum').item() # sum up batch loss
                test_loss += torch.nn.CrossEntropyLoss()(output, target.to(device))
                pred = output.max(1)[1]  # get the index of the max log-probability
                correct += pred.eq(target.to(device)).sum().item()
            total_data += len(data_loader.dataset)
    test_loss /= total_data
    # print("loss",test_loss)
    # print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
    #     test_loss, correct, len(data_loader.dataset),
    #     100. * correct / len(data_loader.dataset)))
    client_acc = correct / total_data
    # print(test_loss.item())
    # print(client_acc)
    test_loss = float(test_loss)
    return client_acc, test_loss


# ==== server_side_kdc_io.py ====
import queue
from utils.util import logging


# [PATCH] 支持 t_map 透传给 KDC
def kdc_start_round_from_file(args, kwargs_IPC, server_state, t_map=None):
    kdc_server_q = kwargs_IPC["kdc_server_q"]
    kdc_server_resp_q = kwargs_IPC["kdc_server_resp_q"]

    req = {"op": "start_round_from_file"}
    if t_map:
        # 统一成 int 键值
        req["t_map"] = {int(k): int(v) for k, v in t_map.items()}
    kdc_server_q.put(req)

    got_bundle = False
    got_ack = False
    got_commit = False

    while not (got_bundle and got_ack and got_commit):

        try:
            msg = kdc_server_resp_q.get(timeout=5.0)
        except queue.Empty:
            logging("[Server] waiting KDC response ...")
            continue

        mtype = msg.get("type")
        if mtype == "server_bundle":
            bundle = msg["bundle"]
            server_state["a0"] = bundle["a0"]
            server_state["S"] = bundle["S"]
            server_state["B"] = bundle["B"]

            # [PATCH] ESHE(topk) per-batch decryption support:
            # KDC may also provide current-round participant list and each participant's s_i
            # so server can build s_sum_batch according to each client's topk mask.
            if "S_t" in bundle:
                server_state["S_t"] = list(bundle.get("S_t") or [])
            if "Si_map" in bundle:
                server_state["Si_map"] = bundle.get("Si_map") or {}

            # [PATCH] N: number of clients for EP_Setup padding (must match client-side)
            server_state["N"] = int(bundle.get("N", getattr(args, "n_clients", 1)))

            ppp = bundle["pp_params"]
            server_state["pp_params"] = ppp
            server_state["pp"] = eshe.HE_Setup(
                int(ppp["n"]), int(ppp["p_bits"]), int(ppp["q_bits"]), int(ppp["Bs"]), int(ppp["Be"])
            )

            got_bundle = True

            # logging("[Server] got server_bundle from KDC")
            # logging(f"[Server][KEYDBG] {_poly_debug_summary('a0', server_state['a0'])}")
            # logging(f"[Server][KEYDBG] {_poly_debug_summary('S', server_state['S'])}")
            # logging(f"[Server][KEYDBG] {_bytes_debug_summary('B', server_state['B'])}")

            # _si_map = server_state.get("Si_map", {}) or {}
            # for _cid in sorted(map(int, server_state.get("S_t", []) or [])):
            # _si = _si_map.get(_cid, _si_map.get(str(_cid)))
            # if _si is not None:
            # logging(f"[Server][KEYDBG] cid={_cid} {_poly_debug_summary('S_i', _si)}")

            # q_mod_dbg = 1 << int(server_state["pp_params"]["q_bits"])
            # S_from_si_dbg = _sum_si_map_mod_q(_si_map, q_mod_dbg)
            # logging(f"[Server][KEYCHK] {_poly_debug_summary('sum_S_i_mod_q', S_from_si_dbg)}")
            # logging(
            # f"[Server][KEYCHK] hash(sum(S_i) mod q)={_poly_sha256_hex(S_from_si_dbg)[:16]} "
            # f"hash(S)={_poly_sha256_hex(server_state['S'])[:16]} "
            # f"equal={S_from_si_dbg == [int(x) for x in list(server_state['S'])]}"
            # )


        elif mtype == "commitments_announce":

            server_state["ci_map"] = msg["ci_map"]

            server_state["kdc_pk_hex"] = msg["pk_kdc_hex"]

            server_state["sig_alg"] = msg.get("sig_alg", "Ed25519")

            # [PATCH] KDC 回告“本轮实际使用的每客户端 t”

            if "t_map" in msg:
                server_state["t_map_used"] = msg["t_map"]

            # logging(f"[Server] commitments announced for t_map={server_state.get('t_map_used', '-')}")

            got_commit = True


        elif mtype == "ack" and msg.get("for") == "start_round_from_file":

            got_ack = True

            # logging("[Server] got ack for start_round_from_file")


        elif mtype == "error":

            raise RuntimeError(f"[Server] KDC error: {msg.get('msg')}")

        else:

            logging(f"[Server] KDC resp ignored: {mtype}")

    return True



# 密文体积估计
def cipher_size(cipher):
    ciphertext_size = 0
    for batch_cipher in cipher:  # 遍历 cipher 容器中的每个元素。循环体里对每个 batch_cipher 做大小估计。
        compressed_ciphertext_bytes = pickle.dumps(batch_cipher)  # 使用 Python 的 pickle 把 batch_cipher 序列化为字节串。
        ciphertext_size += len(compressed_ciphertext_bytes)  # 取序列化后字节串的长度并累加到总和中。
    return ciphertext_size  # 返回所有元素经 pickle 序列化后的总字节数。


# 客户端选择（LSH/聚类）
# mat：每个客户端上传的“扰动草图/签名”（例如局部梯度的 LSH sketch）。
# 调 lsh.clusters_selection_L2：根据L2 距离做聚类/代表性采样，返回：
#   client_idxs：被选中的客户端索引列表（下一轮训练参与者）；
#   rep_num：每个被选中客户端的“代表次数”（用于重复计入其更新，好比对相似集群做代表性放大）。
# train_weights/weights_clusters：用于加权或聚类过程的权重（通常相同）。
def client_selection(mat, num_clients, train_weights, weights_clusters, gamma=1.0, priority_scores=None, min_k=1):
    client_idxs, rep_num = lsh.clusters_selection_L2(
        np.array(mat),
        num_clients,
        train_weights,
        weights_clusters,
        gamma=gamma,
        priority_scores=priority_scores,
        min_k=min_k,
    )
    return client_idxs, rep_num


def _build_selection_priority_scores(server_state, candidate_ids, alpha, default_rank):
    hist_avg = server_state.get("selection_hist_avg", {}) or {}
    current_rank = server_state.get("selection_current_rank", {}) or {}
    alpha = float(alpha)

    scores = []
    for cid in candidate_ids:
        cid = int(cid)
        hist_v = float(hist_avg.get(cid, hist_avg.get(str(cid), default_rank)))
        curr_v = float(current_rank.get(cid, current_rank.get(str(cid), hist_v)))
        denom = alpha * hist_v + (1.0 - alpha) * curr_v
        if denom <= 0:
            denom = 1.0
        scores.append(1.0 / denom)
    return scores

# 核心：权重聚合 aggregatie_weights(...)
# 这个函数把所有到达的客户端更新聚合为一个“全局结果”，既支持明文加权求和，也支持同态加密/稀疏两类。
# total_sum：明文聚合时的参数总长度.
# id_list：未使用（参数残留）。
# rep_num：LSH 选端后代表数（对被选中客户端的“重复计数”）。
def aggregatie_weights(rec, recv_list, weights_client, total_sum, batch_num, id_list, args, enc_tools={}, rep_num=[]):
    weights = 0  # 记录本轮参与聚合的总权重；发送给客户端用于归一化。
    if args.enc:
        ciphertext_size = 0
        global_cipher = [0] * batch_num  # 密文聚合的累积容器（每批一个槽，初始为 0 表示空）。
        if args.isSpars == 'topk':
            sum_mask = [0] * batch_num  # Top-k 稀疏：维护 sum_mask，统计每一批被多少权重“覆盖”，方便之后做分母除法。
            s_sum_mask = [None] * batch_num  # 每个 batch 对应一个聚合密钥 s_batch = Σ s_i
            batch_client_ids = [[] for _ in range(batch_num)]  # 记录每个 batch 实际有哪些 client 参与
    else:
        agg_res = np.zeros(total_sum)  # 明文：初始化一个长度为 total_sum 的 0 向量，逐客户端加权相加。
    # 遍历每个收到的客户端更新
    # [PATCH-V2] 在客户端选择 (isSelection) 场景下，rec 里可能混入上一轮残留消息。
    # 这里使用 KDC 下发的 S_t（本轮被选中的客户端集合）做强制过滤，
    # 防止未选中客户端/旧轮消息进入聚合与解密路径。
    server_pkg_stats = {
        "clients": 0,
        "mask_sum": 0,
        "valid_cipher_pkgs": 0,
        "cipher_zero_pkgs": 0,
        "skipped_by_mask": 0,
    }
    pp_client_level_full_adapter = (
        bool(getattr(args, "pp_privacy", False))
        and bool(getattr(args, "pp_full_adapter_upload", False))
    )
    _S_t = None
    try:
        _S_t = (
            enc_tools.get('kdc', {}).get('S_t', None)
            if args.enc and not pp_client_level_full_adapter
            else None
        )
    except Exception:
        _S_t = None
    _S_t_set = set(map(int, _S_t)) if isinstance(_S_t, (list, tuple)) and len(_S_t) > 0 else None
    for idx, value in enumerate(rec.values()):  # 按收到的消息顺序遍历。每个 value 的约定格式：
        # rec 中可能混入来自 recv_thread 的错误字典：{'error': '...'}。此时直接跳过，避免 KeyError/刷屏。
        if isinstance(value, dict) and "error" in value:
            print(f"[Server][warn] client message recv failed: {value.get('error')}")
            continue
        # 兼容防御：异常格式直接跳过
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            print(f"[Server][warn] unexpected client message type: {type(value)}")
            continue

        c_id = value[0]  # value[0] 是客户端 id；

        # [PATCH-V2] 只聚合本轮被选中的客户端（S_t）。
        # 若 rec 里残留旧轮消息或未选中客户端误发消息，这里直接跳过。
        if _S_t_set is not None:
            try:
                if int(c_id) not in _S_t_set:
                    continue
            except Exception:
                continue
        if args.enc:  # 其余位置随 enc/algorithm/isSpars 不同而不同（见各分支）。
            if recv_list[c_id] != 0:
                continue
            if args.algorithm == 'ckks':
                ckks_file = os.path.join(args.data_dir, 'context_params')
                with open(ckks_file, "rb") as f:
                    params = f.read()
                ckks_ctx = ts.context_from(params)  # 读取 CKKS context（含公钥/参数），用 TenSEAL 还原上下文。
                frac = ts.ckks_vector(ckks_ctx, [weights_client[c_id]])  # frac：把客户端权重封成 CKKS 向量 [w_i]，用于数乘其密文批。
                # CKKS + Top-k 稀疏：
                if args.isSpars == 'topk':  # 进入 Top-k 稀疏上传 分支。当前方案一里，每个 batch 都上传一条 ESHE 密文，真正稀疏发生在 batch 内部槽位。
                    # === ESHE 路径：逐批密文聚合 ===
                    # 关键修复：
                    #   不再在 Python 侧手写 mod-q 相加，而是直接调用库里的 HE_Eval。
                    #   这样聚合口径与 ESHE C++ 实现完全一致，避免 q_mod 猜测错误导致聚合密文被污染。
                    pp = enc_tools.get("kdc", {}).get("pp")
                    if pp is None:
                        raise RuntimeError(
                            "ESHE 聚合需要 pp：请在调用 aggregatie_weights 前设置 enc_tools['kdc']['pp']=<KDC 下发的 pp>")

                    kdc_ctx_dbg = enc_tools.get("kdc", {})

                    agg_dbg = enc_tools.setdefault(
                        "_eshe_agg_dbg",
                        {"printed_q": False, "printed_single": False, "printed_add": False}
                    )

                    eshe_debug_single_ct = bool(int(getattr(
                        args,
                        "eshe_debug_single_ct",
                        os.environ.get("FEDPHE_ESHE_DEBUG_SINGLE_CT", "0")
                    )))

                    mask = value[1]  # 长度 = batch_num 的 0/1 掩码
                    cipher = value[2]  # 只包含被选中 batches 的 ESHE 密文列表；兼容旧 full-aligned 格式

                    try:
                        mask = [1 if int(x) != 0 else 0 for x in list(mask)[:batch_num]]
                    except Exception:
                        mask = []
                    if len(mask) < batch_num:
                        mask.extend([0] * (batch_num - len(mask)))

                    server_pkg_stats["clients"] += 1
                    server_pkg_stats["mask_sum"] += int(sum(mask))
                    server_pkg_stats["skipped_by_mask"] += int(batch_num - sum(mask))

                    if args.cipher_count:
                        ciphertext_size += cipher_size(cipher)

                    if len(cipher) == batch_num:
                        # 兼容 full-aligned 格式
                        for batch in range(batch_num):
                            if not mask[batch]:
                                continue

                            Ct = _ct_to_int_list(cipher[batch])
                            if Ct is None or (isinstance(Ct, int) and Ct == 0):
                                server_pkg_stats["cipher_zero_pkgs"] += 1
                                continue

                            if global_cipher[batch] in (0, None):
                                global_cipher[batch] = Ct
                            else:
                                global_cipher[batch] = eshe.HE_Eval(pp, [global_cipher[batch], Ct])

                            server_pkg_stats["valid_cipher_pkgs"] += 1
                            sum_mask[batch] += weights_client[c_id]
                            batch_client_ids[batch].append(int(c_id))
                    else:
                        # 标准 batch-mask 格式：cipher 只存 True 批
                        true_batches = [b for b, m in enumerate(mask) if m]
                        if len(cipher) != len(true_batches):
                            raise RuntimeError(
                                f"ESHE(topk) mask/cipher length mismatch for cid={c_id}: "
                                f"len(cipher)={len(cipher)}, true_batches={len(true_batches)}, "
                                f"mask_sum={int(sum(mask))}, batch_num={len(mask)}. "
                                f"This usually means client-side ckks_enc returned an empty or incomplete cipher_list."
                            )

                        for k, batch in enumerate(true_batches):
                            Ct = _ct_to_int_list(cipher[k])
                            if Ct is None or (isinstance(Ct, int) and Ct == 0):
                                server_pkg_stats["cipher_zero_pkgs"] += 1
                                continue

                            if global_cipher[batch] in (0, None):
                                global_cipher[batch] = Ct
                            else:
                                global_cipher[batch] = eshe.HE_Eval(pp, [global_cipher[batch], Ct])

                            server_pkg_stats["valid_cipher_pkgs"] += 1
                            sum_mask[batch] += weights_client[c_id]
                            batch_client_ids[batch].append(int(c_id))
                elif args.isSpars == 'randk' or args.isSpars == 'full':
                    cipher = value[1]
                    if args.cipher_count:
                        ciphertext_size += cipher_size(cipher)
                    for batch in range(len(cipher)):
                        add_cipher_batch = ts.CKKSVector.load(ckks_ctx, cipher[batch]) * frac
                        if global_cipher[batch]:
                            global_cipher_batch = ts.CKKSVector.load(ckks_ctx, global_cipher[batch])
                            add_cipher_batch += global_cipher_batch
                        global_cipher[batch] = add_cipher_batch.serialize()
                    weights += weights_client[c_id]
            elif args.algorithm == 'paillier':
                mod = enc_tools['mod']
                num_bits_per_batch = enc_tools['num_bits_per_batch']
                if args.isSpars == 'topk':
                    mask = value[1]
                    cipher = value[2]
                    if args.cipher_count:
                        compressed_ciphertext = compress_multi(np.array(cipher).flatten().astype(object),
                                                               num_bits_per_batch)
                        ciphertext_size += cipher_size(compressed_ciphertext)
                    for batch in range(batch_num):
                        res = 0
                        if mask[batch]:
                            cnt = 0
                            for i in range(batch):
                                if mask[i]:
                                    cnt += 1
                            res = cipher[cnt]
                            sum_mask[batch] += weights_client[c_id]
                            for i in range(rep_num[idx] - 1):
                                res = (res * cipher[cnt]) % mod
                            if global_cipher[batch]:
                                global_cipher_batch = global_cipher[batch]
                                global_cipher[batch] = (global_cipher_batch * res) % mod
                            else:
                                global_cipher[batch] = res
                else:
                    cipher = value[1]
                    add_count += 1
                    # if args.algorithm == 'paillier' and add_count == 3:
                    #     global_cipher1 = global_cipher
                    #     global_cipher = global_cipher2
                    if args.cipher_count:
                        compressed_ciphertext = compress_multi(np.array(cipher).flatten().astype(object),
                                                               num_bits_per_batch)
                        ciphertext_size += cipher_size(compressed_ciphertext)

                    # test code
                    '''
                    cls_paillier = enc_tools['cls_paillier']
                    total_params = enc_tools['total_params']
                    global_weights = paillier_dec(cipher,cls_paillier,total_params,args)
                    print("server: id :",c_id,"global_weights[0]:",global_weights[0])
                    '''
                    for batch in range(len(cipher)):
                        add_cipher_batch = cipher[batch]
                        for i in range(rep_num[idx] - 1):
                            add_cipher_batch = (add_cipher_batch * cipher[batch]) % mod
                        if global_cipher[batch]:
                            add_cipher_batch = (add_cipher_batch * global_cipher[batch]) % mod
                        global_cipher[batch] = add_cipher_batch
                    weights += weights_client[c_id]
            elif args.algorithm == 'bfv':
                bfv_file = os.path.join(args.data_dir, 'bfv_ctx')
                with open(bfv_file, "rb") as f:
                    params = f.read()
                bfv_ctx = ts.context_from(params)
                sk = bfv_ctx.secret_key()
                if args.isSpars == 'topk':
                    mask = value[1]
                    cipher = value[2]
                    # tmp_list = bfv_dec(cipher,bfv_ctx,sk,args.isBatch,args.quan_bits,args.n_clients,batch_size = args.enc_batch_size)
                    # print("id:",c_id,tmp_list[0],mask)
                    if args.cipher_count:
                        ciphertext_size += cipher_size(cipher)
                    for batch in range(batch_num):
                        res = 0

                        if mask[batch]:
                            cnt = 0
                            for i in range(batch):
                                if mask[i]:
                                    cnt += 1
                            res = ts.BFVVector.load(bfv_ctx, cipher[cnt])
                            sum_mask[batch] += weights_client[c_id]

                            if global_cipher[batch]:
                                res += ts.BFVVector.load(bfv_ctx, global_cipher[batch])
                            global_cipher[batch] = res.serialize()

                else:
                    cipher = value[1]
                    # sk = bfv_ctx.secret_key()
                    # tmp_plain = bfv_dec(cipher,bfv_ctx,sk,args.isBatch,args.quan_bits,args.n_clients,batch_size = args.enc_batch_size)
                    # print("server dec id:",c_id,tmp_plain[0])
                    if args.cipher_count:
                        ciphertext_size += cipher_size(cipher)
                    for batch in range(len(cipher)):
                        add_cipher_batch = ts.BFVVector.load(bfv_ctx, cipher[batch])
                        if global_cipher[batch]:
                            global_cipher_batch = ts.BFVVector.load(bfv_ctx, global_cipher[batch])
                            add_cipher_batch += global_cipher_batch
                        global_cipher[batch] = add_cipher_batch.serialize()
                    weights += weights_client[c_id]
            else:
                raise ValueError("invalid enc algorithm", args.algorithm)
        else:
            value = value[1]
            if recv_list[c_id] == 0:
                add_params = np.array(value) * weights_client[c_id]
                weights += weights_client[c_id]
                agg_res += add_params
    if args.enc:
        if args.isSpars == 'topk':
            # 为每个 batch 计算 s_sum_mask[batch] = Σ_{cid in batch_client_ids[batch]} s_i
            try:
                enc_tools.setdefault('kdc', {})
                si_map = enc_tools['kdc'].get('Si_map', {}) or {}
                q_mod = 1 << int((enc_tools['kdc'].get('pp_params', {}) or {}).get('q_bits', 478))

                for batch, cid_list in enumerate(batch_client_ids):
                    if len(cid_list) == 0:
                        s_sum_mask[batch] = None
                        continue

                    s_acc = None
                    for cid in cid_list:
                        si = si_map.get(int(cid), si_map.get(str(int(cid))))
                        if si is None:
                            continue

                        si = [(int(x) % q_mod) for x in list(si)]
                        if s_acc is None:
                            s_acc = si
                        else:
                            s_acc = [((int(a) + int(b)) % q_mod) for a, b in zip(s_acc, si)]

                    s_sum_mask[batch] = s_acc

                enc_tools['kdc']['s_sum_mask'] = s_sum_mask
                enc_tools['kdc']['pkg_coord_embedded_weights'] = bool(
                    getattr(args, "kgc_pkg_coord", False)
                )
            except Exception:
                pass

            if args.algorithm == 'ckks':
                active_batches = int(sum(1 for x in sum_mask if float(x) > 0.0))
                logging(
                    f"[Server][pkg-mask] clients={int(server_pkg_stats.get('clients', 0))} "
                    f"mask_sum={int(server_pkg_stats.get('mask_sum', 0))} "
                    f"valid_cipher_pkgs={int(server_pkg_stats.get('valid_cipher_pkgs', 0))} "
                    f"cipher_zero_pkgs={int(server_pkg_stats.get('cipher_zero_pkgs', 0))} "
                    f"skipped_by_mask={int(server_pkg_stats.get('skipped_by_mask', 0))} "
                    f"active_batches={active_batches}/{int(batch_num)}",
                    args,
                )

            if args.cipher_count:
                logging('server receive: ciphertext size:{} bytes'.format(ciphertext_size), args)
                return sum_mask, ciphertext_size, global_cipher
            else:
                return sum_mask, global_cipher
        else:
            if args.cipher_count:
                logging('server receive: ciphertext size:{} bytes'.format(ciphertext_size), args)
                return weights, ciphertext_size, global_cipher
            else:
                return weights, global_cipher
    else:
        agg_res = agg_res.tolist()
        return weights, agg_res


# 9）主流程：server_process(...)
# total_sum：明文聚合时的参数总长度.
def server_process(args, kwargs_IPC, total_sum, batch_num, train_weights, test_weights, server_test_sets, server_public_sets, kwargs):
    # 关键修复：
    # 在 ESHE delta 模式下，server_student 必须和所有 client 从同一份初始模型出发。
    # 否则客户端上传的是“相对 client_prev_global 的 delta”，
    # server 却会把这个 delta 加到“另一份随机初始化的 server_base”上，
    # 聚合恢复出来的全局参数会从第 0 轮开始就错位。
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass

    n_clients = args.n_clients
    rec = {}
    acc_rec = {}

    try:
        logging(f"[Server] eshe_py build: {_safe_eshe_build_info()}", args)
    except Exception:
        pass
    n_epochs = args.epochs
    queues = kwargs_IPC['queues']  # queues：服务端→客户端的聚合结果队列（每客户端一个）。
    acc_queue = kwargs_IPC['acc_queue']
    ipc_event = kwargs_IPC['e']
    lock = kwargs_IPC['lock']
    recv_list = [0 for i in range(n_clients)]  # recv_list/recv_acc_list/recv_time_list：三个接收状态数组；
    recv_acc_list = [0 for i in range(n_clients)]
    recv_time_list = [0 for i in range(n_clients)]
    pipe = kwargs_IPC['client_pipes']  # client_pipes：客户端→服务端的更新上传管道；
    pipes = kwargs_IPC['send_pipes']  # send_pipes：客户端→服务端的精度回传管道；
    send_pipes = [pipes[idx][1] for idx in range(n_clients)]  # server_pipes/send_pipes：抽取每个管道的“服务端口”；
    server_pipes = [pipe[idx][1] for idx in range(n_clients)]
    flag = kwargs_IPC['flag']  # flag：共享布尔，训练结束时置 True；
    e_server = kwargs_IPC['e_server']  # e:事件，通知“聚合完成可读”；e_server：事件，通知“选端完成”；
    if args.enc and args.algorithm == 'paillier':
        enc_tools = kwargs_IPC['enc_tools']  # enc_tools：Paillier 的模数/位宽等；
    else:
        enc_tools = {}
    client_selected = list(range(n_clients))
    new_weights = [float(train_weights[i]) for i in client_selected]
    rep_num = [1] * args.n_clients  # rep_num：默认每个客户端代表数=1；
    select_flag = False
    hash_queue = kwargs_IPC['hash_queue']  # hash_queue：收集每个客户端的 LSH 草图（用于下一轮选端）。

    participation_list = [0 for _ in range(n_clients)]  # 长度为 n_clients 的整数列表，初值全是 0。
    # 记录每个客户端被服务端接收到更新的次数（参与轮数）。recv_msg(...) 里每收到一次该客户端消息就 +1，训练结束会打印出来。
    accuracy_list = []  # 空列表。按轮（epoch）记录全局/加权平均的准确率。
    loss_list = []  # 空列表。按轮记录全局/加权平均的损失。
    total_ciphertext_size = 0  # 整型累计量，从 0 开始。累计整场训练期间（所有轮、所有客户端）的密文上行体积估算（字节数）。
    # 聚合时如果开启 args.cipher_count，会把本轮测得的字节数累加到这里，结尾统一打印。
    cipher_size_list = []  # 空列表。按轮记录本轮的密文体积估算值（字节）。每轮聚合后如果统计通信量，就 append(本轮字节数)；便于画曲线或对比不同轮的通信负载。
    id_list = [range(n_clients)]  # 列表里包了一个 range(n_clients) 对象（注意是列表套 range）。
    weights_client = [weight for weight in train_weights]
    # 关键修复：
    # 选端后，客户端上传时使用的是 selected 文件里下发的 self_weight（cluster/代表权重）；
    # 服务端聚合与解密分母必须使用同一份权重，否则会出现“客户端按 cluster weight 放大，
    # 服务端却按原始 client weight 去平均”的失配，导致某一轮全局更新被放大写坏。
    round_weight_map = {int(i): float(train_weights[i]) for i in range(n_clients)}
    # 旧版 time_list / cumulative_train_time 只统计“纯本地训练时间”，
    # 不包含加密上传、服务端聚合/广播、评测、哈希等待与选端等待。
    # 为了做更真实的对比实验，这里保留 train-only 统计，
    # 同时新增 round-e2e（单轮端到端）与 cumulative-e2e（累计端到端）统计。
    train_time_list = []
    cumulative_train_time = 0.0
    round_e2e_time_list = []
    cumulative_e2e_time_list = []
    cumulative_e2e_time = 0.0
    round_until_broadcast_time_list = []
    cumulative_until_broadcast_time_list = []
    cumulative_until_broadcast_time = 0.0
    round_eval_time_list = []
    round_selection_time_list = []
    round_hash_wait_time_list = []
    tmp_len_clusters = []  # 仅在开启客户端选择 (args.isSelection) 时使用，记录每一轮被选中的客户端数量
    device, teacher_device = device_init(args)

    # [LOWMEM][LLaMA/MIVS] On a single 32GB GPU, keeping the server_student or teacher
    # model on GPU leaves too little memory for client-side LLaMA training.
    # Set FEDPHE_SERVER_CPU=1 to keep server-side models on CPU.
    if os.environ.get("FEDPHE_SERVER_CPU", "0") == "1" and args.dataset in VLM_DATASETS:
        device = torch.device("cpu")
        teacher_device = torch.device("cpu")
        logging(
            "[Server][LOWMEM] FEDPHE_SERVER_CPU=1: force server_student/teacher model on CPU.",
            args,
        )

    teacher_model = None
    server_align_source = None

    # 对普通明文训练，server 仍然维护全局模型
    # 对 VLM / FedBiOT，server 侧至少需要 student（聚合后的 emulator + adapter）。
    need_server_model = (args.enc == False) or (args.dataset in VLM_DATASETS)

    offsite_allow_testset_align = bool(getattr(args, "offsite_allow_testset_align", False))
    if args.dataset in VLM_DATASETS and int(getattr(args, "offsite_align_steps", 0)) > 0:
        if server_public_sets is not None and len(server_public_sets) > 0:
            server_align_source = server_public_sets
        elif offsite_allow_testset_align:
            server_align_source = server_test_sets

    need_teacher_model = (
            args.dataset in VLM_DATASETS
            and int(getattr(args, "offsite_align_steps", 0)) > 0
            and server_align_source is not None
    )

    if need_server_model:
        model = model_init(args.dataset, device, args=args, role='server_student')
        params_list, params_num, layer_shape = params_tolist(model)

        if need_teacher_model:
            teacher_model = build_qwen_vl_fedbiot_model(args, teacher_device, role='teacher')
            if server_align_source is server_public_sets:
                logging(
                    "[Server] teacher model enabled for offsite alignment using server public train split. "
                    "server_device={}, teacher_device={}".format(device, teacher_device),
                    args,
                )
            else:
                logging(
                    "[Server] teacher model enabled for offsite alignment using server test loader "
                    "(explicitly allowed). server_device={}, teacher_device={}".format(device, teacher_device),
                    args,
                )
        else:
            if args.dataset in VLM_DATASETS and int(getattr(args, "offsite_align_steps", 0)) > 0:
                if (server_public_sets is None or len(server_public_sets) == 0) and not offsite_allow_testset_align:
                    logging(
                        "[Server][warn] offsite_align_steps>0 but no server public split is available and "
                        "offsite_allow_testset_align=False, so offsite alignment is disabled.",
                        args,
                    )
                else:
                    logging("[Server] skip teacher model build because offsite alignment is disabled.", args)

    server_test_kwargs = dict(kwargs)
    server_test_kwargs["shuffle"] = False
    server_test_kwargs["drop_last"] = False
    server_test_kwargs["batch_size"] = int(getattr(args, "eval_batch_size", server_test_kwargs.get("batch_size", 16)))
    server_test_sets = torch.utils.data.DataLoader(server_test_sets, **server_test_kwargs)

    server_align_loader = None
    if server_align_source is not None:
        align_kwargs = dict(kwargs)
        align_kwargs["shuffle"] = True
        align_kwargs["drop_last"] = False
        server_align_loader = torch.utils.data.DataLoader(server_align_source, **align_kwargs)

    initial_align_steps = int(getattr(args, "offsite_initial_align_steps", 0))
    if (
            initial_align_steps > 0
            and teacher_model is not None
            and server_align_loader is not None
    ):
        logging(
            f"[Server] start initial offsite alignment before federated training: steps={initial_align_steps}",
            args,
        )
        model = server_offsite_align(
            teacher_model=teacher_model,
            student_model=model,
            data_loader=server_align_loader,
            device=device,
            teacher_device=teacher_device,
            steps=initial_align_steps,
            lr=float(getattr(args, "offsite_align_lr", 1e-4)),
            kd_alpha=float(getattr(args, "offsite_align_alpha", 0.0)),
            temperature=float(getattr(args, "offsite_align_temperature", 2.0)),
        )
        if bool(getattr(model, "_last_offsite_align_ok", False)):
            logging("[Server] initial offsite alignment finished.", args)
        else:
            logging(
                f"[Server][warn] initial offsite alignment rolled back; reason={getattr(model, '_last_offsite_align_reason', 'unknown')}.",
                args,
            )

    server_state = {}  # 保存 KDC 发回的 a0/S/B/pp、ci_map、公钥等

    pp_recorder = None
    pp_scheduler = None
    if bool(getattr(args, "pp_privacy", False)):
        if PPMetadataRecorder is None or KCoveredScheduler is None:
            raise RuntimeError("pp_privacy=True but privacy helpers could not be imported")
        pp_recorder = PPMetadataRecorder(args)
        pp_release_baseline = str(getattr(args, "pp_release_baseline", "ours") or "ours").strip().lower()
        if pp_release_baseline == "multiround_secagg":
            if MultiRoundSecAggCodebookScheduler is None:
                raise RuntimeError("pp_release_baseline=multiround_secagg but scheduler could not be imported")
            pp_scheduler = MultiRoundSecAggCodebookScheduler(
                n_clients=int(n_clients),
                select_k=int(getattr(args, "pp_mrsa_select_k", 4)),
                bin_size=int(getattr(args, "pp_mrsa_bin_size", 2)),
                min_size=int(getattr(args, "pp_cover_k", 2)),
                action=str(getattr(args, "pp_scheduler_action", "suppress")),
                seed=int(getattr(args, "seed", 0)),
            )
            logging(
                f"[Server][PP] participation privacy enabled: "
                f"baseline=multiround_secagg "
                f"k={int(getattr(args, 'pp_cover_k', 2))} "
                f"select_k={int(getattr(args, 'pp_mrsa_select_k', 4))} "
                f"bin_size={int(getattr(args, 'pp_mrsa_bin_size', 2))} "
                f"action={str(getattr(args, 'pp_scheduler_action', 'suppress'))} "
                f"codebook_size={len(getattr(pp_scheduler, 'codebook', []))}",
                args,
            )
        else:
            pp_cover_scope = str(getattr(args, "pp_cover_scope", "auto") or "auto").strip().lower()
            if pp_cover_scope == "auto":
                pp_cover_scope = "window_algebra" if bool(getattr(args, "pp_full_adapter_upload", False)) else "window_diff"
            pp_scheduler = KCoveredScheduler(
                cover_k=int(getattr(args, "pp_cover_k", 2)),
                window=int(getattr(args, "pp_window", 5)),
                action=str(getattr(args, "pp_scheduler_action", "suppress")),
                scope=pp_cover_scope,
                pattern_k=int(getattr(args, "pp_pattern_k", 0)),
                fairness=bool(getattr(args, "pp_release_fairness", True)),
            )
            logging(
                f"[Server][PP] participation privacy enabled: "
                f"baseline=ours "
                f"k={int(getattr(args, 'pp_cover_k', 2))} "
                f"pattern_k={int(getattr(args, 'pp_pattern_k', 0)) or int(getattr(args, 'pp_cover_k', 2))} "
                f"window={int(getattr(args, 'pp_window', 5))} "
                f"action={str(getattr(args, 'pp_scheduler_action', 'suppress'))} "
                f"scope={pp_cover_scope} "
                f"fairness={bool(getattr(args, 'pp_release_fairness', True))}",
                args,
            )

    begin = time.time()
    last_plain_round_end = begin

    for epoch in range(n_epochs):
        # round_e2e_time：从“服务端进入本轮”开始，
        # 一直到“本轮所有流程结束（包括评测、哈希收集、选端结果落盘并通知客户端）”为止。
        # 这是完整方法最真实的端到端单轮时间，适合作为对比实验主指标。
        round_e2e_begin = time.time()
        round_until_broadcast_time = 0.0
        round_eval_time = 0.0
        round_selection_time = 0.0
        round_hash_wait_time = 0.0

        if epoch > 0 and epoch % 10 == 0:
            select_flag = True
        ipc_event.clear()

        # [PATCH-V2] 清理上一轮残留的 rec，避免未选中客户端/旧轮消息被再次聚合
        # 这一步是解决你当前报错 cid=5 的关键：上一轮 rec 里残留 client5 的消息，
        # 本轮 KDC 只给选中集合下发 Si_map，所以会触发 Si_map 缺失并崩溃。
        rec.clear()
        # pp_skip 会把 recv_list[cid] 标成 1，表示该客户端本轮不参与聚合。
        # 这个状态只属于当前轮；下一轮重新开接收线程前必须清掉。
        for _cid in range(len(recv_list)):
            recv_list[_cid] = 0

        # [FIX][KDC round sync]
        # 如果上一轮在释放客户端前已经预启动了本轮 KDC commitment，则这里不能重复启动，
        # 否则会生成新的 commitment，导致客户端持有的 c_hex 与服务端 expected_c_hex 不一致。
        expected_kdc_t = int(epoch) + 1
        if int(server_state.get("prestarted_kdc_t", -1)) == expected_kdc_t:
            logging(f"[Server][KDC] use prestarted KDC round t={expected_kdc_t}", args)
        else:
            kdc_start_round_from_file(
                args,
                kwargs_IPC,
                server_state,
                t_map=server_state.get("t_map", None)
            )
            server_state["prestarted_kdc_t"] = expected_kdc_t
        # 启动接收线程，等待客户端上传：
        threads = []

        if args.isSelection and epoch > 0:
            recv_targets = list(client_selected)
        else:
            recv_targets = list(range(n_clients))

        recv_msg_timeout_s = getattr(args, "recv_msg_timeout_s", None)
        if recv_msg_timeout_s is None:
            if args.dataset in VLM_DATASETS:
                recv_msg_timeout_s = 3600
            else:
                recv_msg_timeout_s = 600
        recv_msg_timeout_s = int(recv_msg_timeout_s)

        pp_pre_release_enabled = (
            bool(getattr(args, "pp_privacy", False))
            and bool(getattr(args, "pp_full_adapter_upload", False))
            and bool(getattr(args, "pp_pre_release_selection", True))
        )
        pp_pre_release_decision = None
        pp_pre_release_set = []
        pp_intent_candidates = []
        pp_intent_ineligible = []

        if pp_pre_release_enabled:
            intent_rec = {}
            intent_recv_list = [0 for _ in range(n_clients)]
            intent_meta = {}
            intent_threads = []
            intent_timeout_s = int(recv_msg_timeout_s)

            for idx in recv_targets:
                client_pipe = server_pipes[idx]
                thread = Thread(
                    target=recv_pp_intent,
                    args=(idx, client_pipe, intent_recv_list, intent_rec, intent_meta, intent_timeout_s)
                )
                intent_threads.append(thread)
                thread.start()

            for thread in intent_threads:
                thread.join(timeout=intent_timeout_s + 5)

            t_wait0 = time.time()
            while any(intent_recv_list[i] == 1 for i in recv_targets):
                if time.time() - t_wait0 > intent_timeout_s + 10:
                    break
                time.sleep(0.2)

            for idx in recv_targets:
                msg = intent_rec.get(idx)
                if not _is_pp_intent_msg(msg):
                    pp_intent_ineligible.append(int(idx))
                    continue
                auth = msg[-1] if isinstance(msg[-1], dict) else {}
                meta = auth.get("pp_meta", {}) if isinstance(auth, dict) else {}
                if bool(meta.get("candidate", False)):
                    pp_intent_candidates.append(int(idx))
                else:
                    pp_intent_ineligible.append(int(idx))

            if pp_scheduler is not None:
                pp_pre_release_set, pp_pre_release_decision = pp_scheduler.select_release_set(
                    pp_intent_candidates,
                    n_clients,
                    int(epoch) + 1,
                    min_size=int(getattr(args, "pp_cover_k", 2)),
                )
            else:
                pp_pre_release_set = list(pp_intent_candidates)
                pp_pre_release_decision = {
                    "round": int(epoch) + 1,
                    "safe": True,
                    "release": True,
                    "selected_clients": list(pp_pre_release_set),
                    "candidate_clients": list(pp_intent_candidates),
                    "release_reason": "no_scheduler",
                }

            release_set = set(int(x) for x in pp_pre_release_set)
            server_state["pp_pre_release_candidates"] = [int(x) for x in pp_intent_candidates]
            server_state["pp_pre_release_set"] = [int(x) for x in pp_pre_release_set]
            server_state["pp_pre_release_decision"] = dict(pp_pre_release_decision or {})

            logging(
                f"[Server][PP][pre-release] round={int(epoch) + 1} "
                f"candidates={sorted(pp_intent_candidates)} "
                f"S_t={sorted(pp_pre_release_set)} "
                f"ineligible_or_unwilling={sorted(pp_intent_ineligible)} "
                f"safe={bool((pp_pre_release_decision or {}).get('safe', True))} "
                f"reason={(pp_pre_release_decision or {}).get('release_reason', '')} "
                f"unsafe_count={(pp_pre_release_decision or {}).get('unsafe_count', 0)} "
                f"fairness={(pp_pre_release_decision or {}).get('fairness', {})}",
                args,
            )

            for idx in recv_targets:
                allowed = int(idx) in release_set
                try:
                    server_pipes[idx].send(
                        {
                            "type": "pp_release_decision",
                            "round": int(epoch) + 1,
                            "client_id": int(idx),
                            "allowed": bool(allowed),
                            "candidate": int(idx) in set(pp_intent_candidates),
                            "S_t": sorted(pp_pre_release_set),
                            "cover_k": int(getattr(args, "pp_cover_k", 2)),
                            "window": int(getattr(args, "pp_window", 5)),
                            "reason": (pp_pre_release_decision or {}).get("release_reason", ""),
                        }
                    )
                except Exception as send_e:
                    logging(
                        f"[Server][PP][pre-release][warn] failed to send decision to client {idx}: {repr(send_e)}",
                        args,
                    )

            rec.clear()
            for _cid in range(len(recv_list)):
                recv_list[_cid] = 0

        recv_meta = {}
        pp_upload_window_begin = time.time()

        for idx in recv_targets:
            if recv_list[idx] == 0:
                client_pipe = server_pipes[idx]
                thread = Thread(
                    target=recv_msg,
                    args=(idx, client_pipe, lock, recv_list, rec, participation_list, recv_meta, recv_msg_timeout_s)
                )
                threads.append(thread)
                thread.start()

        for thread in threads:
            thread.join(timeout=recv_msg_timeout_s + 5)

        t_wait0 = time.time()
        while any(recv_list[i] == 1 for i in recv_targets):
            if time.time() - t_wait0 > recv_msg_timeout_s + 10:
                break
            time.sleep(0.2)

        pp_upload_window_s = float(getattr(args, "pp_upload_window_s", 0.0) or 0.0)
        if bool(getattr(args, "pp_privacy", False)) and pp_upload_window_s > 0.0:
            elapsed = time.time() - pp_upload_window_begin
            remaining = max(0.0, pp_upload_window_s - elapsed)
            if remaining > 0.0:
                time.sleep(remaining)
            lock.acquire()
            logging(
                f"[Server][PP][upload-window] round={int(epoch) + 1} "
                f"window_s={pp_upload_window_s:.3f} elapsed_before_barrier={elapsed:.3f} "
                f"waited={remaining:.3f}",
                args,
            )
            lock.release()

        # === [FIX] pre-aggregation auth filter BEGIN ===
        # In the NDSS participation-privacy path, all clients are pre-authorized
        # KDC members. Participation is decided only by local eligibility and
        # client self-selection, so the legacy per-round KDC-auth filter must
        # not remove uploaded clients before the k-cover scheduler sees them.
        pp_client_level_full_adapter = (
            bool(getattr(args, "pp_privacy", False))
            and bool(getattr(args, "pp_full_adapter_upload", False))
        )
        kdc_pk_hex = server_state.get("kdc_pk_hex", None)
        if pp_client_level_full_adapter:
            if not bool(server_state.get("pp_kdc_auth_bypass_logged", False)):
                logging(
                    "[Server][PP][KDC-auth] bypass drop filter for client-level full-adapter mode; "
                    "valid uploads are controlled only by local eligibility/self-selection and "
                    "communication status.",
                    args,
                )
                server_state["pp_kdc_auth_bypass_logged"] = True
        elif (not bool(getattr(args, "enc", False))) or (not kdc_pk_hex):
            logging("[Server][warn] skip pre-aggregation KDC-auth check because enc=False or missing KDC public key", args)
        else:
            bad_clients = []
            ci_map = server_state.get("ci_map", {}) or {}
            tm = server_state.get("t_map_used", {}) or {}

            # 只验证“本轮需要接收的客户端”，避免 rec 里残留旧轮消息造成误杀
            for _k in recv_targets:
                if recv_list[_k] != 0:
                    continue
                if _k not in rec:
                    continue

                _msg = rec[_k]

                # recv_msg 里可能塞进 error dict，直接丢弃
                if isinstance(_msg, dict) and "error" in _msg:
                    try:
                        bad_clients.append(int(_msg.get("client_idx", _k)))
                    except Exception:
                        bad_clients.append(int(_k))
                    continue

                try:
                    cid = int(_msg[0])
                    auth = _msg[-1] if isinstance(_msg[-1], dict) else None

                    # 若客户端没带 t，用 KDC 回告的 t_map_used 兜底（兼容 int / str 键）
                    t_fallback = tm.get(str(cid), tm.get(cid))
                    expected_c_hex = ci_map.get(cid, ci_map.get(str(cid)))

                    ok = _auth_verify_kdc_commitment(
                        kdc_pk_hex,
                        auth,
                        fallback_t=t_fallback,
                        fallback_cid=cid,
                        expected_c_hex=expected_c_hex,
                    )
                    if not ok:
                        bad_clients.append(cid)
                except Exception:
                    try:
                        bad_clients.append(int(_msg[0]))
                    except Exception:
                        bad_clients.append(int(_k))

            # 剔除不通过者（只做一次）
            if bad_clients:
                for cid in bad_clients:
                    # rec 的 key 正常是 int，这里同时兼容极端情况下的 str key
                    rec.pop(cid, None)
                    rec.pop(str(cid), None)
                    if 0 <= cid < len(recv_list):
                        recv_list[cid] = 1
                logging(f"[Server] drop {len(bad_clients)} client(s) due to KDC-auth check: {bad_clients}", args)
        # === [FIX] pre-aggregation auth filter END ===

        pp_skip_clients = []
        if bool(getattr(args, "pp_privacy", False)):
            for _k in recv_targets:
                if recv_list[_k] != 0:
                    continue
                _msg = rec.get(_k)
                if not _is_pp_skip_msg(_msg):
                    continue
                pp_skip_clients.append(int(_k))
                rec.pop(_k, None)
                rec.pop(str(_k), None)
                recv_list[_k] = 1
                if 0 <= int(_k) < len(participation_list):
                    participation_list[int(_k)] = max(0, int(participation_list[int(_k)]) - 1)

            if pp_skip_clients:
                logging(
                    f"[Server][PP] received {len(pp_skip_clients)} local participation skip message(s): "
                    f"{pp_skip_clients}",
                    args,
                )

        valid_client_msgs = []
        for _k in recv_targets:
            if recv_list[_k] != 0:
                continue
            _msg = rec.get(_k)
            if isinstance(_msg, dict) and "error" in _msg:
                continue
            if isinstance(_msg, (list, tuple)) and len(_msg) > 0:
                valid_client_msgs.append(_k)

        server_state["pp_skip_clients"] = [int(x) for x in pp_skip_clients]
        server_state["pp_valid_clients"] = [int(x) for x in valid_client_msgs]
        server_state["pp_recv_targets"] = [int(x) for x in recv_targets]

        pp_scheduler_decision = None
        if pp_scheduler is not None:
            pp_vector = [1 if i in set(valid_client_msgs) else 0 for i in range(n_clients)]
            if pp_pre_release_enabled and pp_pre_release_decision is not None:
                expected_set = set(int(x) for x in pp_pre_release_set)
                actual_set = set(int(x) for x in valid_client_msgs)
                if actual_set == expected_set:
                    pp_scheduler_decision = dict(pp_pre_release_decision)
                    if len(actual_set) > 0 and bool(pp_scheduler_decision.get("release", True)):
                        pp_scheduler.commit(pp_vector)
                        pp_scheduler_decision["history_len"] = int(len(pp_scheduler.history))
                    elif len(actual_set) == 0:
                        pp_scheduler_decision["history_len"] = int(len(pp_scheduler.history))
                else:
                    logging(
                        f"[Server][PP][pre-release][warn] actual upload set differs from S_t: "
                        f"expected={sorted(expected_set)} actual={sorted(actual_set)}. "
                        f"Re-check actual set before aggregation.",
                        args,
                    )
                    pp_scheduler_decision = pp_scheduler.check(pp_vector, int(epoch) + 1)
            else:
                pp_scheduler_decision = pp_scheduler.check(pp_vector, int(epoch) + 1)
            if not bool(pp_scheduler_decision.get("safe", True)):
                logging(
                    f"[Server][PP][k-cover] unsafe participation evidence detected: "
                    f"round={int(epoch) + 1} "
                    f"k={pp_scheduler_decision.get('cover_k')} "
                    f"pattern_k={pp_scheduler_decision.get('pattern_k')} "
                    f"window={pp_scheduler_decision.get('window')} "
                    f"scope={pp_scheduler_decision.get('scope')} "
                    f"unsafe_count={pp_scheduler_decision.get('unsafe_count')} "
                    f"action={pp_scheduler_decision.get('action')}",
                    args,
                )

        if pp_recorder is not None and summarize_upload_metadata is not None:
            pp_recorder.record(
                "round_upload_metadata",
                summarize_upload_metadata(
                    epoch=epoch,
                    n_clients=n_clients,
                    recv_targets=recv_targets,
                    valid_clients=valid_client_msgs,
                    skip_clients=pp_skip_clients,
                    recv_meta=recv_meta,
                    scheduler_decision=pp_scheduler_decision,
                ),
            )

        empty_pp_round = False
        if len(valid_client_msgs) == 0:
            skipped_set = set(int(x) for x in pp_skip_clients)
            target_set = set(int(x) for x in recv_targets)
            all_selected_skipped = (
                bool(getattr(args, "pp_privacy", False))
                and len(target_set) > 0
                and skipped_set == target_set
            )
            if all_selected_skipped:
                empty_pp_round = True
                lock.acquire()
                logging(
                    f"[Server][PP][empty-round] epoch={epoch}, round={int(epoch) + 1}: "
                    f"all selected clients skipped by local participation privacy. "
                    f"recv_targets={recv_targets}. Reuse current global model and continue.",
                    args,
                )
                lock.release()
            else:
                raise RuntimeError(
                    f"[Server] no valid client update received in epoch {epoch}. "
                    f"recv_targets={recv_targets}, rec_keys={list(rec.keys())}. "
                    f"Most likely clients are still training or blocked. "
                    f"Please increase --recv_msg_timeout_s and do not aggregate empty ciphertext."
                )

        current_recv_order = [] if empty_pp_round else sorted(
            valid_client_msgs,
            key=lambda cid: float((recv_meta.get(cid, {}) or {}).get("recv_ts", float("inf")))
        )
        current_rank_map = {int(cid): int(order + 1) for order, cid in enumerate(current_recv_order)}
        hist_avg = server_state.get("selection_hist_avg", {}) or {}
        hist_cnt = server_state.get("selection_hist_cnt", {}) or {}
        for cid, order in current_rank_map.items():
            prev_avg = float(hist_avg.get(cid, hist_avg.get(str(cid), order)))
            prev_cnt = int(hist_cnt.get(cid, hist_cnt.get(str(cid), 0)))
            new_avg = (prev_avg * prev_cnt + float(order)) / float(prev_cnt + 1)
            hist_avg[cid] = new_avg
            hist_cnt[cid] = prev_cnt + 1
        server_state["selection_current_rank"] = current_rank_map
        server_state["selection_hist_avg"] = hist_avg
        server_state["selection_hist_cnt"] = hist_cnt

        # 关键修复：
        # 这里不能直接沿用初始 train_weights；
        # 对开启客户端选择的轮次，客户端实际上传时使用的是上一轮 selected 文件中的 new_weights。
        # 服务端必须用完全一致的 round_weight_map 参与聚合/解密分母计算。
        weights_client = [float(round_weight_map.get(i, train_weights[i])) for i in range(n_clients)]

        # 设置训练权重（是否等权）
        # average weight
        if not args.weighted:  # 如果用户没有要求“按数据量/样本数”加权，就走等权聚合。
            weights_client = [1 / n_clients for _ in range(n_clients)]
            train_weights = [1 / n_clients for _ in
                             range(n_clients)]  # 把每个客户端的训练权重都设置成 1/n_clients，并同时覆盖掉 train_weights（后续也会用到）。
            round_weight_map = {int(i): float(weights_client[i]) for i in range(n_clients)}

        pp_pre_round_broadcast = None
        if pp_scheduler is not None and "model" in locals() and model is not None:
            try:
                if hasattr(model, "round_state_dict"):
                    pre_params, pre_params_num, pre_layer_shape = round_params_tolist(model)
                    pre_payload_mode = "round_full"
                else:
                    pre_params, pre_params_num, pre_layer_shape = params_tolist(model)
                    pre_payload_mode = "full"
                pp_pre_round_broadcast = {
                    "weights": 1.0,
                    "agg_to_send": {
                        "type": "plain_params",
                        "payload": list(pre_params),
                        "payload_mode": pre_payload_mode,
                        "t_round": int(epoch) + 1,
                    },
                    "params_num": pre_params_num,
                    "layer_shape": pre_layer_shape,
                    "round": int(epoch),
                }
            except Exception as pre_e:
                logging(
                    f"[Server][PP][k-cover][warn] failed to snapshot pre-round state: {repr(pre_e)}",
                    args,
                )

        # 做聚合（加密/明文两条路）
        # Encryption weight aggregation
        pp_suppress_before_agg = (
            pp_scheduler_decision is not None
            and not bool(pp_scheduler_decision.get("release", True))
        )
        if pp_suppress_before_agg:
            weights = 1.0
            if bool(getattr(args, "pp_full_adapter_upload", False)):
                agg_res = {
                    "type": "pp_noop",
                    "reason": "suppress",
                    "payload_mode": "noop",
                    "t_round": int(epoch) + 1,
                }
                fallback_desc = "noop=restore_pre_round_client_state"
            else:
                last_pp_broadcast = server_state.get("pp_last_safe_broadcast", None)
                if isinstance(last_pp_broadcast, dict) and "agg_to_send" in last_pp_broadcast:
                    weights = last_pp_broadcast.get("weights", 1.0)
                    agg_res = last_pp_broadcast.get("agg_to_send")
                    fallback_desc = f"fallback_round={last_pp_broadcast.get('round')}"
                elif isinstance(pp_pre_round_broadcast, dict) and "agg_to_send" in pp_pre_round_broadcast:
                    weights = pp_pre_round_broadcast.get("weights", 1.0)
                    agg_res = pp_pre_round_broadcast.get("agg_to_send")
                    fallback_desc = "fallback=pre_round_state"
                else:
                    raise RuntimeError(
                        f"[Server][PP][k-cover] unsafe round {int(epoch) + 1} cannot be suppressed "
                        f"because no previous safe or pre-round payload is available."
                    )

            server_state["s_sum_mask"] = None
            server_state["pkg_coord_embedded_weights"] = False
            try:
                enc_tools.setdefault("kdc", {})
                enc_tools["kdc"]["s_sum_mask"] = None
                enc_tools["kdc"]["pkg_coord_embedded_weights"] = False
            except Exception:
                pass
            if bool(getattr(args, "cipher_count", False)):
                cipher_size_list.append(0)
            logging(
                f"[Server][PP][k-cover] round={int(epoch) + 1} action=suppress "
                f"skip aggregate/decrypt; {fallback_desc}",
                args,
            )
        elif empty_pp_round:
            weights = 1.0
            if bool(getattr(args, "pp_full_adapter_upload", False)):
                agg_res = {
                    "type": "pp_noop",
                    "reason": "empty",
                    "payload_mode": "noop",
                    "t_round": int(epoch) + 1,
                }
                empty_fallback_desc = "noop_restore_pre_round_client_state"
            else:
                last_client_broadcast = server_state.get("pp_last_client_broadcast", None)
                last_pp_broadcast = server_state.get("pp_last_safe_broadcast", None)
                last_safe_plain = server_state.get("last_safe_agg_to_send", None)
                if isinstance(last_client_broadcast, dict) and "agg_to_send" in last_client_broadcast:
                    weights = last_client_broadcast.get("weights", 1.0)
                    agg_res = last_client_broadcast.get("agg_to_send")
                    empty_fallback_desc = f"reuse_last_client_broadcast_round={last_client_broadcast.get('round')}"
                elif isinstance(last_pp_broadcast, dict) and "agg_to_send" in last_pp_broadcast:
                    weights = last_pp_broadcast.get("weights", 1.0)
                    agg_res = last_pp_broadcast.get("agg_to_send")
                    empty_fallback_desc = f"reuse_last_safe_round={last_pp_broadcast.get('round')}"
                elif isinstance(last_safe_plain, dict) and len(last_safe_plain.get("payload", [])) > 0:
                    agg_res = {
                        "type": last_safe_plain.get("type", "plain_params"),
                        "payload": list(last_safe_plain.get("payload", [])),
                        "payload_mode": last_safe_plain.get("payload_mode", "full"),
                        "t_round": int(last_safe_plain.get("t_round", int(epoch) + 1)),
                    }
                    empty_fallback_desc = f"reuse_last_plain_round={agg_res.get('t_round')}"
                elif isinstance(pp_pre_round_broadcast, dict) and "agg_to_send" in pp_pre_round_broadcast:
                    agg_res = pp_pre_round_broadcast.get("agg_to_send", {})
                    empty_fallback_desc = "reuse_pre_round_snapshot"
                elif "model" in locals() and model is not None:
                    if hasattr(model, "round_state_dict"):
                        no_op_payload, _, _ = round_params_tolist(model)
                        no_op_payload_mode = "round_full"
                    else:
                        no_op_payload, _, _ = params_tolist(model)
                        no_op_payload_mode = "full"
                    agg_res = {
                        "type": "plain_params",
                        "payload": list(no_op_payload),
                        "payload_mode": no_op_payload_mode,
                        "t_round": int(epoch) + 1,
                        "pp_empty_round": True,
                    }
                    empty_fallback_desc = "reuse_server_model_snapshot"
                else:
                    raise RuntimeError(
                        f"[Server][PP][empty-round] no valid client update and no safe model payload "
                        f"available in epoch {epoch}. recv_targets={recv_targets}"
                    )

            if isinstance(agg_res, dict) and agg_res.get("type") != "pp_noop":
                agg_res = dict(agg_res)
                agg_res["pp_empty_round"] = True
                server_state["last_safe_agg_to_send"] = {
                    "type": agg_res.get("type", "plain_params"),
                    "payload": list(agg_res.get("payload", [])),
                    "payload_mode": agg_res.get("payload_mode", "full"),
                    "t_round": int(agg_res.get("t_round", int(epoch) + 1)),
                }
            server_state["s_sum_mask"] = None
            server_state["pkg_coord_embedded_weights"] = False
            try:
                enc_tools.setdefault("kdc", {})
                enc_tools["kdc"]["s_sum_mask"] = None
                enc_tools["kdc"]["pkg_coord_embedded_weights"] = False
            except Exception:
                pass
            if bool(getattr(args, "cipher_count", False)):
                cipher_size_list.append(0)
            logging(
                f"[Server][PP][empty-round] broadcast unchanged global payload. "
                f"epoch={epoch}, round={int(epoch) + 1}, skipped={sorted(pp_skip_clients)} "
                f"{empty_fallback_desc}",
                args,
            )
        elif args.enc:  # 开启了同态加密：在密文域里聚合。
            if args.cipher_count:  # 如果需要统计通信量（bytes），就走会返回“体积”的分支。
                if args.algorithm == 'ckks' and args.isSpars == 'topk':
                    enc_tools.setdefault('kdc', {})
                    enc_tools['kdc']['pp'] = server_state['pp']
                    enc_tools['kdc']['pp_params'] = server_state.get('pp_params', {})
                    enc_tools['kdc']['Si_map'] = server_state.get('Si_map', {})
                    enc_tools['kdc']['S_t'] = server_state.get('S_t', [])

                    # 关键：single-ct 调试解密必须拿到完整轮密钥材料
                    enc_tools['kdc']['a0'] = server_state.get('a0', [])
                    enc_tools['kdc']['S'] = server_state.get('S', [])
                    enc_tools['kdc']['B'] = server_state.get('B', b'')
                    enc_tools['kdc']['N'] = int(server_state.get('N', getattr(args, 'n_clients', 1)))
                    enc_tools['kdc']['t_round'] = int(epoch + 1)
                # 调用聚合函数，在密文域把各客户端上传的加权相加。
                # aggregatie_weights返回值:加密 + 统计通信量 且 Top-k 稀疏时，aggregatie_weights 返回：(sum_mask, ciphertext_size, global_cipher)
                # 加密 + 统计通信量 且 非 Top-k时，返回：(weights_sum, ciphertext_size, global_cipher)...
                weights, *agg_res = aggregatie_weights(rec, recv_list, weights_client,
                                                       total_sum, batch_num, id_list, args, enc_tools, rep_num)
                total_ciphertext_size += agg_res[0]
                cipher_size_list.append(agg_res[0])
                agg_res = agg_res[1]
            else:
                if args.algorithm == 'ckks' and args.isSpars == 'topk':
                    enc_tools.setdefault('kdc', {})
                    enc_tools['kdc']['pp'] = server_state['pp']
                    enc_tools['kdc']['pp_params'] = server_state.get('pp_params', {})
                    enc_tools['kdc']['Si_map'] = server_state.get('Si_map', {})
                    enc_tools['kdc']['S_t'] = server_state.get('S_t', [])

                    # 关键：single-ct 调试解密必须拿到完整轮密钥材料
                    enc_tools['kdc']['a0'] = server_state.get('a0', [])
                    enc_tools['kdc']['S'] = server_state.get('S', [])
                    enc_tools['kdc']['B'] = server_state.get('B', b'')
                    enc_tools['kdc']['N'] = int(server_state.get('N', getattr(args, 'n_clients', 1)))
                    enc_tools['kdc']['t_round'] = int(epoch + 1)
                weights, agg_res = aggregatie_weights(rec, recv_list, weights_client,
                                                      total_sum, batch_num, id_list, args, enc_tools, rep_num)
        else:

            weights, agg_res = aggregatie_weights(rec, recv_list, weights_client,
                                                  total_sum, batch_num, id_list,
                                                  args)  # 明文下 aggregatie_weights 返回 (权重和, 各客户端加权和向量)。
            global_weights = (np.array(agg_res) / weights).tolist()  # 把加权和除以总权重，得到全局平均权重（扁平向量）。
            params_list, params_num, layer_shape = params_tolist(model)
            params_tomodel(model, global_weights, params_num, layer_shape, args, params_list)

            # [FIX][FedBiOT][plain] enc=False 明文基线也必须执行 server-side emulator alignment。
            # 否则 LLaMA/LLaVA 的 dense FedBiOT baseline 实际只是 adapter/head FedAvg，
            # 并没有广播经过服务器对齐后的 {adapter LoRA, emulator LoRA}。
            plain_vlm_payload = list(global_weights)
            plain_vlm_payload_mode = "full"

            align_warmup = int(os.environ.get("FEDBIOT_ALIGN_WARMUP", "5"))
            align_interval = max(1, int(os.environ.get("FEDBIOT_ALIGN_INTERVAL", "3")))
            do_round_align = (
                int(epoch) >= align_warmup
                and ((int(epoch) - align_warmup) % align_interval == 0)
            )

            if args.dataset in VLM_DATASETS and int(getattr(args, "offsite_align_steps", 0)) > 0 and teacher_model is not None and do_round_align:
                model = server_offsite_align(
                    teacher_model=teacher_model,
                    student_model=model,
                    data_loader=server_align_loader if server_align_loader is not None else server_test_sets,
                    device=device,
                    teacher_device=teacher_device,
                    steps=int(getattr(args, "offsite_align_steps", 0)),
                    lr=float(getattr(args, "offsite_align_lr", 1e-4)),
                    kd_alpha=float(getattr(args, "offsite_align_alpha", 0.5)),
                    temperature=float(getattr(args, "offsite_align_temperature", 2.0)),
                )

                if bool(getattr(model, "_last_offsite_align_ok", False)):
                    round_params_list, _, _ = round_params_tolist(model)
                    plain_vlm_payload = list(round_params_list)
                    plain_vlm_payload_mode = "round_full"
                    logging("[Server][FedBiOT][plain] offsite alignment finished; broadcast round_full.", args)
                else:
                    logging(
                        f"[Server][FedBiOT][plain][warn] offsite alignment rolled back; "
                        f"reason={getattr(model, '_last_offsite_align_reason', 'unknown')}. "
                        f"Broadcast adapter/head only.",
                        args,
                    )

        # [PATCH] cache per-batch s_sum_mask for ESHE(topk) decryption stage
        if (not empty_pp_round) and bool(getattr(args, "enc", False)) and (getattr(args, "algorithm", "") == "ckks") and (getattr(args, "isSpars", "") == "topk"):
            try:
                server_state["s_sum_mask"] = enc_tools.get("kdc", {}).get("s_sum_mask")
                server_state["pkg_coord_embedded_weights"] = bool(
                    enc_tools.get("kdc", {}).get("pkg_coord_embedded_weights", False)
                )
            except Exception:
                server_state["s_sum_mask"] = None
                server_state["pkg_coord_embedded_weights"] = False
        lock.acquire()
        if bool(pp_suppress_before_agg):
            logging('server suppress/no-agg: epoch {}.'.format(epoch), args)
        elif bool(empty_pp_round):
            logging('server empty/no-agg: epoch {}.'.format(epoch), args)
        else:
            logging('server agg: epoch {}.'.format(epoch), args)
        lock.release()

        # 选端同步（上一轮聚合完成，清标志）,如果开启了选端逻辑并且不是第 0 轮：清掉“服务器端选端完成”的事件标志（后面当真正完成选端时会 set()）
        # The aggregation is completed
        if epoch > 0 and args.isSelection:
            e_server.clear()

        # 下发聚合结果 & 通知客户端可读
        # send to client
        # NOTE: 不要把循环变量命名为 queue：这会把上面 import 的 queue 模块“遮蔽”成一个 Queue 对象，
        #       从而导致后面 "except queue.Empty" 触发 AttributeError。

        # === 关键修复：ESHE(topk) 模式下，服务端解密必须“每轮只做一次” ===
        # 之前的实现把解密逻辑写在 `for out_q in queues` 里面，导致：
        #   - 同一个 agg_res 会被重复解密 n_clients 次（极慢/卡死）
        #   - 失败时会打印 n_clients 次 warn（你日志里正好是 8 次）
        # 正确做法：先在服务端解密一次得到明文，再广播给所有客户端。
        if (not bool(getattr(args, "enc", False))) and args.dataset in VLM_DATASETS and "plain_vlm_payload" in locals():
            agg_to_send = {
                "type": "plain_params",
                "payload": list(plain_vlm_payload),
                "payload_mode": plain_vlm_payload_mode,
                "t_round": int(epoch + 1),
            }
        else:
            agg_to_send = agg_res
        if ((not empty_pp_round)
                and (not bool(pp_suppress_before_agg))
                and bool(getattr(args, "enc", False))
                and (getattr(args, "algorithm", "") == "ckks")
                and bool(getattr(args, "isBatch", False))
                and (getattr(args, "isSpars", "") == "topk")
                and bool(getattr(args, "client_no_decrypt", True))):
            try:
                t_map_used = server_state.get("t_map_used", {}) or {}
                if len(t_map_used) > 0:
                    t_round = int(next(iter(t_map_used.values())))
                else:
                    # 兜底：commitment t 从 1 开始
                    t_round = int(epoch) + 1

                server_state["ep_scale"] = float(getattr(args, "ep_scale", 1.0))
                server_state["ep_clip"] = float(getattr(args, "ep_clip", 0.0))
                server_state["ep_debug"] = int(getattr(args, "ep_debug", 0))

                plain_params = ckks_dec_eshe_plain(agg_res, server_state, weights, args.enc_batch_size, t_round)

                import math
                finite_vals = [float(x) for x in plain_params
                               if isinstance(x, (int, float)) and math.isfinite(float(x))]

                if len(finite_vals) == 0:
                    raise RuntimeError("ESHE decrypt returned no finite values")

                abs_arr = np.abs(np.asarray(finite_vals, dtype=np.float64))
                mx = float(abs_arr.max())
                mn = min(finite_vals)
                mxv = max(finite_vals)
                mean_abs = float(np.mean(abs_arr))
                p99_abs = float(np.percentile(abs_arr, 99))

                # print(
                # f"[Server][DecCheck] len={len(plain_params)} min={mn:.6e} max={mxv:.6e} max_abs={mx:.6e} mean_abs={mean_abs:.6e} p99_abs={p99_abs:.6e}")
                # print(f"[Server][DecCheck] first10={finite_vals[:10]}")

                # ===== 硬校验：如果解密后的 delta / 参数量级明显异常，直接拒绝广播错误明文 =====
                # 对 MNIST/LeNet + lr=1e-3 + 1 local epoch，这里的 delta 绝不应出现大面积 |x|>>1 的情况。
                # 一旦这里出现 max_abs 很大，说明 ESHE 解密/解包链路已经错了，继续广播只会把全局模型彻底写坏。
                hard_max_abs = float(getattr(args, "eshe_plain_hard_max_abs", 5.0))
                hard_p99_abs = float(getattr(args, "eshe_plain_hard_p99_abs", 1.0))
                skip_offsite_align_this_round = False

                # VLM + LoRA + topk + server offsite alignment 的 adapter delta
                # 往往呈现“绝大多数参数很小、极少数尖峰参数偏大”的分布。
                # 因此不能再用“只要 max_abs 超阈值就整轮直接判死”的规则；
                # 否则只要出现极少数孤立尖峰，就会把本来正常的训练轮次直接中断。
                if getattr(args, "dataset", None) in VLM_DATASETS:
                    # 对 VLM/FedBiOT 路径，上传的是 adapter + head 的小参数集合，
                    # LoRA / head 增量本来就应该比 CNN 全模型更新小得多。
                    # 这里不能再放宽阈值，更不能把超阈值结果裁剪后继续广播；
                    # 否则很容易把坏 adapter 扩散给全部客户端，随后出现 non-finite forward/loss。
                    hard_max_abs = min(hard_max_abs, 0.5)
                    hard_p99_abs = min(hard_p99_abs, 0.2)

                    catastrophic_max_abs = min(
                        float(getattr(args, "eshe_plain_catastrophic_max_abs", 4.0)),
                        1.0
                    )
                    over_hard_cnt = int(np.sum(abs_arr > hard_max_abs))
                    over_hard_ratio = float(over_hard_cnt / max(1, abs_arr.size))
                    near_fail = (
                            (p99_abs > 0.8 * hard_p99_abs)
                            or (mx > 0.8 * hard_max_abs)
                            or (over_hard_ratio > 1e-4)
                    )

                    # 对 VLM/FedBiOT，不再做“clip and continue”。
                    # 只要明文已经接近风险边界，就让外层 fallback 到上一轮安全广播，
                    # 避免把可疑 adapter 继续下发到所有客户端。
                    if near_fail or (p99_abs > hard_p99_abs) or (mx > catastrophic_max_abs) or (over_hard_ratio > 1e-3):
                        raise RuntimeError(
                            f"ESHE decrypted plaintext out of expected range for VLM/FedBiOT path: "
                            f"max_abs={mx:.6e}, p99_abs={p99_abs:.6e}, "
                            f"over_hard_cnt={over_hard_cnt}, over_hard_ratio={over_hard_ratio:.6e}, "
                            f"thresholds=({hard_max_abs:.6e}, {hard_p99_abs:.6e}), "
                            f"catastrophic_max_abs={catastrophic_max_abs:.6e}, near_fail={near_fail}"
                        )
                else:
                    if (mx > hard_max_abs) or (p99_abs > hard_p99_abs):
                        raise RuntimeError(
                            f"ESHE decrypted plaintext out of expected range: "
                            f"max_abs={mx:.6e}, p99_abs={p99_abs:.6e}, "
                            f"thresholds=({hard_max_abs:.6e}, {hard_p99_abs:.6e})"
                        )

                payload_mode = "delta"

                # ===== 按你的融合思想改造：
                # 1) ESHE / FedPHE 只作用在 adapter 上传链路上；
                # 2) server 先恢复并聚合 adapter；
                # 3) 再严格按 FedBiOT 在服务器端微调 emulator；
                # 4) 最终广播给客户端的是 {emulator LoRA, adapter LoRA} 这一对参数。
                model_no_delta = bool(getattr(model, "federated_no_delta", False))
                if args.dataset in VLM_DATASETS:
                    adapter_params_list, adapter_params_num, adapter_layer_shape = params_tolist(model)
                    expected_total = sum(adapter_params_num.values())

                    plain_params = plain_params[:expected_total]
                    if len(plain_params) < expected_total:
                        plain_params = plain_params + [0.0] * (expected_total - len(plain_params))

                    if model_no_delta:
                        server_adapter_params = list(plain_params)
                    else:
                        server_adapter_params = (
                                np.asarray(adapter_params_list[:expected_total], dtype=np.float64)
                                + np.asarray(plain_params[:expected_total], dtype=np.float64)
                        ).tolist()

                    # 第一步：先把聚合后的 adapter 写回 server student
                    params_tomodel(
                        model,
                        server_adapter_params,
                        adapter_params_num,
                        adapter_layer_shape,
                        args,
                        adapter_params_list,
                        fallback_list=server_adapter_params
                    )

                    # 关键修复：
                    # 不能把“已经导致 server 前向非有限”的 adapter 继续广播给所有客户端。
                    # 之前的逻辑是在 offsite alignment 失败后仍然广播 server_adapter_params，
                    # 这会把一轮错误聚合直接扩散到全部客户端，随后出现 loss:nan 级联扩散。
                    # 这里在进入 offsite alignment 之前，先对“刚聚合出来的 adapter”做一次 server 端安全门。
                    adapter_rejected = False
                    adapter_reject_reason = None

                    try:
                        adapter_arr = np.asarray(server_adapter_params, dtype=np.float64)
                        if (adapter_arr.size == 0) or (not np.isfinite(adapter_arr).all()):
                            adapter_rejected = True
                            adapter_reject_reason = "non_finite_adapter_params"
                    except Exception as e_adapter_arr:
                        adapter_rejected = True
                        adapter_reject_reason = f"adapter_array_check_failed:{type(e_adapter_arr).__name__}"

                    if not adapter_rejected:
                        sanity_loader = server_align_loader if server_align_loader is not None else server_test_sets
                        try:
                            sanity_batch = next(iter(sanity_loader))
                            if isinstance(sanity_batch, dict):
                                sanity_images = sanity_batch["images"]
                                sanity_texts = sanity_batch.get("texts", None)
                            else:
                                sanity_images = sanity_batch[0]
                                sanity_texts = None
                            model.eval()
                            with torch.no_grad():
                                sanity_logits = model(sanity_images, texts=sanity_texts) if sanity_texts is not None else model(sanity_images)
                            if not torch.isfinite(sanity_logits).all():
                                adapter_rejected = True
                                adapter_reject_reason = "non_finite_forward_after_adapter_agg"
                        except Exception as e_sanity:
                            adapter_rejected = True
                            adapter_reject_reason = f"adapter_sanity_forward_failed:{type(e_sanity).__name__}"

                    if adapter_rejected:
                        # 直接回退到上一轮安全 adapter，拒绝广播本轮坏结果。
                        params_tomodel(
                            model,
                            adapter_params_list,
                            adapter_params_num,
                            adapter_layer_shape,
                            args,
                            adapter_params_list,
                            fallback_list=adapter_params_list,
                        )
                        server_adapter_params = list(adapter_params_list)
                        skip_offsite_align_this_round = True
                        lock.acquire()
                        logging(
                            f"[Server][warn] reject aggregated adapter for this round; reason={adapter_reject_reason}. "
                            f"Fallback to previous safe adapter broadcast.",
                            args,
                        )
                        lock.release()

                    actual_offsite_align_ran = False

                    # 第二步：严格按 FedBiOT，在服务器端只微调 emulator
                    if int(getattr(args, "offsite_align_steps", 0)) > 0 and teacher_model is not None:
                        if skip_offsite_align_this_round:
                            lock.acquire()
                            logging(
                                "[Server][warn] skip offsite alignment this round because decrypted adapter plaintext was sanitized or near the safety threshold.",
                                args,
                            )
                            lock.release()
                        else:
                            model = server_offsite_align(
                                teacher_model=teacher_model,
                                student_model=model,
                                data_loader=server_align_loader if server_align_loader is not None else server_test_sets,
                                device=device,
                                teacher_device=teacher_device,
                                steps=int(getattr(args, "offsite_align_steps", 0)),
                                lr=float(getattr(args, "offsite_align_lr", 1e-4)),
                                kd_alpha=float(getattr(args, "offsite_align_alpha", 0.5)),
                                temperature=float(getattr(args, "offsite_align_temperature", 2.0)),
                            )

                            if bool(getattr(model, "_last_offsite_align_ok", False)):
                                actual_offsite_align_ran = True
                            else:
                                lock.acquire()
                                logging(
                                    f"[Server][warn] offsite alignment rolled back; "
                                    f"reason={getattr(model, '_last_offsite_align_reason', 'unknown')}. "
                                    f"Broadcast adapter-only state for this round.",
                                    args,
                                )
                                lock.release()

                    # 第三步：
                    # 只有在 server 端真实执行了 emulator alignment 时，才广播 round_full。
                    # 若本轮根本没做 alignment，就只广播“完整 adapter 参数”。
                    # 这样可以避免在 offsite alignment 关闭时，把 server 端未更新的 emulator 分支
                    # 反复覆盖回 client，尤其避免 server/client 初始化不一致时把错误继续放大。
                    if actual_offsite_align_ran:
                        round_params_list, _, _ = round_params_tolist(model)
                        plain_params = list(round_params_list)
                        payload_mode = "round_full"
                    else:
                        plain_params = list(server_adapter_params)
                        payload_mode = "full"
                else:
                    # 非 VLM / 非 FedBiOT 路径保持原有逻辑
                    if model_no_delta:
                        payload_mode = "full"
                    else:
                        payload_mode = "delta"

                agg_to_send = {
                    "type": "plain_params",
                    "payload": plain_params,
                    "payload_mode": payload_mode,
                    "t_round": int(t_round),
                }
                server_state["last_safe_agg_to_send"] = {
                    "type": agg_to_send.get("type", "plain_params"),
                    "payload": list(agg_to_send.get("payload", [])),
                    "payload_mode": agg_to_send.get("payload_mode", payload_mode),
                    "t_round": int(agg_to_send.get("t_round", t_round)),
                }
                lock.acquire()
                logging(f"[Server] ESHE decrypt once OK. Broadcast plaintext. t_round={t_round}", args)
                lock.release()



            except Exception as e_dec:

                last_safe = server_state.get("last_safe_agg_to_send", None)
                if isinstance(last_safe, dict) and len(last_safe.get("payload", [])) > 0:
                    agg_to_send = {
                        "type": last_safe.get("type", "plain_params"),
                        "payload": list(last_safe.get("payload", [])),
                        "payload_mode": last_safe.get("payload_mode", "round_full"),
                        "t_round": int(last_safe.get("t_round", int(epoch))),
                    }
                    lock.acquire()
                    logging(
                        f"[Server][warn] ESHE server-side decrypt/plaintext check failed for this round; fallback to last safe broadcast instead of aborting. err={repr(e_dec)}",
                        args,
                    )
                    lock.release()
                else:
                    if isinstance(pp_pre_round_broadcast, dict) and "agg_to_send" in pp_pre_round_broadcast:
                        weights = pp_pre_round_broadcast.get("weights", 1.0)
                        agg_to_send = pp_pre_round_broadcast.get("agg_to_send", agg_to_send)
                        try:
                            pre_payload = list(agg_to_send.get("payload", []))
                            pre_mode = str(agg_to_send.get("payload_mode", "full"))
                            if pre_mode == "round_full":
                                params_tomodel_round(
                                    model,
                                    pre_payload,
                                    pp_pre_round_broadcast.get("params_num", {}),
                                    pp_pre_round_broadcast.get("layer_shape", {}),
                                )
                            else:
                                params_tomodel(
                                    model,
                                    pre_payload,
                                    pp_pre_round_broadcast.get("params_num", {}),
                                    pp_pre_round_broadcast.get("layer_shape", {}),
                                    args,
                                    pre_payload,
                                    fallback_list=pre_payload,
                                )
                        except Exception as rollback_e:
                            logging(
                                f"[Server][warn] ESHE fallback pre-round rollback failed: {repr(rollback_e)}",
                                args,
                            )
                        lock.acquire()
                        logging(
                            f"[Server][warn] ESHE server-side decrypt/plaintext check failed; "
                            f"suppress this aggregate and broadcast pre-round model instead. "
                            f"err={repr(e_dec)}",
                            args,
                        )
                        lock.release()
                    else:
                        lock.acquire()
                        logging(
                            f"[Server][FATAL] ESHE server-side decrypt failed or plaintext check failed. STOP training. err={repr(e_dec)}",
                            args)
                        lock.release()
                        raise RuntimeError(
                            f"ESHE decrypt failed at server. Refuse to broadcast corrupted ciphertext/plaintext. err={repr(e_dec)}"
                        )

        if (
            pp_scheduler_decision is not None
            and not bool(pp_suppress_before_agg)
            and not bool(empty_pp_round)
        ):
            if bool(pp_scheduler_decision.get("release", True)):
                pp_safe_model_snapshot = None
                if "model" in locals() and model is not None:
                    try:
                        if hasattr(model, "round_state_dict"):
                            safe_params, safe_params_num, safe_layer_shape = round_params_tolist(model)
                            safe_payload_mode = "round_full"
                        else:
                            safe_params, safe_params_num, safe_layer_shape = params_tolist(model)
                            safe_payload_mode = "full"
                        pp_safe_model_snapshot = {
                            "payload": list(safe_params),
                            "payload_mode": safe_payload_mode,
                            "params_num": safe_params_num,
                            "layer_shape": safe_layer_shape,
                        }
                    except Exception as safe_snap_e:
                        logging(
                            f"[Server][PP][k-cover][warn] failed to snapshot safe state: {repr(safe_snap_e)}",
                            args,
                        )
                server_state["pp_last_safe_broadcast"] = {
                    "weights": weights,
                    "agg_to_send": agg_to_send,
                    "model_snapshot": pp_safe_model_snapshot,
                    "round": int(epoch) + 1,
                }
            else:
                last_pp_broadcast = server_state.get("pp_last_safe_broadcast", None)
                if isinstance(last_pp_broadcast, dict) and "agg_to_send" in last_pp_broadcast:
                    weights = last_pp_broadcast.get("weights", weights)
                    agg_to_send = last_pp_broadcast.get("agg_to_send", agg_to_send)
                    last_snapshot = last_pp_broadcast.get("model_snapshot", None)
                    if isinstance(last_snapshot, dict) and len(last_snapshot.get("payload", [])) > 0:
                        try:
                            snap_payload = list(last_snapshot.get("payload", []))
                            snap_mode = str(last_snapshot.get("payload_mode", "full"))
                            if snap_mode == "round_full":
                                params_tomodel_round(
                                    model,
                                    snap_payload,
                                    last_snapshot.get("params_num", {}),
                                    last_snapshot.get("layer_shape", {}),
                                )
                            else:
                                params_tomodel(
                                    model,
                                    snap_payload,
                                    last_snapshot.get("params_num", {}),
                                    last_snapshot.get("layer_shape", {}),
                                    args,
                                    snap_payload,
                                    fallback_list=snap_payload,
                                )
                        except Exception as rollback_e:
                            logging(
                                f"[Server][PP][k-cover][warn] safe-state rollback failed: {repr(rollback_e)}",
                                args,
                            )
                    logging(
                        f"[Server][PP][k-cover] round={int(epoch) + 1} "
                        f"action={pp_scheduler_decision.get('action')} "
                        f"fallback_round={last_pp_broadcast.get('round')}",
                        args,
                    )
                else:
                    if isinstance(pp_pre_round_broadcast, dict) and "agg_to_send" in pp_pre_round_broadcast:
                        weights = pp_pre_round_broadcast.get("weights", 1.0)
                        agg_to_send = pp_pre_round_broadcast.get("agg_to_send", agg_to_send)
                        try:
                            pre_payload = list(agg_to_send.get("payload", []))
                            pre_mode = str(agg_to_send.get("payload_mode", "full"))
                            if pre_mode == "round_full":
                                params_tomodel_round(
                                    model,
                                    pre_payload,
                                    pp_pre_round_broadcast.get("params_num", {}),
                                    pp_pre_round_broadcast.get("layer_shape", {}),
                                )
                            else:
                                params_tomodel(
                                    model,
                                    pre_payload,
                                    pp_pre_round_broadcast.get("params_num", {}),
                                    pp_pre_round_broadcast.get("layer_shape", {}),
                                    args,
                                    pre_payload,
                                    fallback_list=pre_payload,
                                )
                        except Exception as rollback_e:
                            logging(
                                f"[Server][PP][k-cover][warn] pre-round rollback failed: {repr(rollback_e)}",
                                args,
                            )
                        logging(
                            f"[Server][PP][k-cover] round={int(epoch) + 1} "
                            f"action={pp_scheduler_decision.get('action')} "
                            f"fallback=pre_round_state",
                            args,
                        )
                    else:
                        logging(
                            f"[Server][PP][k-cover][warn] round={int(epoch) + 1} "
                            f"unsafe and no previous safe broadcast is available; "
                            f"fallback to current aggregate because no pre-round snapshot exists.",
                            args,
                        )

        for out_q in queues:
            # mp.Queue.empty() 在多进程下不可靠，会导致 get()/put() 卡死
            # 这里用 get_nowait() 把队列彻底清空，确保后续 put 不会因为 maxsize=1 阻塞
            try:
                while True:
                    out_q.get_nowait()
            except queue.Empty:
                pass
            except Exception:
                pass

            # put 也给一个 timeout，避免极端情况下阻塞
            server_state["pp_last_client_broadcast"] = {
                "weights": weights,
                "agg_to_send": agg_to_send,
                "round": int(epoch) + 1,
            }
            try:
                out_q.put([weights, agg_to_send], block=True, timeout=5)
            except queue.Full:
                # 再兜底一次：尝试清一下然后非阻塞 put
                try:
                    out_q.get_nowait()
                except Exception:
                    pass
                try:
                    out_q.put_nowait([weights, agg_to_send])
                except Exception:
                    pass

        # [FIX][KDC round sync]
        # 客户端在 ipc_event.set() 后会立刻进入下一轮训练并上传更新。
        # 因此必须在释放客户端之前，为下一轮提前生成 KDC commitment；
        # 否则客户端下一轮上传时只能复用旧 commitment，服务端会在认证阶段全部 drop。
        #
        # 当前仅在未开启客户端选择时提前启动。若开启 isSelection=True，下一轮参与集合需要等选客结果，
        # 应在选客完成后再启动对应参与集合的 KDC round。
        if int(epoch) < int(n_epochs) - 1 and not bool(getattr(args, "isSelection", False)):
            _write_next_pp_task_sidecar(args, int(epoch) + 2)
            next_kdc_t = int(epoch) + 2
            if int(server_state.get("prestarted_kdc_t", -1)) != next_kdc_t:
                kdc_start_round_from_file(
                    args,
                    kwargs_IPC,
                    server_state,
                    t_map=server_state.get("t_map", None)
                )
                server_state["prestarted_kdc_t"] = next_kdc_t
                logging(f"[Server][KDC] prestarted next round commitment t={next_kdc_t} before releasing clients", args)

        # The aggregated content has been sent and can be read by the client
        ipc_event.set()  # 置位“聚合已完成、可读取”的事件，让客户端知道可以来拿聚合结果了。
        round_until_broadcast_time = round(time.time() - round_e2e_begin, 2)

        # === 每轮训练耗时统计口径（辅助指标） ===
        # 这里保留“纯本地训练时间”统计：
        # 从“客户端已完成上一轮下发明文的加载与参数更新”之后，
        # 到“当前轮本地 train_epoch(...) 结束”为止。
        # 该指标不包含后续的加密上传、服务端聚合/广播、本地测试精度回传、MinHash 选端等流程。
        # 服务端仍然取各客户端该耗时的最大值作为当前轮 train-only 时间，再按轮累计。
        # [PATCH] Read train-only round_time from sidecar files, not from acc/loss pipe.
        # This keeps timing metrics while preventing acc/loss message misalignment.
        if args.enc and os.environ.get("FEDPHE_TIME_SIDECAR", "1") == "1":
            time_dir = os.environ.get("FEDPHE_TIME_DIR", "logs/round_time_sidecar")
            round_elapsed_list = []
            missing_time_clients = []
            for _cid in range(n_clients):
                _fn = os.path.join(time_dir, f"round_{int(epoch)}_client_{int(_cid)}.json")
                try:
                    with open(_fn, "r", encoding="utf-8") as _f:
                        _msg = json.load(_f)
                    if isinstance(_msg, dict) and _msg.get("type") == "round_time" and int(_msg.get("epoch", -1)) == int(epoch):
                        round_elapsed_list.append(float(_msg.get("elapsed", 0.0)))
                    else:
                        missing_time_clients.append(_cid)
                except Exception:
                    missing_time_clients.append(_cid)
        
            round_time_cost = round(max(round_elapsed_list), 2) if round_elapsed_list else 0.0
            if missing_time_clients:
                lock.acquire()
                logging(f"[Server][time][sidecar][warn] epoch={epoch} missing_or_bad_clients={missing_time_clients}", args)
                lock.release()
            lock.acquire()
            logging(f"[Server][time][sidecar] epoch={epoch} train_only_round={round_time_cost}s reports={len(round_elapsed_list)}/{n_clients}", args)
            lock.release()
        
        # Legacy pipe-based round_time. Keep disabled by default because it shares pipe with acc/loss.
        elif args.enc and os.environ.get("FEDPHE_SEND_ROUND_TIME", "0") == "1":
            round_time_rec = {}
            round_time_threads = []
            round_time_timeout_s = getattr(args, "round_time_timeout_s", None)
            if round_time_timeout_s is None:
                if args.dataset in VLM_DATASETS:
                    round_time_timeout_s = 3600
                else:
                    round_time_timeout_s = 600
            round_time_timeout_s = int(round_time_timeout_s)

            # 现在 round_time 由“所有客户端”发送，因为所有客户端每轮都会先执行本地训练；
            # self_flag 只控制是否上传参与聚合，不再控制是否训练。
            #
            # 因此这里必须对全部 n_clients 收取 round_time。
            # 如果仍只对 recv_targets 收，未被选中客户端发出的 round_time 会滞留在 pipe 中，
            # 后续服务端在收 acc 时就可能先读到 round_time，导致消息错位。
            round_time_targets = list(range(n_clients))
            for idx in round_time_targets:
                if recv_time_list[idx] == 0:
                    client_pipe = send_pipes[idx]
                    thread = Thread(target=recv_round_time,
                                    args=(idx, client_pipe, recv_time_list, round_time_rec, round_time_timeout_s))
                    round_time_threads.append(thread)
                    thread.start()

            for thread in round_time_threads:
                thread.join(timeout=round_time_timeout_s + 5)

            round_elapsed_list = []
            for cli_key, msg in round_time_rec.items():
                if isinstance(msg, dict) and msg.get("type") == "round_time":
                    try:
                        round_elapsed_list.append(float(msg.get("elapsed", 0.0)))
                    except Exception:
                        lock.acquire()
                        logging(f"[Server][time][warn] malformed round_time from client{cli_key}: {repr(msg)}", args)
                        lock.release()
                elif isinstance(msg, dict) and ("error" in msg):
                    lock.acquire()
                    logging(
                        f"[Server][time][warn] client {cli_key} failed to report round_time: {msg.get('error')} {msg.get('detail', '')}",
                        args)
                    lock.release()
                else:
                    lock.acquire()
                    logging(
                        f"[Server][time][warn] unexpected round_time msg from client{cli_key}: type={type(msg).__name__}, preview={str(msg)[:200]}",
                        args)
                    lock.release()

            round_time_cost = round(max(round_elapsed_list), 2) if round_elapsed_list else 0.0
        else:
            # 明文场景下仍沿用服务端 wall-clock 近似统计。
            # 若后面也希望明文模式完全对齐客户端口径，可以按同样方式补一个 round_time ack。
            now_ts = time.time()
            round_time_cost = round(now_ts - last_plain_round_end, 2)
            last_plain_round_end = now_ts

        cumulative_train_time = round(cumulative_train_time + round_time_cost, 2)
        train_time_list.append(cumulative_train_time)
        print("time(train_only_cumulative):{}s".format(cumulative_train_time))

        eval_begin = time.time()

        eval_interval = max(1, int(getattr(args, "eval_interval", 1)))
        do_eval = ((int(epoch) % eval_interval) == 0) or (int(epoch) == int(args.epochs) - 1)

        # 收集精度与损失（加密：客户端回报；明文：服务端自测）
        if not do_eval:
            if len(accuracy_list) > 0:
                accuracy_list.append(accuracy_list[-1])
            else:
                accuracy_list.append(0.0)
            if len(loss_list) > 0:
                loss_list.append(loss_list[-1])
            else:
                loss_list.append(0.0)

            lock.acquire()
            logging(
                f"[Server][eval] skipped full evaluation at epoch={epoch}; "
                f"eval_interval={eval_interval}. Final round is always evaluated.",
                args,
            )
            lock.release()
        elif args.enc == True:  # 加密场景：服务端没有明文模型/数据，通常让客户端各自评测并回报 (id, acc, loss)。
            acc_rec = {}  # 收集客户端回报（key=client idx，value=[rank, acc, loss] 或 error dict）
            threads = []  # 接收线程列表
            # 客户端评测+回传的最长等待时间（秒）。
            # 你当前的 ESHE+EP 解包（EP_DcdUnpk）在 n=32768、p_bits≈460 时非常耗时，
            # 20 个客户端并行会显著放大耗时；600s 经常不够，会导致整轮 acc 全部超时。
            # 这里做一个更稳妥的默认值：
            #   - ESHE(topk+batch+ckks) 默认 3600s
            #   - 其他场景默认 600s
            # 如果你在 args 里额外提供了 acc_timeout_s，则尊重你的设置。
            acc_timeout_s = getattr(args, "acc_timeout_s", None)
            if acc_timeout_s is None:
                if bool(getattr(args, "enc", False)) and (getattr(args, "algorithm", "") == "ckks") \
                        and bool(getattr(args, "isBatch", False)) and (getattr(args, "isSpars", "") == "topk"):
                    acc_timeout_s = 3600
                else:
                    acc_timeout_s = 600
            acc_timeout_s = int(acc_timeout_s)

            for idx in range(n_clients):
                if recv_acc_list[idx] == 0:
                    client_pipe = send_pipes[idx]
                    thread = Thread(target=recv_acc,
                                    args=(idx, client_pipe, recv_acc_list, acc_rec, acc_timeout_s))
                    threads.append(thread)
                    thread.start()

            # 等待所有接收线程结束（每个线程内部有 pipe.poll(timeout) 的超时保护）
            for thread in threads:
                thread.join(timeout=acc_timeout_s + 5)

            acc_epoch_list = []
            loss_epoch_list = []
            acc_weights = 0.0
            epoch_acc = 0
            epoch_loss = 0

            ok_cnt = 0
            fail_cnt = 0

            # 用 items() 保留 client idx，便于定位哪个客户端失败
            for cli_key, msg in acc_rec.items():
                # 正常情况：客户端发送 [rank, acc, loss]
                if isinstance(msg, (list, tuple)) and len(msg) >= 3:
                    try:
                        c_id = int(msg[0])
                        acc = float(msg[1])
                        loss = float(msg[2])
                    except Exception:
                        fail_cnt += 1
                        lock.acquire()
                        logging(f"[Server][acc][warn] malformed acc msg from client{cli_key}: {repr(msg)}", args)
                        lock.release()
                        continue

                    if c_id < 0 or c_id >= len(test_weights):
                        fail_cnt += 1
                        lock.acquire()
                        logging(f"[Server][acc][warn] client id out of range: c_id={c_id}, msg={repr(msg)}", args)
                        lock.release()
                        continue

                    ok_cnt += 1
                    w = float(test_weights[c_id])
                    acc_weights += w
                    acc_epoch_list.append(acc * w)
                    loss_epoch_list.append(loss * w)

                # 异常情况：recv_acc 捕获到 Timeout/EOFError/Exception，会写 dict
                elif isinstance(msg, dict) and ("error" in msg):
                    fail_cnt += 1
                    lock.acquire()
                    cid = msg.get("rank", cli_key)
                    detail = msg.get("detail", "")
                    logging(f"[Server][acc][warn] client {cid} failed to report acc: {msg.get('error')} {detail}", args)
                    lock.release()
                    continue

                # 其它未知格式
                else:
                    fail_cnt += 1
                    lock.acquire()
                    logging(
                        f"[Server][acc][warn] unexpected acc msg from client{cli_key}: type={type(msg).__name__}, preview={str(msg)[:200]}",
                        args)
                    lock.release()
                    continue

            # 计算加权平均，避免除零
            if acc_weights > 0:
                epoch_acc = round(float(np.sum(np.array(acc_epoch_list))) / acc_weights, 2)
                epoch_loss = round(float(np.sum(np.array(loss_epoch_list))) / acc_weights, 2)
            else:
                lock.acquire()
                logging(
                    f"[Server][acc][warn] no valid acc reports this epoch. ok={ok_cnt}, fail={fail_cnt}, keys={list(acc_rec.keys())}",
                    args)
                lock.release()
                epoch_acc = 0
                epoch_loss = 0

            # save each epoch accuracy
            accuracy_list.append(epoch_acc)
            loss_list.append(epoch_loss)

            # 加锁打印本轮汇总指标。
            lock.acquire()
            logging("***********Server epoch {}, Clients accuracy:{}, loss:{}%***********\n".format(epoch, epoch_acc,
                                                                                                    epoch_loss), args)
            lock.release()
        else:
            server_acc, server_loss = test_epoch(model, device, server_test_sets)
            accuracy_list.append(server_acc)
            loss_list.append(server_loss)
            lock.acquire()
            logging("***********Server epoch {}, Clients accuracy:{}%***********\n".format(epoch, server_acc), args)
            lock.release()

        round_eval_time = round(time.time() - eval_begin, 2)

        t_map_next = {}
        for _cid in recv_targets:
            if recv_list[_cid] != 0:
                continue
            if _cid not in rec:
                continue
            _msg = rec[_cid]
            try:
                auth = _msg[-1] if isinstance(_msg[-1], dict) else None
                if auth and "t_next" in auth:
                    t_map_next[int(_cid)] = int(auth["t_next"])
            except Exception:
                continue

        if not t_map_next:
            server_state.pop("t_map", None)

        # 开启选端：收集 LSH 草图并生成下轮参与者
        selection_begin = time.time()
        skip_cluster_selection = False
        if args.isSelection and int(epoch) < int(getattr(args, 'selection_warmup_rounds', 0)):
            client_selected = list(range(n_clients))
            rep_num = [1] * n_clients
            new_weights = [float(train_weights[i]) for i in client_selected]
            round_hash_wait_time = 0.0
            round_selection_time = round(time.time() - selection_begin, 2)
            skip_cluster_selection = True

            # 关键修复：
            # warmup 虽然“不做聚类筛选”，但依然属于“本轮已经完成选端结果生成”。
            # 因此必须像正常选端一样：
            # 1) 把下一轮 selected 文件写出去；
            # 2) set e_server 唤醒所有正在等待 selection result 的客户端。
            selected_file = os.path.join(args.data_dir, args.dataset + 'selected')
            with open(selected_file, "wb") as f:
                clients_bytes = pickle.dumps([client_selected, new_weights])
                f.write(clients_bytes)

            _write_next_pp_task_sidecar(args, int(epoch) + 2)
            e_server.set()

            if t_map_next:
                server_state["t_map"] = t_map_next

            lock.acquire()
            logging(
                f"[Server][selection] warmup active: epoch={epoch}, "
                f"selection_warmup_rounds={int(getattr(args, 'selection_warmup_rounds', 0))}, "
                f"select all {n_clients} clients.",
                args,
            )
            lock.release()
        if args.isSelection and not skip_cluster_selection:
            selection_fallback_pending = False
            selection_fallback_reason = ""
            client_selected = list(range(n_clients))
            rep_num = [1] * n_clients
            new_weights = [float(train_weights[i]) for i in client_selected]
            # 开启选端：收集每个客户端的 LSH 草图并生成下轮参与者
            # 注意：multiprocessing.Queue.empty() 在多进程下不可靠，因此这里用 get(timeout) 循环收集
            weights_clusters = [weight for weight in train_weights]
            weights_client = [weight for weight in train_weights]

            hash_map = {}
            # Hash sketch generation happens on the client after it receives the aggregated
            # global weights (decrypt + load + eval + sketch). Under encryption this can
            # easily exceed 60s, so scale the wait budget with sim_len.
            max_wait_s = float(
                getattr(args, 'selection_timeout_s', max(60, int(3 * getattr(args, 'sim_len', 200)))))
            # VLM 单机串行环境下，客户端 eval + minHash 往往明显超过 5s。
            # 若这里过早因为“空闲 5s”退出，就只会拿到前几个客户端的 hash，
            # 随后在一个不完整子集上做聚类，导致下一轮稳定偏向同一个客户端。
            idle_wait_cfg = float(getattr(args, 'selection_idle_timeout_s', 0))
            idle_wait_s = max(idle_wait_cfg, min(30.0, max(8.0, max_wait_s / 6.0)))
            collect_start = time.time()
            last_recv = time.time()

            expected_hash_round = int(epoch + 1)
            hash_dir = os.path.join(args.data_dir, "selection_hashes")
            hash_file_map = {
                cid: os.path.join(hash_dir, f"{args.dataset}_r{expected_hash_round}_c{cid}.pkl")
                for cid in range(n_clients)
            }

            while len(hash_map) < n_clients:
                now = time.time()
                if (now - collect_start) >= max_wait_s:
                    break
                if len(hash_map) > 0 and (now - last_recv) >= idle_wait_s:
                    break

                try:
                    id_hash = hash_queue.get(timeout=0.5)
                    if not isinstance(id_hash, (list, tuple)) or len(id_hash) < 2:
                        continue

                    cid = int(id_hash[0])
                    if cid < 0 or cid >= n_clients:
                        continue

                    round_tag = None
                    if len(id_hash) >= 3 and isinstance(id_hash[1], (int, np.integer)):
                        round_tag = int(id_hash[1])
                        sketch = id_hash[2]
                    else:
                        sketch = id_hash[1]

                    # 若带轮次标签，则只接收“当前轮”的 hash；旧轮残留直接丢弃。
                    if round_tag is not None and round_tag != expected_hash_round:
                        continue

                    # Defensive: if a scalar slips through (e.g., round index), ignore it.
                    if isinstance(sketch, (int, float, np.integer, np.floating)):
                        continue

                    if isinstance(sketch, np.ndarray):
                        sketch = sketch.tolist()
                    elif not isinstance(sketch, list):
                        try:
                            sketch = list(sketch)
                        except Exception:
                            continue

                    hash_map[cid] = sketch
                    last_recv = time.time()

                    # queue 收到后，对应 sidecar 文件若存在则顺手删除，避免旧文件残留。
                    try:
                        if cid in hash_file_map and os.path.exists(hash_file_map[cid]):
                            os.remove(hash_file_map[cid])
                    except OSError:
                        pass

                except queue.Empty:
                    loaded_from_file_now = False

                    # queue 暂时拿不到时，主动扫描 client 侧落盘的 sidecar 文件。
                    # 这样即使 multiprocessing.Queue 在 spawn + VLM 多进程环境下投递失败/延迟，
                    # server 也不会出现“客户端都活着，但 180 秒一个 hash 都收不到”的情况。
                    for missing_cid in range(n_clients):
                        if missing_cid in hash_map:
                            continue

                        hash_file = hash_file_map[missing_cid]
                        if not os.path.exists(hash_file):
                            continue

                        try:
                            with open(hash_file, "rb") as f:
                                payload = pickle.load(f)

                            if not isinstance(payload, dict):
                                continue

                            file_round = int(payload.get("round", -1))
                            if file_round != expected_hash_round:
                                continue

                            sketch = payload.get("sketch", None)
                            if sketch is None:
                                continue

                            if isinstance(sketch, np.ndarray):
                                sketch = sketch.tolist()
                            elif not isinstance(sketch, list):
                                try:
                                    sketch = list(sketch)
                                except Exception:
                                    continue

                            hash_map[int(missing_cid)] = sketch
                            loaded_from_file_now = True

                            try:
                                os.remove(hash_file)
                            except OSError:
                                pass

                        except Exception as e:
                            lock.acquire()
                            logging(
                                f"[Server][selection][warn] failed to load hash sidecar for client {missing_cid}: "
                                f"{type(e).__name__}: {repr(e)}",
                                args
                            )
                            lock.release()

                    if loaded_from_file_now:
                        last_recv = time.time()

                    continue
                except Exception as e:
                    lock.acquire()
                    logging(f"[Server][selection][warn] failed to read hash_queue: {type(e).__name__}: {repr(e)}",
                            args)
                    lock.release()
                    continue

            cache_hash_map = server_state.get("last_hash_map", {}) or {}
            # Keep the previous-round sketches before last_hash_map is overwritten below.
            # v1.0 uses these adjacent-round sketches to compute p_sk.
            prev_hash_map_for_weight = {}
            try:
                prev_hash_map_for_weight = {
                    int(cid): (val.tolist() if isinstance(val, np.ndarray) else list(val))
                    for cid, val in (cache_hash_map or {}).items()
                }
            except Exception:
                prev_hash_map_for_weight = {}
            filled_from_cache = []

            if len(hash_map) < n_clients and cache_hash_map:
                for cid in range(n_clients):
                    if cid in hash_map or cid not in cache_hash_map:
                        continue

                    cached_sketch = cache_hash_map[cid]
                    if isinstance(cached_sketch, np.ndarray):
                        cached_sketch = cached_sketch.tolist()
                    elif not isinstance(cached_sketch, list):
                        try:
                            cached_sketch = list(cached_sketch)
                        except Exception:
                            continue

                    hash_map[cid] = cached_sketch
                    filled_from_cache.append(cid)

            if len(hash_map) > 0:
                server_state["last_hash_map"] = {
                    int(cid): (hash_map[cid].tolist() if isinstance(hash_map[cid], np.ndarray) else list(hash_map[cid]))
                    for cid in hash_map.keys()
                }

            # 只统计“实际等待了多久”，不把 max_wait_s=180 这种预算时间直接记入实验结果。
            round_hash_wait_time = round(time.time() - collect_start, 2)

            # FedPHE 论文 Algorithm 3 默认是收齐所有客户端 sketch 后再聚类。
            # 这里若只用部分客户端 hash 做聚类，会把“谁先把 hash 发到队列里”误当成选择依据。
            min_hash_ratio = float(getattr(args, 'selection_min_hash_ratio', 1.0))
            min_required = n_clients if min_hash_ratio >= 1.0 else max(2, int(np.ceil(min_hash_ratio * n_clients)))

            lock.acquire()
            logging(
                f"[Server][selection] read_round={int(expected_hash_round)}, "
                f"found_hashes={len(hash_map)}/{n_clients}, from_cache={len(filled_from_cache)}",
                args,
            )
            lock.release()

            if len(hash_map) < min_required:
                missing = [i for i in range(n_clients) if i not in hash_map]
                waited_total = time.time() - collect_start
                waited_idle = time.time() - last_recv
                selection_fallback_pending = True
                selection_fallback_reason = (
                    f"hash_coverage {len(hash_map)}/{n_clients} < min_required={min_required}"
                )
                lock.acquire()
                logging(
                    f"[Server][selection][warn] only got {len(hash_map)}/{n_clients} client hashes; "
                    f"waited_total={waited_total:.1f}s, waited_since_last_recv={waited_idle:.1f}s, "
                    f"max_wait_s={max_wait_s:.1f}s, idle_wait_s={idle_wait_s:.1f}s. "
                    f"hash coverage < min_required={min_required}, fallback to select all. "
                    f"missing={missing[:20]}{'...' if len(missing) > 20 else ''}",
                    args)
                lock.release()
                client_selected = list(range(n_clients))
                rep_num = [1] * n_clients
                new_weights = [float(train_weights[i]) for i in client_selected]
                lock.acquire()
                logging(
                    f"[Server][selection][fallback] fallback_reason={selection_fallback_reason}; "
                    "client_selected unavailable, fallback to all clients",
                    args,
                )
                lock.release()
                tmp_len_clusters.append(len(client_selected))

                round_weight_map = {int(i): float(train_weights[i]) for i in range(n_clients)}
                selected_file = os.path.join(args.data_dir, args.dataset + 'selected')
                with open(selected_file, "wb") as f:
                    clients_bytes = pickle.dumps([client_selected, new_weights])
                    f.write(clients_bytes)

                _write_next_pp_task_sidecar(args, int(epoch) + 2)
                e_server.set()
                round_selection_time = round(time.time() - selection_begin, 2)
                if t_map_next:
                    t_map_next = {cid: t_map_next[cid] for cid in client_selected if cid in t_map_next}
                    server_state["t_map"] = t_map_next
            else:
                if len(hash_map) >= min_required:
                    if filled_from_cache:
                        lock.acquire()
                        logging(
                            f"[Server][selection][info] filled {len(filled_from_cache)} missing client hashes from cache: "
                            f"{filled_from_cache[:20]}{'...' if len(filled_from_cache) > 20 else ''}",
                            args
                        )
                        lock.release()

                    available_ids = sorted(int(i) for i in hash_map.keys())
                    hash_list = [hash_map[i] for i in available_ids]
                    local_train_weights = [float(train_weights[i]) for i in available_ids]
                    local_cluster_weights = [float(train_weights[i]) for i in available_ids]

                    try:
                        hash_mat = np.asarray(hash_list, dtype=np.float64)
                        if hash_mat.ndim == 1:
                            hash_mat = hash_mat.reshape(-1, 1)

                        hash_mat = np.nan_to_num(hash_mat, nan=0.0, posinf=0.0, neginf=0.0)
                        unique_hash_rows = np.unique(hash_mat, axis=0)
                        if unique_hash_rows.shape[0] <= 1:
                            raise RuntimeError(
                                "degenerate client hash sketches: all rows are identical after finite cleanup"
                            )

                        # 与原始 FedPHE-main 保持一致：
                        # 不再按“更快”优先挑代表客户端，而是回到簇内按 train_weight 选代表。
                        # 同时取消 warmup / min-clients 稳定化回退。
                        local_selected, local_rep_num = client_selection(
                            hash_mat,
                            len(available_ids),
                            local_train_weights,
                            local_cluster_weights,
                            gamma=float(getattr(args, 'selection_gamma', 1.0)),
                            priority_scores=None,
                            min_k=max(1, int(getattr(args, 'selection_min_clients', 1))),
                        )
                        if (not isinstance(local_selected, (list, tuple))) or len(local_selected) == 0:
                            raise RuntimeError(f"invalid selected clients: {repr(local_selected)}")

                        client_selected = [int(available_ids[int(i)]) for i in local_selected]

                        min_selected_clients = int(getattr(args, 'selection_min_clients', 0))
                        if min_selected_clients > 0 and len(client_selected) < min_selected_clients:
                            raise RuntimeError(
                                f"selected client count {len(client_selected)} < selection_min_clients={min_selected_clients}"
                            )

                        rep_num = [1] * n_clients
                        for local_idx, global_cid in enumerate(available_ids):
                            rep_num[global_cid] = int(local_rep_num[local_idx])

                        pick_cnt = server_state.get("selection_pick_cnt", {}) or {}
                        for cid in client_selected:
                            cid = int(cid)
                            pick_cnt[cid] = int(pick_cnt.get(cid, pick_cnt.get(str(cid), 0))) + 1
                        server_state["selection_pick_cnt"] = pick_cnt

                        cluster_sizes = [int(local_rep_num[int(i)]) for i in local_selected]
                        logging(
                            f"[Server][selection] cluster_count={len(client_selected)}, "
                            f"cluster_sizes={cluster_sizes}, selected_clients={client_selected}",
                            args,
                        )
                        logging(
                            "Num:{} ,Next round Selected clients:{}".format(
                                len(client_selected), client_selected
                            ),
                            args
                        )
                        tmp_len_clusters.append(len(client_selected))

                        raw_cluster_weights = [float(local_cluster_weights[int(i)]) for i in local_selected]

                        def _sketch_similarity(a, b):
                            try:
                                aa = np.asarray(a, dtype=np.float64).reshape(-1)
                                bb = np.asarray(b, dtype=np.float64).reshape(-1)
                                L = int(min(aa.size, bb.size))
                                if L <= 0:
                                    return None
                                aa = aa[:L]
                                bb = bb[:L]
                                finite = np.isfinite(aa) & np.isfinite(bb)
                                if int(np.sum(finite)) <= 0:
                                    return None
                                return float(np.mean(aa[finite] == bb[finite]))
                            except Exception:
                                return None

                        if os.environ.get("FEDPHE_UNIFORM_SELECTED_WEIGHTS", "0") == "1":
                            # Diagnostic ablation: use uniform partial weights over selected representatives.
                            new_weights = [1.0 / float(len(client_selected)) for _ in client_selected]
                            js_pairs = [(int(cid), None) for cid in client_selected]
                        else:
                            # v1.0 partial aggregation weight:
                            #   p_sk = softmax(- beta * JS_c^t),
                            # where JS_c^t is adjacent-round sketch similarity.
                            beta_w = float(getattr(args, 'selection_weight_beta', 1.0))
                            js_vals = []
                            js_pairs = []
                            missing_prev = False
                            for cid in client_selected:
                                cid_i = int(cid)
                                js_val = _sketch_similarity(
                                    prev_hash_map_for_weight.get(cid_i, None),
                                    hash_map.get(cid_i, None),
                                )
                                if js_val is None:
                                    missing_prev = True
                                js_vals.append(js_val)
                                js_pairs.append((cid_i, js_val))

                            if missing_prev or len(js_vals) == 0:
                                new_weights = [1.0 / float(len(client_selected)) for _ in client_selected]
                            else:
                                logits = np.asarray([-float(beta_w) * float(v) for v in js_vals], dtype=np.float64)
                                logits = logits - float(np.max(logits))
                                vals = np.exp(logits)
                                den = float(np.sum(vals))
                                if den > 0.0 and np.isfinite(den):
                                    new_weights = [float(v / den) for v in vals]
                                else:
                                    new_weights = [1.0 / float(len(client_selected)) for _ in client_selected]

                        logging(
                            f"[Server][selection][partial-weights] next_round="
                            f"{[(int(cid), round(float(w), 6)) for cid, w in zip(client_selected, new_weights)]} "
                            f"beta={float(getattr(args, 'selection_weight_beta', 1.0)):.4f} "
                            f"JS={[(int(cid), None if js is None else round(float(js), 6)) for cid, js in js_pairs]}",
                            args,
                        )

                        selection_fallback_pending = False
                    except Exception as e:
                        selection_fallback_pending = True
                        selection_fallback_reason = f"client_selection_failed {type(e).__name__}: {repr(e)}"
                        lock.acquire()
                        logging(
                            f"[Server][selection][warn] {selection_fallback_reason}. fallback to select all.",
                            args
                        )
                        lock.release()
                        client_selected = list(range(n_clients))
                        rep_num = [1] * n_clients
                        new_weights = [float(train_weights[i]) for i in client_selected]
                        tmp_len_clusters.append(len(client_selected))

                # 关键修复：
                # new_weights 是“下一轮被选中代表客户端真正应使用的上传权重”；
                # server 侧也必须同步保存，供下一轮聚合/解密时作为 weights_client 使用。
                try:
                    if (not isinstance(client_selected, (list, tuple))) or len(client_selected) == 0:
                        raise RuntimeError("empty_or_invalid_client_selected")
                    client_selected = [int(cid) for cid in client_selected]
                    if (not isinstance(new_weights, (list, tuple))) or len(new_weights) != len(client_selected):
                        raise RuntimeError("new_weights_missing_or_length_mismatch")
                    new_weights = [float(w) for w in new_weights]
                except Exception:
                    client_selected = list(range(n_clients))
                    rep_num = [1] * n_clients
                    new_weights = [float(train_weights[i]) for i in client_selected]
                    selection_fallback_pending = True
                    selection_fallback_reason = "final_selection_validation_failed"

                if selection_fallback_pending:
                    lock.acquire()
                    logging(
                        f"[Server][selection][fallback] fallback_reason={selection_fallback_reason}; "
                        "client_selected unavailable, fallback to all clients",
                        args,
                    )
                    lock.release()

                round_weight_map = {int(i): float(train_weights[i]) for i in range(n_clients)}
                for _idx, _cid in enumerate(client_selected):
                    round_weight_map[int(_cid)] = float(new_weights[_idx])

                lock.acquire()
                logging(
                    f"[Server][selection][weights] next_round="
                    f"{[(int(cid), round(float(round_weight_map[int(cid)]), 6)) for cid in client_selected]}",
                    args,
                )
                lock.release()

                selected_file = os.path.join(args.data_dir, args.dataset + 'selected')
                with open(selected_file, "wb") as f:
                    clients_bytes = pickle.dumps([client_selected, new_weights])
                    f.write(clients_bytes)

                _write_next_pp_task_sidecar(args, int(epoch) + 2)
                e_server.set()
                round_selection_time = round(time.time() - selection_begin, 2)
                if t_map_next:
                    t_map_next = {cid: t_map_next[cid] for cid in client_selected if cid in t_map_next}
                    server_state["t_map"] = t_map_next
        else:
            # [PATCH] 未启用选端：直接保存
            if t_map_next:
                server_state["t_map"] = t_map_next
            round_selection_time = 0.0
            round_hash_wait_time = 0.0

        round_e2e_time = round(time.time() - round_e2e_begin, 2)
        cumulative_e2e_time = round(cumulative_e2e_time + round_e2e_time, 2)
        cumulative_until_broadcast_time = round(cumulative_until_broadcast_time + round_until_broadcast_time, 2)

        round_e2e_time_list.append(round_e2e_time)
        cumulative_e2e_time_list.append(cumulative_e2e_time)
        round_until_broadcast_time_list.append(round_until_broadcast_time)
        cumulative_until_broadcast_time_list.append(cumulative_until_broadcast_time)
        round_eval_time_list.append(round_eval_time)
        round_selection_time_list.append(round_selection_time)
        round_hash_wait_time_list.append(round_hash_wait_time)

        lock.acquire()
        logging(
            "[Server][time] epoch={} train_only_round={}s, train_only_cumulative={}s, round_e2e={}s, cumulative_e2e={}s, until_broadcast={}s, cumulative_until_broadcast={}s, eval={}s, selection_total={}s, hash_wait_actual={}s".format(
                epoch,
                round_time_cost,
                cumulative_train_time,
                round_e2e_time,
                cumulative_e2e_time,
                round_until_broadcast_time,
                cumulative_until_broadcast_time,
                round_eval_time,
                round_selection_time,
                round_hash_wait_time,
            ),
            args
        )
        lock.release()

        logging(f'[Server] round {epoch} end.', args)

    # 关键修复：
    # 训练主流程结束后，不要把事件 clear 掉；相反，应主动 set 一次，唤醒所有仍在等待中的客户端，
    # 让它们看到 flag=True 后正常退出。
    #
    # 之前这里的 e_server.clear() 会造成竞争条件：
    # - 最后一轮 server 刚 set 完 e_server
    # - 紧接着 server end 又 clear 掉
    # - 部分 client 还没来得及从 wait() 醒来，于是误判成 timeout
    flag.value = True
    ipc_event.set()
    e_server.set()

    if args.enc and args.cipher_count:
        logging("Total ciphertext size: {} bytes, size list: {}.".format(total_ciphertext_size, cipher_size_list), args)
    logging("Accuracy list: {}%.".format(accuracy_list), args)
    logging("Loss list:{}".format(loss_list), args)
    logging("train-only cumulative time list:{}s".format(train_time_list), args)
    logging("round e2e time list:{}s".format(round_e2e_time_list), args)
    logging("cumulative e2e time list:{}s".format(cumulative_e2e_time_list), args)
    logging("round until-broadcast time list:{}s".format(round_until_broadcast_time_list), args)
    logging("cumulative until-broadcast time list:{}s".format(cumulative_until_broadcast_time_list), args)
    logging("round eval time list:{}s".format(round_eval_time_list), args)
    logging("round selection total time list:{}s".format(round_selection_time_list), args)
    logging("round hash-wait actual time list:{}s".format(round_hash_wait_time_list), args)
    logging("Participate list: {}.".format(participation_list), args)
    logging("tmp_len_clusters:{}".format(tmp_len_clusters), args)

    # ===== [FIX] 通知 KDC 进程退出 =====
    # 根因：KDC 的主循环是 while True: req = kdc_server_q.get()，
    # 如果 server 结束后不发 shutdown，KDC 会永远阻塞在 .get() 上，
    # 导致 fed.py 的 p.join() 永远等不到 KDC 进程退出，程序整体挂死。
    try:
        kdc_server_q = kwargs_IPC.get('kdc_server_q')
        if kdc_server_q is not None:
            kdc_server_q.put({"op": "shutdown"})
    except Exception:
        pass

    return

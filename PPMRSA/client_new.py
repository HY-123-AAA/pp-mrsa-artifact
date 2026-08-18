import traceback

import os  # 导入 os 模块（用于与操作系统交互，如路径、文件等）
import torch  # 导入 PyTorch（张量与深度学习框架）
import torch.optim as optim  # 导入优化器子模块并取别名 optim｜便于创建 Adam/SGD 等优化器。
import torch.nn.functional as F  # 函数式神经网络接口 F｜提供损失函数、激活函数等（如 F.cross_entropy）。
import numpy as np  # 导入 NumPy｜数值计算与数组操作。
from collections import OrderedDict  # 有序字典｜按插入顺序保存键值对，用于构造 state_dict。
import time  # 时间工具｜计时、sleep 等。
from utils.util import logging, model_init  # 导入 logging 与 model_init
import random  # Python 随机库｜产生随机数（种子、抽样等）。
import tenseal as ts  # 导入 TenSEAL｜同态加密（CKKS/BFV 等）上下文与操作。
from threading import Thread  # 线程类｜并发执行（未在该片段直接使用）。
from encryption.ckks import ckks_enc, ckks_dec, _get_eshe_keys_obj
# 导入自写 CKKS 加解密函数。
from encryption.bfv import bfv_enc, bfv_dec  # 导入自写 BFV 加解密函数。
from encryption.paillier import paillier_enc, paillier_dec  # 导入自写 Paillier 加解密函数。

import utils.min_hash as min_lsh  # 导入自写 MinHash/LFH（局部敏感哈希）工具｜相似度签名生成。

import pickle  # 序列化模块｜对象字节化存取文件或管道。
from multiprocessing import shared_memory  # 共享内存接口｜进程间共享大数组/缓冲（本段未直接使用）。

import threading, queue, binascii
from typing import Any, Dict, Optional
from utils.util import logging
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

import json, struct, math, hashlib, hmac

try:
    # 用于取 q0_bits、n（和你加密端保持一致）
    from encryption.ckks import ckksConfig
except Exception:
    ckksConfig = None

# ===== ESHE Python 包装 =====
import eshe_py as eshe  # 需提供：HE_Setup(n,p_bits,q_bits,Bs,Be) / HE_KeyGen(pp,N,k_bits,rng)

VLM_DATASETS = ("DRIVER_EMOTION", "MNIST_VLM", "MIVS", "NUSCENES_QA")

try:
    from privacy.pp_events import (
        decide_participation,
        read_task_sidecar,
        timing_jitter_seconds,
        write_private_participation_label,
    )
except Exception:
    decide_participation = None
    read_task_sidecar = None
    timing_jitter_seconds = None
    write_private_participation_label = None


def _coerce_label_tokens(raw_label, classes=None):
    if raw_label is None:
        return []
    try:
        if torch.is_tensor(raw_label):
            if raw_label.numel() == 1:
                raw_label = int(raw_label.detach().cpu().item())
            else:
                raw_label = raw_label.detach().cpu().view(-1).tolist()
    except Exception:
        pass

    if isinstance(raw_label, (list, tuple, set, np.ndarray)):
        out = []
        for item in list(raw_label):
            out.extend(_coerce_label_tokens(item, classes=classes))
        return out

    if isinstance(raw_label, (int, np.integer)) and classes is not None:
        try:
            idx = int(raw_label)
            if 0 <= idx < len(classes):
                return [str(classes[idx])]
        except Exception:
            pass
    return [str(raw_label)]


def _unwrap_subset_dataset(dataset):
    base = dataset
    indices = None
    while hasattr(base, "dataset") and hasattr(base, "indices"):
        cur_indices = list(getattr(base, "indices"))
        if indices is None:
            indices = cur_indices
        else:
            indices = [cur_indices[int(i)] for i in indices if int(i) < len(cur_indices)]
        base = getattr(base, "dataset")
    return base, indices


def _build_local_label_stats(dataset, args):
    stats = {"total": 0, "label_counts": {}}
    try:
        base, indices = _unwrap_subset_dataset(dataset)
        classes = getattr(base, "classes", None)
        if classes is None:
            classes = getattr(base, "class_names", None)

        targets = None
        for attr in ("targets", "labels", "y"):
            if hasattr(base, attr):
                targets = getattr(base, attr)
                break

        if targets is not None:
            src_indices = indices if indices is not None else list(range(len(targets)))
            for idx in src_indices:
                try:
                    raw_label = targets[int(idx)]
                except Exception:
                    continue
                for token in _coerce_label_tokens(raw_label, classes=classes):
                    stats["label_counts"][token] = int(stats["label_counts"].get(token, 0)) + 1
                    stats["total"] += 1
            return stats

        scan_limit = int(getattr(args, "pp_label_scan_limit", 512) or 512)
        if scan_limit <= 0:
            scan_limit = len(dataset)
        scan_limit = min(int(scan_limit), len(dataset))
        for idx in range(scan_limit):
            try:
                item = dataset[idx]
            except Exception:
                continue
            raw_label = None
            if isinstance(item, dict):
                for key in ("task", "cause", "label_name", "target_texts", "label", "labels"):
                    if key in item:
                        raw_label = item.get(key)
                        break
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                raw_label = item[1]
            for token in _coerce_label_tokens(raw_label, classes=classes):
                stats["label_counts"][token] = int(stats["label_counts"].get(token, 0)) + 1
                stats["total"] += 1
    except Exception:
        pass
    return stats


def _build_client_optimizer(model, args):
    if hasattr(model, "get_optimizer_param_groups"):
        return optim.AdamW(
            model.get_optimizer_param_groups(
                base_lr=args.lr,
                head_lr=float(getattr(args, "emotion_head_lr", args.lr)),
            ),
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.01,
        )
    trainable_params = (
        model.get_trainable_parameters()
        if hasattr(model, "get_trainable_parameters")
        else [p for p in model.parameters() if p.requires_grad]
    )
    return optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)


def _safe_eshe_build_info():
    try:
        if hasattr(eshe, "build_info"):
            return eshe.build_info()
        return "eshe_py build_info() not found"
    except Exception as e:
        return f"eshe_py build_info() error: {repr(e)}"


def _poly_debug_summary(name: str, poly, head: int = 8, tail: int = 8) -> str:
    arr = [int(x) for x in list(poly)]
    h = hashlib.sha256()
    for x in arr:
        h.update(str(int(x)).encode("utf-8"))
        h.update(b",")
    head_vals = arr[:head]
    tail_vals = arr[-tail:] if len(arr) > tail else arr
    return (
        f"{name}: len={len(arr)}, sha256={h.hexdigest()[:16]}, "
        f"head={head_vals}, tail={tail_vals}"
    )

def _poly_debug_summary(name: str, poly, head: int = 8, tail: int = 8) -> str:
    arr = [int(x) for x in list(poly)]
    h = hashlib.sha256()
    for x in arr:
        h.update(str(int(x)).encode("utf-8"))
        h.update(b",")
    head_vals = arr[:head]
    tail_vals = arr[-tail:] if len(arr) > tail else arr
    return (
        f"{name}: len={len(arr)}, sha256={h.hexdigest()[:16]}, "
        f"head={head_vals}, tail={tail_vals}"
    )




def _send_with_upload_traffic(pipe, payload, rank, auth, args, mode="unknown"):
    """
    Measure actual serialized client upload traffic before pipe.send(...).

    This measures the Python payload object size after pickle serialization,
    which is the most objective runtime-side approximation of actual upload
    traffic in the current multiprocessing-based experiment.
    """
    try:
        _upload_bytes = len(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
        if isinstance(auth, dict):
            _t = int(auth.get("t", -1))
        else:
            _t = -1
        logging(
            f"[client-{rank}][upload-traffic] "
            f"t={_t} mode={mode} "
            f"upload_bytes={int(_upload_bytes)} "
            f"upload_MB={float(_upload_bytes) / 1000000.0:.6f} "
            f"upload_MiB={float(_upload_bytes) / (1024.0 * 1024.0):.6f}",
            args,
        )
    except Exception as _traffic_e:
        try:
            if isinstance(auth, dict):
                _t = int(auth.get("t", -1))
            else:
                _t = -1
            logging(
                f"[client-{rank}][upload-traffic][warn] "
                f"t={_t} mode={mode} measure_failed={repr(_traffic_e)}",
                args,
            )
        except Exception:
            pass
    pipe.send(payload)

class CommitmentInbox:
    """按轮次保存来自 KDC 的 {P, v, t, c, r, pk_kdc, verified}。"""

    def __init__(self):
        self._by_round: Dict[int, Dict[str, Any]] = {}
        self._pkg_mask_by_round: Dict[int, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def put(self, t: int, record: Dict[str, Any]):
        with self._lock:
            self._by_round[t] = record

    def get(self, t: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._by_round.get(t)

    def put_pkg_mask_result(self, t: int, record: Dict[str, Any]):
        with self._lock:
            self._pkg_mask_by_round[int(t)] = record

    def get_pkg_mask_result(self, t: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._pkg_mask_by_round.get(int(t))


class KDCClientState:
    """保存 KDC 下发的材料"""

    def __init__(self):
        self.a0 = None  # list[int] / np.ndarray
        self.S_i = None
        self.S = None
        self.B = b""  # bytes
        self.pp = None  # dict（含 n、p、q 等）

    def ready(self) -> bool:
        return all(x is not None for x in [self.a0, self.S_i, self.S, self.B, self.pp])


DS = b"fedphe/commitment-v1"  # 与 KDC 保持一致的域分离前缀


def _encode_cid_8b(cid) -> bytes:
    """cid 规范化为 8 字节：能转 int → 8B 大端；否则 sha256(cid)[:8]"""
    try:
        x = int(cid)
        if x < 0 or x > (1 << 64) - 1:
            raise ValueError
        return x.to_bytes(8, "big", signed=False)
    except Exception:
        return hashlib.sha256(str(cid).encode("utf-8")).digest()[:8]


def _verify_ed25519(pk_kdc_hex: str, v_hex: str, t: int, cid: Any, c_hex: str, r_hex: str) -> bool:
    """与 KDC 保持一致：msg = DS || t(8B) || cid(8B) || c16(16B) || r(16B)"""
    try:
        pk = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pk_kdc_hex))
        t_bytes = int(t).to_bytes(8, "big", signed=False)
        cid_bytes = _encode_cid_8b(cid)
        msg = b"".join([DS, t_bytes, cid_bytes, bytes.fromhex(c_hex), bytes.fromhex(r_hex)])
        pk.verify(bytes.fromhex(v_hex), msg)  # 验证成功不抛异常
        return True
    except Exception:
        return False


def _verify_hmac(hmac_hex: str, t: int, cid: Any, c_hex: str, r_hex: str, secret: bytes) -> bool:
    """可选：本地 HMAC-SHA256 校验（仅当客户端持有 secret 时）"""
    try:
        t_bytes = int(t).to_bytes(8, "big", signed=False)
        cid_bytes = _encode_cid_8b(cid)
        msg = b"".join([DS, t_bytes, cid_bytes, bytes.fromhex(c_hex), bytes.fromhex(r_hex)])
        calc = hmac.new(secret, msg, hashlib.sha256).digest()
        return binascii.hexlify(calc).decode("ascii") == hmac_hex.lower()
    except Exception:
        return False


def start_kdc_commitment_listener(kdc_cli_q, inbox: "CommitmentInbox", cid: int, logger=print,
                                  verify_locally: bool = True,
                                  kdc_ctx_ref: Optional[Dict[str, Any]] = None):
    """
    后台线程：监听来自KDC的commitment消息，放入inbox。
    兼容字段：
      - 新版：sig_ed25519_hex + r16_hex
      - 旧版：v_ed25519_hex/v_hex + r_hex
    """

    # Guard: if call-site accidentally swapped (cid, inbox), auto-fix.
    # Symptom in logs: "[client-<CommitmentInbox ...>] ... 'int' object has no attribute 'put'".
    if (not hasattr(inbox, "put")) and hasattr(cid, "put"):
        inbox, cid = cid, inbox

    try:
        cid = int(cid)
    except Exception:
        pass

    def _run():
        while True:
            msg = kdc_cli_q.get()
            if not isinstance(msg, dict):
                continue
            mtype = msg.get("type") or msg.get("msg_type") or ""

            if mtype == "client_bundle":
                try:
                    bundle = msg.get("bundle", {})
                    ppp = bundle.get("pp_params", None)
                    if ppp is None:
                        ppp = bundle.get("pp", None)
                    if ppp is None or not isinstance(ppp, dict):
                        raise RuntimeError("client_bundle missing pp_params/pp dict")

                    a0_new = [int(x) for x in list(bundle["a0"])]
                    S_i_new = [int(x) for x in list(bundle["S_i"])]
                    S_new = [int(x) for x in list(bundle["S"])]
                    B_new = _bytes_from_any(bundle["B"])
                    pp_new = eshe.HE_Setup(
                        int(ppp["n"]), int(ppp["p_bits"]), int(ppp["q_bits"]), int(ppp["Bs"]), int(ppp["Be"])
                    )
                    N_new = int(bundle.get("N", 0) or 0)

                    if kdc_ctx_ref is not None:
                        kdc_ctx_ref["a0"] = a0_new
                        kdc_ctx_ref["S_i"] = S_i_new
                        kdc_ctx_ref["S"] = S_new
                        kdc_ctx_ref["B"] = B_new
                        kdc_ctx_ref["pp_params"] = ppp
                        kdc_ctx_ref["pp"] = pp_new
                        kdc_ctx_ref["N"] = N_new
                        kdc_ctx_ref.pop("_eshe_E", None)
                        kdc_ctx_ref.pop("eshe_keys_obj", None)
                        kdc_ctx_ref.pop("eshe_keys_obj_enc", None)
                        kdc_ctx_ref.pop("eshe_keys_obj_agg", None)
                    # logger(
                    # f"[client-{cid}] refreshed KDC bundle: |a0|={len(a0_new)}, |S_i|={len(S_i_new)}, |S|={len(S_new)}, B_len={len(B_new)}, N={N_new}"
                    # )
                    # logger(f"[client-{cid}][KEYDBG] {_poly_debug_summary('a0', a0_new)}")
                    # logger(f"[client-{cid}][KEYDBG] {_poly_debug_summary('S_i', S_i_new)}")
                    # logger(f"[client-{cid}][KEYDBG] {_poly_debug_summary('S', S_new)}")
                except Exception as e:
                    logger(f"[client-{cid}][warn] failed to refresh client_bundle: {e}")
                continue

            if mtype == "pkg_mask_result":
                try:
                    t = int(msg.get("t"))
                    cid_msg = int(msg.get("cid", cid))
                    if cid_msg != int(cid):
                        continue
                    rec = {
                        "t": t,
                        "cid": cid_msg,
                        "valid_mask": list(msg.get("valid_mask", [])),
                        "support_counts": list(msg.get("support_counts", [])),
                        "min_support": int(msg.get("min_support", 1)),
                        "received_clients": list(msg.get("received_clients", [])),
                        "partial_weight": float(msg.get("partial_weight", 0.0) or 0.0),
                        "coverage_score": float(msg.get("coverage_score", 0.0) or 0.0),
                        "coverage_weight": float(msg.get("coverage_weight", 0.0) or 0.0),
                        "lambda_weight": float(msg.get("lambda_weight", 0.0) or 0.0),
                        "weight_fusion_rho": float(msg.get("weight_fusion_rho", 0.5) or 0.5),
                    }
                    inbox.put_pkg_mask_result(t, rec)
                except Exception as e:
                    logger(f"[client-{cid}][warn] failed to parse pkg_mask_result: {e}")
                continue

            if mtype not in ("commitment", "commitment_for_client", "commitment_push", "commitment_announce"):
                continue

            try:
                t = int(msg.get("t"))
                cid_msg = int(msg.get("cid"))
                if cid_msg != cid:
                    continue

                c_hex = msg.get("c_hex") or msg.get("c16_hex")
                r_hex = msg.get("r16_hex") or msg.get("r_hex")
                sig_hex = msg.get("sig_ed25519_hex") or msg.get("v_ed25519_hex") or msg.get("v_hex")
                pk_kdc_hex = msg.get("pk_kdc_hex") or msg.get("pk_hex") or msg.get("pk")

                rec = {
                    "t": t,
                    "cid": cid_msg,
                    "P": msg.get("P"),
                    "c_hex": c_hex,
                    "r_hex": r_hex,
                    "pk_kdc_hex": pk_kdc_hex,
                    "sig_ed25519_hex": sig_hex,
                    "sig_alg": msg.get("sig_alg") or "Ed25519",
                }

                # optional: local verification (client-side)
                if verify_locally and pk_kdc_hex and sig_hex:
                    # NOTE: _verify_ed25519(pk_kdc_hex, v_hex, t, cid, c_hex, r_hex)
                    # The old call accidentally shifted arguments (v_hex<-t, t<-cid, ...)
                    # which makes verification fail for every client and leads to empty ciphertexts on server.
                    if not _verify_ed25519(pk_kdc_hex, sig_hex, t, cid_msg, c_hex, r_hex):
                        logger(f"[client-{cid}][warn] commitment signature verify failed (t={t})")
                        continue

                inbox.put(t, rec)
                logger(f"[client-{cid}] commitment stored for t={t}")
            except Exception as e:
                logger(f"[client-{cid}][warn] failed to parse commitment: {e}")

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    return th


# === 新增：构造本轮认证字段 ===
def _build_auth_for_round(inbox: "CommitmentInbox", cid: int, t_now: int) -> Dict[str, Any]:
    """
    构造本轮 (t_now) 的 KDC 认证字段 auth。

    - 等待 inbox 中出现 round=t_now 的承诺记录；
    - 若超时仍未收到，则仅携带最小字段（服务器会拒收该更新）。
    """
    rec = None
    # 最多等待 ~180s（与服务端 recv/timeout 量级对齐），避免因承诺到达延迟导致发送缺少签名的更新。
    deadline = time.time() + 180.0
    while time.time() < deadline:
        rec = inbox.get(t_now)
        if rec is not None:
            break
        time.sleep(0.1)

    auth: Dict[str, Any] = {"t": int(t_now), "cid": int(cid)}

    if rec is None:
        auth["missing"] = True
        auth["t_next"] = int(t_now + 1)
        return auth

    # 以 KDC 实际签名所用 t 为准
    t_use = int(rec.get("t", t_now))
    auth["t"] = t_use

    auth.update({
        "c_hex": rec.get("c_hex", ""),
        "r_hex": rec.get("r_hex", ""),
        "sig_ed25519_hex": rec.get("sig_ed25519_hex", ""),
        "P": rec.get("P"),
    })

    # 可选：把 KDC 公钥带上，便于排查/对齐（服务端通常也会持有一份）
    if rec.get("pk_kdc_hex"):
        auth["pk_kdc_hex"] = rec.get("pk_kdc_hex")

    auth["t_next"] = int(t_use + 1)
    return auth


def _bytes_from_any(x: Any) -> bytes:
    if isinstance(x, bytes): return x
    if isinstance(x, bytearray): return bytes(x)
    if isinstance(x, list): return bytes(x)
    raise TypeError(f"Unexpected B type: {type(x)}")


def _recv_client_bundle(kdc_cli_q, log_func=print, timeout=None) -> KDCClientState:
    """
    从 KDC→客户端队列接收一条 client_bundle：
      {"type":"client_bundle", "bundle": {"a0":..., "S_i":..., "S":..., "B":..., "pp":...}}
    如需适配后续 'commitment' 消息，可在这里扩展分支。
    """
    st = KDCClientState()
    while True:
        msg = kdc_cli_q.get() if timeout is None else kdc_cli_q.get(timeout=timeout)
        if not isinstance(msg, dict) or "type" not in msg:
            log_func(f"[client][warn] invalid msg from KDC: {msg}")
            continue
        if msg["type"] != "client_bundle":
            # 有需要也可以处理 commitment 等类型；这里先忽略
            log_func(f"[client] ignore KDC msg type={msg['type']}")
            continue

        bundle: Dict = msg.get("bundle", {})

        # 基本字段检查
        for key in ["a0", "S_i", "S", "B"]:
            if key not in bundle:
                raise RuntimeError(f"[client] client_bundle missing key: {key}")

        # pp 参数兼容：优先 pp_params，否则退化用 pp（要求它是 dict）
        ppp = bundle.get("pp_params", None)
        if ppp is None:
            ppp = bundle.get("pp", None)
        if ppp is None:
            raise RuntimeError("[client] client_bundle missing key: pp_params (or pp)")
        if not isinstance(ppp, dict):
            raise RuntimeError(f"[client] pp_params/pp must be dict, got {type(ppp)}")

        # 规范数据类型
        st.a0 = np.asarray(list(bundle["a0"]))
        st.S_i = np.asarray(list(bundle["S_i"]))
        st.S = np.asarray(list(bundle["S"]))
        st.B = _bytes_from_any(bundle["B"])

        st.pp_params = ppp
        st.pp = eshe.HE_Setup(
            int(ppp["n"]), int(ppp["p_bits"]), int(ppp["q_bits"]), int(ppp["Bs"]), int(ppp["Be"])
        )

        # [PATCH] N: used by EP_Setup to decide padding bits; must be consistent with server-side
        try:
            st.N = int(bundle.get("N", 0) or 0)
        except Exception:
            st.N = 0

        log_func(
            f"[client] got KDC bundle: |a0|={len(st.a0)}, |S|={len(st.S)}, |S_i|={len(st.S_i)}, B_len={len(st.B)}, pp_keys={list(st.pp_params.keys())}")
        # log_func(f"[client][KEYDBG] {_poly_debug_summary('a0', st.a0)}")
        # log_func(f"[client][KEYDBG] {_poly_debug_summary('S_i', st.S_i)}")
        # log_func(f"[client][KEYDBG] {_poly_debug_summary('S', st.S)}")
        return st


# 参数展平
def params_tolist(model):
    """
    把模型参数展平为 Python 列表。
    对普通 CNN / ResNet：仍然导出全模型 state_dict
    对新的 Qwen2.5-VL FedBiOT 模型：只导出 federated_state_dict() 里的 adapter 参数，
    也就是 ESHE / FedPHE 真正要做 mask、加密、聚合的那一部分。
    """
    if hasattr(model, "federated_state_dict"):
        local_state = model.federated_state_dict()
    else:
        local_state = OrderedDict(
            (k, v.detach().cpu().clone()) for k, v in model.state_dict().items()
        )

    params_list = []
    layer_shape = {}
    params_num = {}

    for key, tensor in local_state.items():
        tensor = tensor.detach().cpu().contiguous()
        layer_shape[key] = tuple(tensor.shape)
        params_num[key] = int(np.prod(tensor.shape))
        params_list.extend(tensor.view(-1).tolist())

    return params_list, params_num, layer_shape


def round_params_tolist(model):
    """
    server -> client 广播时使用的参数集合。
    对新的 Qwen2.5-VL FedBiOT 模型：导出 round_state_dict()，
    即 {emulator LoRA, adapter LoRA} 这一对参数。
    """
    if hasattr(model, "round_state_dict"):
        local_state = model.round_state_dict()
    elif hasattr(model, "federated_state_dict"):
        local_state = model.federated_state_dict()
    else:
        local_state = OrderedDict(
            (k, v.detach().cpu().clone()) for k, v in model.state_dict().items()
        )

    params_list = []
    layer_shape = {}
    params_num = {}

    for key, tensor in local_state.items():
        tensor = tensor.detach().cpu().contiguous()
        layer_shape[key] = tuple(tensor.shape)
        params_num[key] = int(np.prod(tensor.shape))
        params_list.extend(tensor.view(-1).tolist())

    return params_list, params_num, layer_shape


# 列表回写模型 功能：将一维参数列表按各层形状重构为模型 state_dict，并支持稀疏策略;（topk/randk）中 0 值占位由本地参数回填。
def params_tomodel(model, global_list, params_num, layer_shape, args, params_list, fallback_list=None):
    """
    把展平参数列表回写到模型。
    对普通模型：回写完整 state_dict
    对新的 Qwen2.5-VL FedBiOT 模型：只回写 federated_state_dict 对应的 adapter 参数
    """
    update_state = OrderedDict()
    idx_cnt = 0

    if fallback_list is None:
        fallback_list = params_list

    keys = list(params_num.keys())

    if args.isSpars == 'topk' or args.isSpars == 'randk':
        for key in keys:
            layer_size = int(params_num[key])
            tmp = list(global_list[idx_cnt: idx_cnt + layer_size])

            for idx_tmp in range(len(tmp)):
                if tmp[idx_tmp] == 0 and (idx_tmp == len(tmp) - 1 or tmp[idx_tmp + 1] == 0):
                    tmp[idx_tmp] = fallback_list[idx_cnt + idx_tmp]

            update_state[key] = torch.from_numpy(np.array(tmp).reshape(layer_shape[key]))
            idx_cnt += layer_size
    else:
        for key in keys:
            layer_size = int(params_num[key])
            tmp = global_list[idx_cnt: idx_cnt + layer_size]
            update_state[key] = torch.from_numpy(np.array(tmp).reshape(layer_shape[key]))
            idx_cnt += layer_size

    if hasattr(model, "load_federated_state_dict"):
        model.load_federated_state_dict(update_state)
    else:
        model.load_state_dict(update_state)


def params_tomodel_round(model, global_list, params_num, layer_shape):
    """
    server -> client 广播时，把 {emulator LoRA, adapter LoRA} 这一对参数整体写回模型。
    这里不做 topk/randk 的 0 值回填，因为服务器广播下来的已经是完整可写回参数。
    """
    update_state = OrderedDict()
    idx_cnt = 0

    for key in list(params_num.keys()):
        layer_size = int(params_num[key])
        tmp = global_list[idx_cnt: idx_cnt + layer_size]
        update_state[key] = torch.from_numpy(np.array(tmp).reshape(layer_shape[key]))
        idx_cnt += layer_size

    if hasattr(model, "load_round_state_dict"):
        model.load_round_state_dict(update_state)
    elif hasattr(model, "load_federated_state_dict"):
        model.load_federated_state_dict(update_state)
    else:
        model.load_state_dict(update_state)


# MinHash 相似度签名：minHash(...)
# 作用：将全局权重与本地权重拼成二维矩阵 → 量化 → 生成签名矩阵 → 取第二列作为该客户端的 MinHash 签名（用于客户端选择/相似度估计）。
def minHash(rank, random_R, global_list, params_list, args, quan_thres=0.05):
    '''
    rank:客户端编号（在本函数内没直接用，只是统一接口）。
    random_R:哈希族的随机参数（例如一组 (a,b,p)，定义若干个哈希函数）。
    global_list;全局模型权重（一维列表，长度 = 模型所有参数总数）。
    params_list;本地模型权重（同样是一维列表，展平后的）。
    args;超参集合；需要用 args.sim_len 指定哈希函数个数（也就是签名长度）。
    quan_thres;量化阈值（把连续实数参数离散化，方便做 MinHash/LSH)。
    '''
    '''
    quan_thres: Tthreshold value used for quantization
    sim_len: Number of hash functions
    '''
    sim_len = int(args.sim_len)  # 哈希函数数量（签名长度）。

    global_arr = np.asarray(global_list, dtype=np.float64)
    local_arr = np.asarray(params_list, dtype=np.float64)

    # 最小稳健性修复：
    # FedBiOT + 极端 non-IID + LoRA 路径下，个别客户端的 local/global 向量里
    # 可能出现 NaN/Inf。这里不改变 sketch 思想，只是在进入 MinHash 前把
    # 非有限值统一压回 0，避免后续 percentile / astype(np.int64) 崩掉。
    global_arr = np.nan_to_num(global_arr, nan=0.0, posinf=0.0, neginf=0.0)
    local_arr = np.nan_to_num(local_arr, nan=0.0, posinf=0.0, neginf=0.0)

    delta_vec = local_arr - global_arr
    delta_vec = np.nan_to_num(delta_vec, nan=0.0, posinf=0.0, neginf=0.0)
    abs_delta = np.abs(delta_vec)

    if delta_vec.size == 0:
        return [int(rank)] * (4 * sim_len)

    nz = abs_delta[abs_delta > 0]
    if nz.size > 0:
        strong_thres = max(float(np.percentile(nz, 85)), 1e-12)
        medium_thres = max(float(np.percentile(nz, 60)), 1e-12)
    else:
        strong_thres = max(float(quan_thres), 1e-12)
        medium_thres = max(float(quan_thres), 1e-12)

    # ===== 视图 1/2/3：保留原来的三视图，但阈值略收紧 =====
    pos_strong = (delta_vec >= strong_thres).astype(np.int8)
    neg_strong = (delta_vec <= -strong_thres).astype(np.int8)
    mid_mag = ((abs_delta >= medium_thres) & (abs_delta < strong_thres)).astype(np.int8)

    if nz.size > 0:
        topk_cnt = max(1, int(np.ceil(0.002 * len(abs_delta))))
        topk_idx = np.argpartition(abs_delta, -topk_cnt)[-topk_cnt:]

        if int(pos_strong.sum()) == 0:
            pos_strong[topk_idx] = 1
        if int(neg_strong.sum()) == 0:
            neg_strong[topk_idx] = 1
        if int(mid_mag.sum()) == 0:
            mid_mag[topk_idx] = 1

    quan_matrix = np.stack([pos_strong, neg_strong, mid_mag], axis=1)
    sim_mat = min_lsh.sigMatrixGen(quan_matrix, random_R, sim_len)
    minhash_sketch = sim_mat.reshape(-1).astype(np.int64)

    # ===== 视图 4：加入 block-level sketch，避免“激活位置差不多 -> 全部塌成一簇” =====
    block_num = int(min(max(256, sim_len // 2), max(32, int(np.ceil(len(delta_vec) / 256)))))
    block_num = max(8, min(block_num, len(delta_vec)))

    block_size = int(np.ceil(len(delta_vec) / block_num))
    pad_len = block_num * block_size - len(delta_vec)

    if pad_len > 0:
        padded_delta = np.pad(delta_vec, (0, pad_len), mode='constant')
        padded_abs = np.pad(abs_delta, (0, pad_len), mode='constant')
    else:
        padded_delta = delta_vec
        padded_abs = abs_delta

    delta_blocks = padded_delta.reshape(block_num, block_size)
    abs_blocks = padded_abs.reshape(block_num, block_size)

    block_abs_mean = abs_blocks.mean(axis=1)
    block_signed_mean = delta_blocks.mean(axis=1)
    block_nz_ratio = (abs_blocks > 0).mean(axis=1)

    top_block_k = min(32, block_num)

    top_abs_idx = np.argsort(-block_abs_mean)[:top_block_k]
    top_pos_idx = np.argsort(-block_signed_mean)[:top_block_k]
    top_neg_idx = np.argsort(block_signed_mean)[:top_block_k]
    top_dense_idx = np.argsort(-block_nz_ratio)[:top_block_k]

    block_sketch = np.concatenate([
        top_abs_idx,
        top_pos_idx + block_num,
        top_neg_idx + 2 * block_num,
        top_dense_idx + 3 * block_num,
    ]).astype(np.int64)

    # 对最重要块再补一个“索引 + 符号 + 粗量级”的编码，继续拉开客户端差异
    sign_code = (block_signed_mean[top_abs_idx] >= 0).astype(np.int64)
    max_abs_mean = float(block_abs_mean.max()) + 1e-12
    mag_rank = np.clip(
        np.round(block_abs_mean[top_abs_idx] / max_abs_mean * 1000.0),
        0,
        1000
    ).astype(np.int64)
    top_abs_code = (top_abs_idx * 2003 + sign_code * 997 + mag_rank).astype(np.int64)

    # =========================
    # 最小补丁：在当前 sketch 尾部追加少量 anchor features
    # 不换 FedPHE 的 sketch-based 方案，只是防止在 FedBiOT + LoRA + topk 场景下
    # 不同客户端被编码成完全相同或几乎相同的 sketch。
    # 这些特征仍然完全来自 local-global 的 delta。
    # =========================
    l1_norm = float(abs_delta.sum())
    l2_norm = float(np.linalg.norm(delta_vec))
    pos_ratio = float((delta_vec > 0).mean())
    neg_ratio = float((delta_vec < 0).mean())
    nz_ratio = float((abs_delta > 0).mean())
    strong_ratio = float((abs_delta >= strong_thres).mean())
    abs_mean = float(abs_delta.mean())
    signed_mean = float(delta_vec.mean())

    top_anchor_idx = top_abs_idx[:min(4, len(top_abs_idx))].astype(np.int64)
    if len(top_anchor_idx) < 4:
        top_anchor_idx = np.pad(
            top_anchor_idx,
            (0, 4 - len(top_anchor_idx)),
            mode='constant',
            constant_values=-1
        )

    anchor_features = np.asarray([
        int(np.round(np.log1p(l1_norm) * 1000.0)),
        int(np.round(np.log1p(l2_norm) * 1000.0)),
        int(np.round(pos_ratio * 1000.0)),
        int(np.round(neg_ratio * 1000.0)),
        int(np.round(nz_ratio * 1000.0)),
        int(np.round(strong_ratio * 1000.0)),
        int(np.round(abs_mean * 1e6)),
        int(np.round(signed_mean * 1e6)),
        int(top_anchor_idx[0]),
        int(top_anchor_idx[1]),
        int(top_anchor_idx[2]),
        int(top_anchor_idx[3]),
    ], dtype=np.int64)

    final_sketch = np.concatenate([minhash_sketch, block_sketch, top_abs_code, anchor_features]).tolist()
    return final_sketch

def _build_rank_specific_mnist_prompt(args, rank):
    base_prompt = getattr(args, 'emotion_prompt', '')

    if getattr(args, 'dataset', None) != 'MNIST_VLM':
        return base_prompt
    if not getattr(args, 'vlm_prompt_heterogeneity', True):
        return base_prompt

    raw_labels = [x.strip() for x in str(getattr(args, 'emotion_labels', '0,1,2,3,4,5,6,7,8,9')).split(',') if x.strip()]
    if len(raw_labels) == 0:
        raw_labels = [str(i) for i in range(10)]

    shift = rank % len(raw_labels)
    rotated_labels = raw_labels[shift:] + raw_labels[:shift]
    labels_text = ', '.join(rotated_labels)
    focus_a = rotated_labels[0]
    focus_b = rotated_labels[1] if len(rotated_labels) > 1 else rotated_labels[0]

    prompt_bank = [
        'Classify the handwritten digit in the image. Answer with one label from {labels}. Pay extra attention to {focus_a} and {focus_b}.',
        'Identify which numeral appears in the image. Choose exactly one from {labels}. Carefully distinguish {focus_a} from {focus_b}.',
        'Recognize the single handwritten number shown here. Valid labels are {labels}. Be careful with visually similar digits such as {focus_a} and {focus_b}.',
        'Read the image and decide the handwritten digit. Candidate labels: {labels}. Focus on separating {focus_a} and {focus_b}.',
        'Determine the numeral depicted by the handwriting. Output one label from {labels}. Hard negatives may include {focus_a} and {focus_b}.',
        'Inspect the image carefully and predict the handwritten digit. Allowed labels: {labels}. Give special care to confusing patterns around {focus_a} and {focus_b}.',
        'This image contains one handwritten digit. Return one class from {labels}. In this client, prioritize discrimination between {focus_a} and {focus_b}.',
        'Which digit is written in the image? Select one answer from {labels}. Double-check ambiguous cases involving {focus_a} and {focus_b}.',
    ]
    return prompt_bank[rank % len(prompt_bank)].format(
        labels=labels_text,
        focus_a=focus_a,
        focus_b=focus_b,
    )


# 拖尾模拟Simulate straggler
def _normalize_pkg_mask(mask, batch_num):
    out = []
    try:
        src = list(mask)
    except Exception:
        src = []
    for x in src[:batch_num]:
        out.append(1 if int(x) != 0 else 0)
    if len(out) < batch_num:
        out.extend([0] * (batch_num - len(out)))
    return out


def _build_local_pkg_mask(update_list, batch_size, topk, method="l2", seed=42, round_id=0, rank=0):
    """
    Build package-level local mask for the unified topk/KGC path.

    method:
      - l2      : select packages by L2 norm of each package block
      - average : select packages by mean absolute magnitude of each package block
      - random  : select packages uniformly at random with deterministic seed

    Return:
      List[int] of length batch_num, where 1 means locally selected package.
    """
    try:
        batch_size = int(batch_size)
    except Exception:
        batch_size = 4096
    batch_size = max(1, batch_size)

    batch_num = int(np.ceil(len(update_list) / float(batch_size))) if len(update_list) > 0 else 0
    if batch_num <= 0:
        return []

    ratio = max(0.0, min(1.0, float(topk)))
    if ratio >= 1.0:
        return [1] * batch_num

    keep_n = int(np.ceil(batch_num * ratio))
    keep_n = max(1, min(batch_num, keep_n))

    method = str(method or "l2").strip().lower()
    if method in ("l2norm", "l2_norm", "norm"):
        method = "l2"
    if method in ("avg", "mean"):
        method = "average"
    if method in ("rand", "randk"):
        method = "random"

    mask = [0] * batch_num

    if method == "random":
        try:
            seed_i = int(seed)
        except Exception:
            seed_i = 42
        try:
            round_i = int(round_id)
        except Exception:
            round_i = 0
        try:
            rank_i = int(rank)
        except Exception:
            rank_i = 0

        rng_seed = int(seed_i + 1000003 * round_i + 9176 * rank_i)
        rng = np.random.default_rng(rng_seed)
        chosen = rng.choice(batch_num, size=keep_n, replace=False).tolist()
        for idx in chosen:
            mask[int(idx)] = 1
        return mask

    padded = list(update_list)
    if len(padded) < batch_num * batch_size:
        padded.extend([0.0] * (batch_num * batch_size - len(padded)))

    scores = []
    for i in range(batch_num):
        block = np.asarray(padded[i * batch_size:(i + 1) * batch_size], dtype=np.float64)
        if block.size == 0:
            score = 0.0
        elif method == "l2":
            score = float(np.linalg.norm(block, ord=2))
        elif method == "average":
            score = float(np.mean(np.abs(block)))
        else:
            raise ValueError(f"unsupported pkg_score_method={method!r}; expected l2, average, or random")
        if not np.isfinite(score):
            score = 0.0
        scores.append(score)

    scores = np.asarray(scores, dtype=np.float64)
    if keep_n >= batch_num:
        chosen = np.arange(batch_num)
    else:
        chosen = np.argpartition(scores, -keep_n)[-keep_n:]

    for idx in chosen:
        mask[int(idx)] = 1
    return mask

def _wait_kgc_pkg_mask(kdc_mask_q, inbox, rank, t_now, local_mask, args):
    batch_num = len(local_mask)
    if kdc_mask_q is None:
        return [1] * batch_num, {}

    kdc_mask_q.put(
        {
            "type": "pkg_mask_submit",
            "t": int(t_now),
            "cid": int(rank),
            "batch_num": int(batch_num),
            "mask": list(local_mask),
        }
    )

    timeout_s = float(getattr(args, "kgc_pkg_mask_timeout_s", 300))
    timeout_s += float(getattr(args, "kgc_pkg_client_wait_grace_s", 60.0) or 0.0)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        rec = inbox.get_pkg_mask_result(int(t_now))
        if rec is not None:
            valid_mask = _normalize_pkg_mask(rec.get("valid_mask", []), batch_num)
            weight_info = {
                "partial_weight": float(rec.get("partial_weight", 0.0) or 0.0),
                "coverage_score": float(rec.get("coverage_score", 0.0) or 0.0),
                "coverage_weight": float(rec.get("coverage_weight", 0.0) or 0.0),
                "lambda_weight": float(rec.get("lambda_weight", 0.0) or 0.0),
                "weight_fusion_rho": float(rec.get("weight_fusion_rho", 0.5) or 0.5),
            }
            return valid_mask, weight_info
        time.sleep(0.05)

    raise RuntimeError(
        f"timeout waiting for KGC package mask result: "
        f"cid={int(rank)} t={int(t_now)} waited_s={float(timeout_s):.1f}"
    )


def _update_pkg_residual(pending_update, local_mask, global_mask, batch_size, total_sum):
    batch_size = int(batch_size)
    total_sum = int(total_sum)
    batch_num = int(np.ceil(total_sum / float(batch_size)))
    local_mask = _normalize_pkg_mask(local_mask, batch_num)
    global_mask = _normalize_pkg_mask(global_mask, batch_num)

    residual = [0.0] * total_sum
    for batch_id in range(batch_num):
        sent_real_payload = bool(local_mask[batch_id]) and bool(global_mask[batch_id])
        if sent_real_payload:
            continue
        s = batch_id * batch_size
        e = min(s + batch_size, total_sum)
        residual[s:e] = list(pending_update[s:e])
    return residual


def straggler(rank):
    timewait = np.random.randint(10, 15)  # 随机等待 10~14 秒。
    # 让指定客户端变慢，模拟“落后/拖尾”客户端。
    if rank == 1:
        time.sleep(timewait)
    if rank == 2:
        time.sleep(timewait)


# 客户端主循环
# 整体作用：一个客户端的完整训练—加密—发送—等待聚合—解密—更新—评估—（可选）发送哈希签名—等待选择—更新权重 的通信轮流程。
def client_process(rank, args, model, device, dataset, test_dataset, kwargs, kwargs_IPC, train_weights):
    # 关键修复：
    # 所有 client 必须先从同一份初始模型出发。
    # 否则在 ESHE delta 模式下，server 用自己的 prev_global 去恢复 full params，
    # 会把“不同初始化造成的偏移量”直接写进全局模型。
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    queue = kwargs_IPC['queues'][rank]  # 该客户端接收服务器发回全局结果的队列。
    agg_event = kwargs_IPC['e']  # 服务器通知“聚合完成”的事件（Event）。
    lock = kwargs_IPC['lock']  # 日志串行输出的互斥锁（打印时可加锁）。
    pipe = kwargs_IPC['client_pipes'][rank][0]  # 客户端→服务器的单向管道（发送本地更新/密文）。
    flag = kwargs_IPC['flag']  # 终止标志（True 表示训练结束）。
    e_server = kwargs_IPC['e_server']  # 服务器端“选择完成/下发名单”的事件。
    acc_queue = kwargs_IPC['acc_queue']  # 可用于上传测试精度的队列。
    self_weight = train_weights[rank]  # 当前客户端的训练权重（如样本占比或调度权重）。
    acc_pipe = kwargs_IPC['send_pipes'][rank][0]  # 客户端→服务器发送精度/损失的管道。
    gpu_lock = kwargs_IPC.get('gpu_lock', None)
    gpu_locks = kwargs_IPC.get('gpu_locks', None)

    # 多卡并行策略：
    # - 每个 client 固定映射到一个 GPU 槽位（rank % GPU数）；
    # - 同一张卡上的 client 仍串行，避免同卡双进程同时抢显存；
    # - 不同卡之间可并行，从而把原来的“全局串行”改成“4 卡并行 4 个 client”。
    client_gpu_ids = [g.strip() for g in str(getattr(args, "client_gpu_ids", getattr(args, "gpu_ids", "0"))).split(",")
                      if g.strip() != ""]
    if len(client_gpu_ids) == 0:
        client_gpu_ids = ["0"]

    if torch.cuda.is_available() and getattr(device, "type", str(device)) == "cuda":
        try:
            cuda_count = int(torch.cuda.device_count())
        except Exception:
            cuda_count = 0

        if cuda_count <= 0:
            local_gpu_slot = 0
            runtime_device = torch.device("cpu")
        else:
            local_gpu_slot = int(client_gpu_ids[int(rank % len(client_gpu_ids))])

            # 防止 client 分到越界 GPU
            local_gpu_slot = max(0, min(local_gpu_slot, cuda_count - 1))

            runtime_device = torch.device(f"cuda:{local_gpu_slot}")
            try:
                torch.cuda.set_device(local_gpu_slot)
            except Exception:
                pass
    else:
        local_gpu_slot = 0
        runtime_device = device

    runtime_gpu_lock = None
    lock_slot_idx = int(rank % len(client_gpu_ids)) if len(client_gpu_ids) > 0 else 0
    if isinstance(gpu_locks, (list, tuple)) and len(gpu_locks) > lock_slot_idx:
        runtime_gpu_lock = gpu_locks[lock_slot_idx]
    elif gpu_lock is not None:
        runtime_gpu_lock = gpu_lock

    use_multi_gpu_slot_lock = (
            runtime_gpu_lock is not None
            and torch.cuda.is_available()
            and getattr(runtime_device, "type", str(runtime_device)) == "cuda"
            and getattr(args, "n_clients", 1) > 1
    )

    client_init_device = torch.device("cpu") if use_multi_gpu_slot_lock else runtime_device

    # 对 Qwen2.5-VL / FedBiOT 模型，不从主进程直接传大对象，而是在子进程里就地初始化。
    # 在单卡顺序模拟模式下，初始化阶段也不要上 GPU，避免多个 client 启动时同时占显存。
    if model is None:
        model = model_init(args.dataset, client_init_device, args=args, role="client")
    elif use_multi_gpu_slot_lock:
        model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if getattr(args, "dataset", None) == "MNIST_VLM" and hasattr(model, "prompt_text"):
        model.prompt_text = _build_rank_specific_mnist_prompt(args, rank)

    # 模型初始化完成后，再切回 rank 相关种子；
    # 这样既保证初始权重一致，又允许每个 client 的本地 shuffle / 随机过程彼此不同。
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + rank)
    # ===== 立即打印启动日志（避免静默卡住） =====
    # print(f"[client-{rank}] process started, pid={os.getpid()}")
    # print(f"[client-{rank}] eshe_py build: {_safe_eshe_build_info()}")
    import sys
    # sys.stdout.flush()  # 强制刷新输出缓冲区
    # ============================================

    # ===== 取得 KDC→客户端的队列句柄 =====
    # 推荐在创建进程时就把单个队列放进 kwargs_IPC['kdc_cli_queue']；
    # 若你传的是字典 {cid->Queue}，则按 rank 取：
    kdc_cli_q = kwargs_IPC.get('kdc_cli_queue', None)
    if kdc_cli_q is None and 'kdc_cli_queues' in kwargs_IPC:
        kdc_cli_q = kwargs_IPC['kdc_cli_queues'][rank]
    kdc_mask_q = kwargs_IPC.get('kdc_mask_q', None)

    if kdc_cli_q is None:
        raise RuntimeError("[client] missing kdc_cli_queue / kdc_cli_queues in kwargs_IPC")

    # ===== 从 KDC 接收本轮材料（阻塞，直到拿到）=====
    # print(f"[client-{rank}] waiting for KDC bundle...")
    # sys.stdout.flush()
    try:
        kdc_state = _recv_client_bundle(kdc_cli_q, log_func=lambda s: logging(s, args), timeout=300)
    except Exception as e:
        print(f"[client-{rank}] ERROR: failed to receive KDC bundle after 300s: {e}")
        print(f"[client-{rank}] This usually means:")
        print(f"  1. Client {rank} is not in the selected list")
        print(f"  2. KDC didn't send bundle to this client")
        print(f"  3. Check data_dir/{args.dataset}selected file")
        sys.stdout.flush()
        raise RuntimeError(f"Client {rank} timeout waiting for KDC bundle")
    # print(f"[client-{rank}] KDC bundle received, starting training loop")
    sys.stdout.flush()

    # 3) 启动一个后台线程监听后续的 commitment / client_bundle（含 P、签名、轮次、每轮新 bundle 等）
    #    - 收到的承诺会存在 inbox 里：inbox.get(t) -> dict(P, v_hex, c_hex, r_hex, pk_kdc_hex, verified)
    inbox = CommitmentInbox()
    # Paillier 需要在 enc_tools 中传额外对象（如密钥类、参数总数等）。
    if args.enc and args.algorithm == 'paillier':
        enc_tools = kwargs_IPC['enc_tools']
    else:
        # 否则：enc_tools = {},其他算法可能不需要额外对象。
        enc_tools = {}

    # —— 把 KDC 材料打包进 enc_tools.kdc，便于加密模块读取 ——
    enc_tools.setdefault("kdc", {})
    start_kdc_commitment_listener(
        kdc_cli_q,
        inbox,
        rank,
        logger=lambda s: logging(s, args),
        verify_locally=True,
        kdc_ctx_ref=enc_tools["kdc"],
    )
    enc_tools["kdc"].update({
        "a0": list(kdc_state.a0) if hasattr(kdc_state.a0, "__iter__") else kdc_state.a0,
        "S_i": list(kdc_state.S_i) if hasattr(kdc_state.S_i, "__iter__") else kdc_state.S_i,
        "S": list(kdc_state.S) if hasattr(kdc_state.S, "__iter__") else kdc_state.S,
        "B": bytes(kdc_state.B),
        "pp": kdc_state.pp,
        "pp_params": getattr(kdc_state, "pp_params", None),
        "rng_seed": getattr(kdc_state, "rng_seed", None),
        "N": getattr(kdc_state, "N", None) if getattr(kdc_state, "N", None) is not None else getattr(args, "n_clients",
                                                                                                     10),
        "k_bits": getattr(kdc_state, "k_bits", None),
        "topk_warmup_rounds": int(getattr(args, "topk_warmup_rounds", 0)),
        "dataset": str(getattr(args, "dataset", "")),

        # ===== ESHE/EP 数域控制参数（与 server 保持一致）=====
        "ep_scale": float(getattr(args, "ep_scale", 1.0)),
        "ep_clip": float(getattr(args, "ep_clip", 0.0)),
        "ep_debug": int(getattr(args, "ep_debug", 0)),
    })

    # 若 args.isSelection：random_R = kwargs_IPC['random_R']客户端选择需要哈希族。
    if args.isSelection:
        random_R = kwargs_IPC['random_R']

    # 发送 MinHash 签名到服务器的队列。
    hash_queue = kwargs_IPC['hash_queue']

    # 训练数据加载器（训练保持 drop_last=True）
    train_loader = torch.utils.data.DataLoader(dataset, **kwargs)

    # 测试数据加载器：不要 drop_last，否则你只测了 448 样本却按 500 做分母，精度被低估
    _test_kwargs = dict(kwargs)
    _test_kwargs["shuffle"] = False
    _test_kwargs["drop_last"] = False
    _test_kwargs["batch_size"] = int(getattr(args, "eval_batch_size", _test_kwargs.get("batch_size", 16)))
    test_loader = torch.utils.data.DataLoader(test_dataset, **_test_kwargs)

    local_label_stats = _build_local_label_stats(dataset, args)
    if bool(getattr(args, "pp_privacy", False)):
        try:
            label_head = list(local_label_stats.get("label_counts", {}).items())[:5]
            logging(
                f"[client-{rank}][PP][local-label-stats] "
                f"total={int(local_label_stats.get('total', 0))} head={label_head}",
                args,
            )
        except Exception:
            pass

    # Adam 优化器。
    optimizer = _build_client_optimizer(model, args)

    # 仅 0 号客户端记录稀疏列表（未使用）。
    # 重要：不要覆盖 self_weight；self_weight 必须与 server 侧 weights_client 的归一化一致
    if rank == 0:
        spars_list = []

    # 存放（稀疏 topk 时）汇聚掩码之和（用于解密/还原）。
    sum_masks = []
    pkg_residual_list = None
    # 本地轮次计数。
    epoch = 0

    # 是否参与本轮上传/聚合（被服务器选中才上传）。
    # 注意：为对齐 FedPHE 原流程，所有客户端每轮都要先做本地训练并生成 sketch；
    # self_flag 只控制“是否上传本轮更新到服务器参与聚合”，不再控制是否训练。
    self_flag = True
    # 记录精度（未使用）。
    acc_list = []

    while not flag.value:
        if int(epoch) >= int(getattr(args, "epochs", 0)):
            break

        # epoch_begin = time.time()
        t_now = epoch + 1
        pp_task_info = {
            "round": int(t_now),
            "task": "",
            "profile": "default",
            "adapter_layers": [],
            "task_head": "default",
        }
        if (
            read_task_sidecar is not None
            and (
                bool(getattr(args, "pp_privacy", False))
                or bool(getattr(args, "pp_task_adaptive_adapter", False))
            )
        ):
            pp_task_info = read_task_sidecar(args, int(t_now))

        if bool(getattr(args, "pp_task_adaptive_adapter", False)) and hasattr(model, "set_task_adapter_profile"):
            try:
                profile_changed = model.set_task_adapter_profile(
                    pp_task_info.get("profile", "default"),
                    task=pp_task_info.get("task", ""),
                    round_id=int(t_now),
                    adapter_layers=pp_task_info.get("adapter_layers", []),
                    task_head=pp_task_info.get("task_head", "default"),
                )
                optimizer = _build_client_optimizer(model, args)
                if profile_changed or int(epoch) == 0:
                    logging(
                        f"[client-{rank}][PP][task-config] "
                        f"t={int(t_now)} task={pp_task_info.get('task')} "
                        f"profile={pp_task_info.get('profile')} "
                        f"layers={pp_task_info.get('adapter_layers')} "
                        f"head={pp_task_info.get('task_head')}",
                        args,
                    )
            except Exception as profile_e:
                logging(
                    f"[client-{rank}][PP][task-config][warn] "
                    f"t={int(t_now)} apply_failed={repr(profile_e)}",
                    args,
                )

        # 训练耗时统计口径：
        # 从“上一轮服务器下发的明文已被客户端加载并完成参数更新”之后，
        # 到“当前轮本地 train_epoch(...) 结束”为止。
        # 因此这里在 while 开头计时；上一轮末尾已经完成了 params_tomodel(...)。
        round_train_begin = time.time()
        # train_begin = time.time()
        # 记录上一轮的“全局模型参数”（用于稀疏回填 0 占位，保证不同客户端在未更新部分保持一致）
        prev_global_list = None
        if (
            args.isSpars in ('topk', 'randk')
            or (
                bool(getattr(args, "pp_privacy", False))
                and bool(getattr(args, "pp_full_adapter_upload", False))
            )
        ):
            prev_global_list, _, _ = params_tolist(model)

        # 所有客户端每轮都先执行本地训练，并生成本地参数 / sketch；
        # 只有被选中的客户端才参与本轮上传与聚合。
        params_list = None
        params_num = None
        layer_shape = None
        total_sum = None
        selection_local_params_list = None

        # KDC 承诺轮次 t 从 1 开始：第 epoch 轮对应 t=epoch+1。
        # 默认只保留最小字段；仅当本轮被选中且需要上传时，才向 KDC 等待本轮承诺并补齐认证字段。
        t_now = epoch + 1
        auth = {"t": int(t_now), "cid": int(rank), "t_next": int(t_now + 1)}

        # [FIX][ESHE] ESAFL/ESHE 更适合上传“相对上一轮全局模型的更新量（delta）”，
        # 而不是直接上传完整模型参数。完整参数量级更大，EP 打包更容易发生数值环绕，
        # 一旦解包后的全局参数尺度错乱，测试 loss 会直接飙到 1e17~1e18。
        model_no_delta = bool(getattr(model, "federated_no_delta", False))

        eshe_delta_mode = (not model_no_delta) and bool(
            args.enc
            and args.algorithm == 'ckks'
            and args.isSpars == 'topk'
            and enc_tools.get("kdc") is not None
            and prev_global_list is not None
        )

        actual_train_begin = None

        if use_multi_gpu_slot_lock:
            runtime_gpu_lock.acquire()
            try:
                model.to(runtime_device)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                actual_train_begin = time.time()
                train_epoch(epoch, args, model, runtime_device, train_loader, optimizer, rank)

                # 取出并准备本地参数
                params_list, params_num, layer_shape = params_tolist(model)
                # 展平参数；统计总参数量；Paillier 需要告诉解密端“期望总长度”。
                total_sum = sum(params_num.values())
            finally:
                model.to("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                runtime_gpu_lock.release()
        else:
            actual_train_begin = time.time()
            train_epoch(epoch, args, model, runtime_device, train_loader, optimizer, rank)
            # 单轮梯度更新。
            # train_end = time.time()
            # logging("id:{},train time:{}".format(rank,train_end-train_begin),args)

            # 取出并准备本地参数
            params_list, params_num, layer_shape = params_tolist(model)
            # 展平参数；统计总参数量；Paillier 需要告诉解密端“期望总长度”。
            total_sum = sum(params_num.values())

        # 关键：先保存“本轮本地训练结束后的本地参数快照”。
        # 后面在 MNIST_VLM / FedBiOT 的 round_full 路径里，params_list 可能会被服务器广播回来的
        # global_weights 覆盖；如果这里不提前保存，MinHash 就会退化成比较(global, global)，
        # 进而让所有客户端 sketch 一样，服务端只能聚成 1 个簇。
        selection_local_params_list = list(params_list) if params_list is not None else None

        # 这里立刻回传“纯本地训练时间”：
        # 口径是“真正拿到 GPU 并开始本地 train_epoch(...) -> train_epoch(...) 结束”。
        # 所有客户端现在都会执行本地训练，因此所有客户端都应发送 round_time。
        # [PATCH] Write train-only round_time to sidecar file instead of acc_pipe.
        # This avoids message misalignment between [rank, acc, loss] and timing messages.
        if args.enc and os.environ.get("FEDPHE_TIME_SIDECAR", "1") == "1":
            try:
                base_begin = actual_train_begin if actual_train_begin is not None else round_train_begin
                round_train_elapsed = time.time() - base_begin
        
                time_dir = os.environ.get("FEDPHE_TIME_DIR", "logs/round_time_sidecar")
                os.makedirs(time_dir, exist_ok=True)
        
                fn = os.path.join(time_dir, f"round_{int(epoch)}_client_{int(rank)}.json")
                tmp = fn + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump({
                        "type": "round_time",
                        "rank": int(rank),
                        "epoch": int(epoch),
                        "elapsed": float(round_train_elapsed),
                    }, f)
                os.replace(tmp, fn)
            except Exception:
                pass
        if args.enc and args.algorithm == 'paillier':
            enc_tools.update({'total_params': total_sum})

        upload_params_list = params_list
        if eshe_delta_mode:
            upload_params_list = (
                    np.asarray(params_list, dtype=np.float64)
                    - np.asarray(prev_global_list, dtype=np.float64)
            ).tolist()

        pp_decision = None
        if bool(getattr(args, "pp_privacy", False)) and self_flag:
            if decide_participation is None:
                raise RuntimeError("pp_privacy=True but privacy.pp_events could not be imported")

            pp_decision = decide_participation(
                args,
                cid=rank,
                round_id=t_now,
                selected=True,
                train_weight=float(self_weight),
                task_info=pp_task_info,
                local_label_stats=local_label_stats,
            )
            if write_private_participation_label is not None:
                write_private_participation_label(args, pp_decision)

            pp_pre_release_enabled = (
                bool(getattr(args, "pp_full_adapter_upload", False))
                and bool(getattr(args, "pp_pre_release_selection", True))
            )
            if pp_pre_release_enabled:
                pp_candidate = bool(pp_decision.get("participate", False))
                intent_auth = {
                    "t": int(t_now),
                    "cid": int(rank),
                    "pp_intent": True,
                    "pp_meta": {
                        "server_selected": True,
                        "candidate": bool(pp_candidate),
                        "eligible": bool(pp_decision.get("eligible", False)),
                        "task": str(pp_decision.get("task", "")),
                        "adapter_profile": str(pp_decision.get("adapter_profile", "")),
                        "adapter_layers": list(pp_decision.get("adapter_layers", [])),
                        "task_head": str(pp_decision.get("task_head", "default")),
                        "self_select_p": float(pp_decision.get("self_select_p", 1.0)),
                    },
                }
                intent_payload = [
                    int(rank),
                    {
                        "type": "pp_intent",
                        "round": int(t_now),
                        "client_id": int(rank),
                    },
                    intent_auth,
                ]
                _send_with_upload_traffic(
                    pipe,
                    intent_payload,
                    rank,
                    intent_auth,
                    args,
                    mode="pp_intent",
                )
                logging(
                    f"[client-{rank}][pp-participation] "
                    f"t={int(t_now)} action=intent "
                    f"candidate={bool(pp_candidate)} "
                    f"eligible={bool(pp_decision.get('eligible', False))} "
                    f"task={pp_decision.get('task')} "
                    f"layers={pp_decision.get('adapter_layers')} "
                    f"head={pp_decision.get('task_head')} "
                    f"cause={pp_decision.get('cause')} "
                    f"p={float(pp_decision.get('self_select_p', 1.0)):.4f} "
                    f"draw={float(pp_decision.get('self_select_draw', 0.0)):.4f}",
                    args,
                )

                release_timeout_s = float(getattr(args, "recv_msg_timeout_s", 600) or 600)
                if not pipe.poll(release_timeout_s):
                    raise RuntimeError(
                        f"[client-{rank}][PP][pre-release] timeout waiting for S_t decision "
                        f"at t={int(t_now)} after {release_timeout_s}s"
                    )
                release_msg = pipe.recv()
                if not (
                    isinstance(release_msg, dict)
                    and release_msg.get("type") == "pp_release_decision"
                    and int(release_msg.get("round", -1)) == int(t_now)
                ):
                    raise RuntimeError(
                        f"[client-{rank}][PP][pre-release] unexpected release decision "
                        f"at t={int(t_now)}: {repr(release_msg)[:200]}"
                    )
                pp_allowed = bool(pp_candidate and release_msg.get("allowed", False))
                pp_decision["pre_release_allowed"] = bool(pp_allowed)
                pp_decision["pre_release_S_t"] = list(release_msg.get("S_t", []))
                pp_decision["pre_release_reason"] = str(release_msg.get("reason", ""))
                pp_decision["participate"] = bool(pp_allowed)
                logging(
                    f"[client-{rank}][PP][pre-release] "
                    f"t={int(t_now)} allowed={bool(pp_allowed)} "
                    f"S_t={list(release_msg.get('S_t', []))} "
                    f"reason={release_msg.get('reason', '')}",
                    args,
                )

            if not bool(pp_decision.get("participate", False)):
                if (
                    kdc_mask_q is not None
                    and str(getattr(args, "isSpars", "")).lower() == "topk"
                    and bool(getattr(args, "kgc_pkg_coord", False))
                ):
                    try:
                        kdc_mask_q.put(
                            {
                                "type": "pkg_mask_skip",
                                "t": int(t_now),
                                "cid": int(rank),
                            }
                        )
                    except Exception:
                        pass
                if args.enc:
                    skip_auth = _build_auth_for_round(inbox, rank, t_now)
                else:
                    skip_auth = {"t": int(t_now), "cid": int(rank), "plain_baseline": True}

                skip_auth["pp_skip"] = True
                skip_auth["pp_meta"] = {
                    "server_selected": True,
                    "participate": False,
                    "task": str(pp_decision.get("task", "")),
                    "adapter_profile": str(pp_decision.get("adapter_profile", "")),
                    "adapter_layers": list(pp_decision.get("adapter_layers", [])),
                    "task_head": str(pp_decision.get("task_head", "default")),
                    "self_select_p": float(pp_decision.get("self_select_p", 1.0)),
                }
                skip_payload = [
                    int(rank),
                    {
                        "type": "pp_skip",
                        "round": int(t_now),
                        "client_id": int(rank),
                    },
                    skip_auth,
                ]
                _send_with_upload_traffic(
                    pipe,
                    skip_payload,
                    rank,
                    skip_auth,
                    args,
                    mode="pp_skip",
                )
                logging(
                    f"[client-{rank}][pp-participation] "
                    f"t={int(t_now)} action=skip "
                    f"server_selected=True "
                    f"eligible={bool(pp_decision.get('eligible', False))} "
                    f"task={pp_decision.get('task')} "
                    f"layers={pp_decision.get('adapter_layers')} "
                    f"head={pp_decision.get('task_head')} "
                    f"cause={pp_decision.get('cause')} "
                    f"p={float(pp_decision.get('self_select_p', 1.0)):.4f} "
                    f"draw={float(pp_decision.get('self_select_draw', 0.0)):.4f}",
                    args,
                )
            else:
                jitter_s = 0.0
                if timing_jitter_seconds is not None:
                    jitter_s = float(timing_jitter_seconds(args, rank, t_now))
                if jitter_s > 0:
                    time.sleep(jitter_s)
                logging(
                    f"[client-{rank}][pp-participation] "
                    f"t={int(t_now)} action=upload "
                    f"server_selected=True "
                    f"eligible={bool(pp_decision.get('eligible', False))} "
                    f"task={pp_decision.get('task')} "
                    f"layers={pp_decision.get('adapter_layers')} "
                    f"head={pp_decision.get('task_head')} "
                    f"cause={pp_decision.get('cause')} "
                    f"jitter_s={float(jitter_s):.4f}",
                    args,
                )

        # 注意：
        # 所有客户端都训练，但只有被选中的客户端才等待 KDC 承诺并真正上传。
        if self_flag and (pp_decision is None or bool(pp_decision.get("participate", False))):
            # 服务端当前会对所有上传更新执行 KDC-auth 校验。
            # 因此 enc=False 的明文调试/明文基线也必须携带完整 KDC 承诺签名字段，
            # 否则会被服务端 drop，导致 no valid client update received。
            # 该修改不改变上传参数内容，只补齐认证元数据。
            auth = _build_auth_for_round(inbox, rank, t_now)
            if pp_decision is not None:
                auth["pp_meta"] = {
                    "server_selected": True,
                    "participate": True,
                    "task": str(pp_decision.get("task", "")),
                    "adapter_profile": str(pp_decision.get("adapter_profile", "")),
                    "adapter_layers": list(pp_decision.get("adapter_layers", [])),
                    "task_head": str(pp_decision.get("task_head", "default")),
                    "self_select_p": float(pp_decision.get("self_select_p", 1.0)),
                }

            if args.enc:
                # 加密模式下沿用同一份 KDC 认证字段。

                # 对 paillier/bfv，先做本地权重缩放（如 FedAvg 的样本占比），避免密文态再做除法。
                if args.algorithm == 'paillier':
                    upload_params_list = (np.array(upload_params_list) * self_weight).tolist()
                if args.algorithm == 'bfv':
                    upload_params_list = (np.array(upload_params_list) * self_weight).tolist()

                # 根据稀疏策略与加密算法打包并发送
                if args.isSpars == 'topk':
                    # enc_begin = time.time()
                    # Top-K 稀疏：加密函数返回（密文, 掩码），把两者和 rank 一起发给服务器。
                    if enc_tools.get("kdc") is not None:
                        enc_tools["kdc"]["t_round"] = int(auth.get("t", t_now))

                    pending_upload_params = upload_params_list
                    pkg_mask_mode = str(
                        __import__("os").environ.get(
                            "FEDPHE_PKG_MASK_MODE",
                            "coord"
                            if bool(getattr(args, "kgc_pkg_coord", True))
                            else "full",
                        )
                    ).strip().lower()

                    if pkg_mask_mode not in ("coord", "local", "full"):
                        raise ValueError(
                            f"unsupported FEDPHE_PKG_MASK_MODE={pkg_mask_mode!r}; "
                            f"expected coord/local/full"
                        )

                    pkg_coord_enabled = (
                            pkg_mask_mode == "coord"
                            and args.algorithm == 'ckks'
                            and bool(getattr(args, "kgc_pkg_coord", True))
                            and enc_tools.get("kdc") is not None
                    )

                    pkg_local_enabled = (
                            pkg_mask_mode == "local"
                            and args.algorithm == 'ckks'
                            and enc_tools.get("kdc") is not None
                    )

                    if pkg_mask_mode == "local" and not pkg_local_enabled:
                        raise RuntimeError(
                            "Local Top-k package mode requires CKKS/ESHE "
                            "and an initialized KDC key context"
                        )
                    pkg_local_mask = None
                    pkg_global_mask = None
                    pkg_weight_info = {}
                    pkg_upload_weight = float(self_weight)
                    _pkg_residual_mode = str(
                        __import__("os").environ.get(
                            "FEDPHE_PKG_RESIDUAL_MODE",
                            "on",
                        )
                    ).strip().lower()
                    if _pkg_residual_mode not in ("on", "off"):
                        raise ValueError(
                            "unsupported "
                            "FEDPHE_PKG_RESIDUAL_MODE="
                            f"{_pkg_residual_mode!r}; "
                            "expected on/off"
                        )
                    _pkg_residual_candidate_nonzero = 0
                    _pkg_residual_candidate_l2 = 0.0
                    residual_arr = np.asarray([], dtype=np.float64)

                    if pkg_coord_enabled or pkg_local_enabled:
                        if pkg_residual_list is None or len(pkg_residual_list) != len(upload_params_list):
                            pkg_residual_list = [0.0] * len(upload_params_list)

                        pending_upload_params = (
                                np.asarray(upload_params_list, dtype=np.float64)
                                + np.asarray(pkg_residual_list, dtype=np.float64)
                        ).tolist()

                        _pkg_residual_expected_len = int(
                            len(upload_params_list)
                        )

                        if (
                            pkg_residual_list is None
                            or len(pkg_residual_list)
                            != _pkg_residual_expected_len
                        ):
                            _pkg_residual_carry_arr = (
                                np.zeros(
                                    _pkg_residual_expected_len,
                                    dtype=np.float64,
                                )
                            )
                        else:
                            _pkg_residual_carry_arr = (
                                np.asarray(
                                    pkg_residual_list,
                                    dtype=np.float64,
                                )
                            )

                        _pkg_residual_carry_nonzero = int(
                            np.count_nonzero(
                                _pkg_residual_carry_arr
                            )
                        )

                        _pkg_residual_carry_l2 = float(
                            np.linalg.norm(
                                _pkg_residual_carry_arr
                            )
                        )

                        if _pkg_residual_mode == "off":
                            pkg_residual_list = [
                                0.0
                            ] * _pkg_residual_expected_len

                            pending_upload_params = (
                                np.asarray(
                                    upload_params_list,
                                    dtype=np.float64,
                                )
                            ).tolist()

                        logging(
                            f"[client-{rank}]"
                            f"[pkg-residual-mode] "
                            f"t={int(auth.get('t', t_now))} "
                            f"mode={_pkg_residual_mode} "
                            f"carry_in_nonzero="
                            f"{_pkg_residual_carry_nonzero} "
                            f"carry_in_l2="
                            f"{_pkg_residual_carry_l2:.6e}",
                            args,
                        )

                        pkg_local_mask = _build_local_pkg_mask(
                            pending_upload_params,
                            args.enc_batch_size,
                            args.topk,
                            method=getattr(args, "pkg_score_method", "l2"),
                            seed=getattr(args, "randk_seed", getattr(args, "seed", 42)),
                            round_id=t_now,
                            rank=rank,
                        )

                        if pkg_coord_enabled:
                            _pre_trace_batch_num = int(
                                np.ceil(
                                    total_sum
                                    / float(args.enc_batch_size)
                                )
                            )

                            _pre_trace_local_mask = (
                                _normalize_pkg_mask(
                                    pkg_local_mask,
                                    _pre_trace_batch_num,
                                )
                            )

                            _pre_trace_selected_idx0 = [
                                str(_idx)
                                for _idx, _value
                                in enumerate(_pre_trace_local_mask)
                                if int(_value) == 1
                            ]

                            _pre_trace_mask_string = "".join(
                                str(int(_value))
                                for _value
                                in _pre_trace_local_mask
                            )

                            logging(
                                f"[client-{rank}]"
                                f"[pre-kgc-local-mask] "
                                f"t={int(auth.get('t', t_now))} "
                                f"method="
                                f"{str(getattr(args, 'pkg_score_method', 'l2')).lower()} "
                                f"batch_num={_pre_trace_batch_num} "
                                f"selected="
                                f"{int(sum(_pre_trace_local_mask))} "
                                f"selected_idx0="
                                f"{','.join(_pre_trace_selected_idx0)} "
                                f"mask={_pre_trace_mask_string}",
                                args,
                            )

                        if int(t_now) > int(getattr(args, "epochs", 0)):
                            print(f"[client-{rank}][pkg-mask][stop-after-epochs] t={t_now} epochs={getattr(args, 'epochs', None)} skip KGC wait/upload", flush=True)
                            return

                        if pkg_local_enabled:
                            # Local Top-k_d baseline:
                            # use the client-specific mask directly;
                            # do not send it to KGC for package-position coordination.
                            _pkg_wait_ret = list(pkg_local_mask)
                        else:
                            _pkg_wait_ret = _wait_kgc_pkg_mask(
                                kdc_mask_q,
                                inbox,
                                rank,
                                int(auth.get("t", t_now)),
                                pkg_local_mask,
                                args,
                            )
                        def _fedphe_is_pkg_mask_like(_x):
                            if _x is None or isinstance(_x, dict) or isinstance(_x, (str, bytes)):
                                return False
                            try:
                                _lst = list(_x)
                            except TypeError:
                                return False
                            if len(_lst) == 0:
                                return False
                            try:
                                for _v in _lst:
                                    _iv = int(_v)
                                    if _iv not in (0, 1):
                                        return False
                                return True
                            except Exception:
                                return False

                        if _pkg_wait_ret is None:
                            raise RuntimeError("_wait_kgc_pkg_mask returned None")

                        pkg_weight_info = {}

                        # Case 1: _wait_kgc_pkg_mask directly returns a mask list, e.g. [0,1,1,...].
                        if _fedphe_is_pkg_mask_like(_pkg_wait_ret):
                            pkg_global_mask = list(_pkg_wait_ret)

                        # Case 2: returns (mask, weight_info) or (mask, weight_info, extra...).
                        elif isinstance(_pkg_wait_ret, (tuple, list)) and len(_pkg_wait_ret) >= 1:
                            _candidate_mask = _pkg_wait_ret[0]
                            if not _fedphe_is_pkg_mask_like(_candidate_mask):
                                _is_after_last_round = int(t_now) > int(getattr(args, "epochs", 0))
                                if _is_after_last_round:
                                    print(f"[client-{rank}][pkg-mask][shutdown] t={t_now} ignored non-mask KGC return after final round: type={type(_pkg_wait_ret)} value={repr(_pkg_wait_ret)[:120]}", flush=True)
                                    return
                                raise RuntimeError(f"_wait_kgc_pkg_mask returned invalid mask at t={t_now}: type={type(_pkg_wait_ret)} value={repr(_pkg_wait_ret)[:200]}")
                            pkg_global_mask = list(_candidate_mask)
                            for _item in _pkg_wait_ret[1:]:
                                if isinstance(_item, dict):
                                    pkg_weight_info = _item
                                    break

                        else:
                            _is_after_last_round = int(t_now) > int(getattr(args, "epochs", 0))
                            if _is_after_last_round:
                                print(f"[client-{rank}][pkg-mask][shutdown] t={t_now} ignored scalar KGC return after final round: type={type(_pkg_wait_ret)} value={repr(_pkg_wait_ret)[:120]}", flush=True)
                                return
                            raise RuntimeError(f"_wait_kgc_pkg_mask returned unsupported type at t={t_now}: type={type(_pkg_wait_ret)} value={repr(_pkg_wait_ret)[:200]}")



                        try:
                            _lw = float(pkg_weight_info.get("lambda_weight", 0.0) or 0.0)
                            if np.isfinite(_lw) and _lw > 0.0:
                                pkg_upload_weight = _lw
                        except Exception:
                            pkg_upload_weight = float(self_weight)

                        # The existing CKKS/ESHE encoder uses this internal flag
                        # to activate sparse package-mask encoding. In local mode
                        # it does NOT mean that KGC package coordination is enabled.
                        enc_tools["kdc"]["pkg_coord_enabled"] = True
                        enc_tools["kdc"]["pkg_mask_mode"] = str(pkg_mask_mode)
                        enc_tools["kdc"]["pkg_local_mask"] = list(pkg_local_mask)
                        enc_tools["kdc"]["pkg_global_mask"] = list(pkg_global_mask)

                        if pkg_coord_enabled:
                            _post_trace_batch_num = int(
                                np.ceil(
                                    total_sum
                                    / float(args.enc_batch_size)
                                )
                            )

                            _post_trace_local_mask = (
                                _normalize_pkg_mask(
                                    pkg_local_mask,
                                    _post_trace_batch_num,
                                )
                            )

                            _post_trace_global_mask = (
                                _normalize_pkg_mask(
                                    pkg_global_mask,
                                    _post_trace_batch_num,
                                )
                            )

                            if (
                                len(_post_trace_local_mask)
                                != len(_post_trace_global_mask)
                            ):
                                raise RuntimeError(
                                    "pre/post KGC mask length mismatch: "
                                    f"local="
                                    f"{len(_post_trace_local_mask)}, "
                                    f"global="
                                    f"{len(_post_trace_global_mask)}"
                                )

                            _post_trace_global_idx0 = [
                                str(_idx)
                                for _idx, _value
                                in enumerate(_post_trace_global_mask)
                                if int(_value) == 1
                            ]

                            _post_trace_global_string = "".join(
                                str(int(_value))
                                for _value
                                in _post_trace_global_mask
                            )

                            _retained_real = 0
                            _zero_placeholder = 0
                            _filtered_local = 0
                            _inactive = 0

                            for _local_value, _global_value in zip(
                                _post_trace_local_mask,
                                _post_trace_global_mask,
                            ):
                                _local_value = int(_local_value)
                                _global_value = int(_global_value)

                                if (
                                    _local_value == 1
                                    and _global_value == 1
                                ):
                                    _retained_real += 1
                                elif (
                                    _local_value == 0
                                    and _global_value == 1
                                ):
                                    _zero_placeholder += 1
                                elif (
                                    _local_value == 1
                                    and _global_value == 0
                                ):
                                    _filtered_local += 1
                                else:
                                    _inactive += 1

                            _local_selected_total = int(
                                sum(_post_trace_local_mask)
                            )

                            _global_valid_total = int(
                                sum(_post_trace_global_mask)
                            )

                            _post_skipped_total = int(
                                _filtered_local + _inactive
                            )

                            if (
                                _retained_real + _filtered_local
                                != _local_selected_total
                            ):
                                raise RuntimeError(
                                    "invalid pre/post KGC local transition"
                                )

                            if (
                                _retained_real + _zero_placeholder
                                != _global_valid_total
                            ):
                                raise RuntimeError(
                                    "invalid pre/post KGC global transition"
                                )

                            if (
                                _retained_real
                                + _zero_placeholder
                                + _filtered_local
                                + _inactive
                                != _post_trace_batch_num
                            ):
                                raise RuntimeError(
                                    "invalid pre/post KGC transition total"
                                )

                            logging(
                                f"[client-{rank}]"
                                f"[post-kgc-global-mask] "
                                f"t={int(auth.get('t', t_now))} "
                                f"batch_num={_post_trace_batch_num} "
                                f"global_valid={_global_valid_total} "
                                f"global_idx0="
                                f"{','.join(_post_trace_global_idx0)} "
                                f"mask={_post_trace_global_string}",
                                args,
                            )

                            logging(
                                f"[client-{rank}]"
                                f"[pkg-transition] "
                                f"t={int(auth.get('t', t_now))} "
                                f"batch_num={_post_trace_batch_num} "
                                f"local_selected="
                                f"{_local_selected_total} "
                                f"global_valid="
                                f"{_global_valid_total} "
                                f"retained_real="
                                f"{_retained_real} "
                                f"zero_placeholder="
                                f"{_zero_placeholder} "
                                f"filtered_local="
                                f"{_filtered_local} "
                                f"inactive={_inactive} "
                                f"post_skipped="
                                f"{_post_skipped_total}",
                                args,
                            )
                        enc_tools["kdc"]["pkg_partial_weight"] = float(pkg_weight_info.get("partial_weight", float(self_weight)) or float(self_weight))
                        enc_tools["kdc"]["pkg_coverage_score"] = float(pkg_weight_info.get("coverage_score", 0.0) or 0.0)
                        enc_tools["kdc"]["pkg_coverage_weight"] = float(pkg_weight_info.get("coverage_weight", 0.0) or 0.0)
                        enc_tools["kdc"]["pkg_lambda_weight"] = float(pkg_upload_weight)
                    elif enc_tools.get("kdc") is not None:
                        enc_tools["kdc"].pop("pkg_coord_enabled", None)
                        enc_tools["kdc"].pop("pkg_local_mask", None)
                        enc_tools["kdc"].pop("pkg_global_mask", None)
                        enc_tools["kdc"].pop("pkg_mask_mode", None)

                    # 重要：
                    # 若 upload_params_list 已经是 delta，就不要再把 prev_global_list 传进 ckks_enc 做二次差分打分；
                    # 此时 batch/slot 的重要性应直接按 |delta| 来排。
                    enc_prev_global_list = None if eshe_delta_mode else prev_global_list

                    cipher, mask = enc_params(
                        pending_upload_params,
                        enc_tools,
                        args,
                        pkg_upload_weight,
                        epoch,
                        prev_global_list=enc_prev_global_list,
                    )
                    if pkg_coord_enabled or pkg_local_enabled:
                        pkg_stats = enc_tools.get("kdc", {}).get("pkg_coord_stats", {}) or {}
                        if not pkg_stats:
                            batch_num_now = int(np.ceil(total_sum / float(args.enc_batch_size)))
                            pkg_stats = {
                                "batch_num": batch_num_now,
                                "local_selected": int(sum(_normalize_pkg_mask(pkg_local_mask, batch_num_now))),
                                "global_valid": int(sum(_normalize_pkg_mask(pkg_global_mask, batch_num_now))),
                                "real_payload": int(sum(mask)),
                                "zero_payload": 0,
                                "skipped": int(batch_num_now - sum(mask)),
                            }
                        logging(
                            f"[client-{rank}][pkg-mask] t={int(auth.get('t', t_now))} "
                            f"batch_num={int(pkg_stats.get('batch_num', 0))} "
                            f"local_selected={int(pkg_stats.get('local_selected', 0))} "
                            f"global_valid={int(pkg_stats.get('global_valid', 0))} "
                            f"real_payload={int(pkg_stats.get('real_payload', 0))} "
                            f"zero_payload={int(pkg_stats.get('zero_payload', 0))} "
                            f"skipped={int(pkg_stats.get('skipped', 0))}",
                            args,
                        )
                        if pkg_coord_enabled and bool(getattr(args, "kgc_pkg_weight_debug", True)):
                            logging(
                                f"[client-{rank}][pkg-weight] t={int(auth.get('t', t_now))} "
                                f"partial_weight={float(pkg_weight_info.get('partial_weight', float(self_weight)) or float(self_weight)):.6f} "
                                f"coverage_score={float(pkg_weight_info.get('coverage_score', 0.0) or 0.0):.6f} "
                                f"coverage_weight={float(pkg_weight_info.get('coverage_weight', 0.0) or 0.0):.6f} "
                                f"lambda_weight={float(pkg_upload_weight):.6f} "
                                f"rho={float(pkg_weight_info.get('weight_fusion_rho', getattr(args, 'kgc_pkg_weight_fusion_rho', 0.5))):.4f}",
                                args,
                            )
                        pkg_residual_list = _update_pkg_residual(
                            pending_upload_params,
                            pkg_local_mask,
                            pkg_global_mask,
                            args.enc_batch_size,
                            total_sum,
                        )
                        _pkg_residual_candidate_arr = (
                            np.asarray(
                                pkg_residual_list,
                                dtype=np.float64,
                            )
                        )

                        _pkg_residual_candidate_nonzero = int(
                            np.count_nonzero(
                                _pkg_residual_candidate_arr
                            )
                        )

                        _pkg_residual_candidate_l2 = float(
                            np.linalg.norm(
                                _pkg_residual_candidate_arr
                            )
                        )

                        if _pkg_residual_mode == "off":
                            pkg_residual_list = [
                                0.0
                            ] * len(pending_upload_params)

                        residual_arr = np.asarray(pkg_residual_list, dtype=np.float64)
                        logging(
                            f"[client-{rank}][pkg-residual] t={int(auth.get('t', t_now))} "
                            f"residual_nonzero={int(np.count_nonzero(residual_arr))} "
                            f"residual_l2={float(np.linalg.norm(residual_arr)):.6e}",
                            args,
                        )

                    logging(
                        f"[client-{rank}]"
                        f"[pkg-residual-buffer] "
                        f"t={int(auth.get('t', t_now))} "
                        f"mode={_pkg_residual_mode} "
                        f"candidate_nonzero="
                        f"{_pkg_residual_candidate_nonzero} "
                        f"candidate_l2="
                        f"{_pkg_residual_candidate_l2:.6e} "
                        f"stored_nonzero="
                        f"{int(np.count_nonzero(residual_arr))} "
                        f"stored_l2="
                        f"{float(np.linalg.norm(residual_arr)):.6e}",
                        args,
                    )

                    try:
                        _pkg_stats_for_state = pkg_stats if isinstance(pkg_stats, dict) else {}
                        _gm_len = len(pkg_global_mask) if pkg_global_mask is not None else 0
                        _lm_len = len(pkg_local_mask) if pkg_local_mask is not None else 0
                        _fallback_batch_num = int(np.ceil(total_sum / float(args.enc_batch_size)))
                        _state_batch_num = int(
                            _pkg_stats_for_state.get("batch_num", 0)
                            or _gm_len
                            or _lm_len
                            or _fallback_batch_num
                        )
                        _local_state_mask = _normalize_pkg_mask(pkg_local_mask, _state_batch_num)
                        _global_state_mask = _normalize_pkg_mask(pkg_global_mask, _state_batch_num)
                        _pkg_state_chars = []
                        for _lm, _gm in zip(_local_state_mask, _global_state_mask):
                            if int(_gm) == 1:
                                _pkg_state_chars.append("1" if int(_lm) == 1 else "2")
                            else:
                                _pkg_state_chars.append("0")
                        logging(
                            f"[client-{rank}][pkg-state] "
                            f"t={int(auth.get('t', t_now))} "
                            f"method={str(getattr(args, 'pkg_score_method', 'l2')).lower()} "
                            f"batch_num={_state_batch_num} "
                            f"state={''.join(_pkg_state_chars)}",
                            args,
                        )
                    except Exception as _pkg_state_e:
                        logging(
                            f"[client-{rank}][pkg-state][warn] "
                            f"t={int(auth.get('t', t_now))} err={_pkg_state_e}",
                            args,
                        )

                    if pkg_local_enabled:
                        _local_batch_num = int(
                            np.ceil(total_sum / float(args.enc_batch_size))
                        )

                        _expected_local_k = max(
                            1,
                            min(
                                _local_batch_num,
                                int(
                                    np.ceil(
                                        _local_batch_num
                                        * float(args.topk)
                                    )
                                ),
                            ),
                        )

                        _local_mask_norm = _normalize_pkg_mask(
                            pkg_local_mask,
                            _local_batch_num,
                        )

                        _sent_mask_norm = _normalize_pkg_mask(
                            mask,
                            _local_batch_num,
                        )

                        if _local_mask_norm != _sent_mask_norm:
                            raise RuntimeError(
                                f"Local Top-k mask mismatch at "
                                f"t={int(auth.get('t', t_now))}, "
                                f"cid={rank}"
                            )

                        _selected_count = int(sum(_sent_mask_norm))

                        if _selected_count != _expected_local_k:
                            raise RuntimeError(
                                f"Local Top-k selected count mismatch: "
                                f"expected={_expected_local_k}, "
                                f"actual={_selected_count}, "
                                f"batch_num={_local_batch_num}, "
                                f"topk={args.topk}"
                            )

                        try:
                            _cipher_slots = int(len(cipher))
                        except Exception as _cipher_len_e:
                            raise RuntimeError(
                                f"cannot determine cipher container length: "
                                f"{_cipher_len_e}"
                            )

                        def _fedphe_is_empty_cipher_slot(_value):
                            if _value is None:
                                return True

                            if isinstance(
                                _value,
                                (
                                    bool,
                                    int,
                                    float,
                                    np.integer,
                                    np.floating,
                                ),
                            ):
                                try:
                                    return float(_value) == 0.0
                                except Exception:
                                    return False

                            if isinstance(
                                _value,
                                (bytes, bytearray, list, tuple),
                            ):
                                return len(_value) == 0

                            if isinstance(_value, np.ndarray):
                                return int(_value.size) == 0

                            return False

                        if _cipher_slots == _selected_count:
                            # Compact sparse layout:
                            # one ciphertext for each selected package.
                            _cipher_layout = "compact_sparse"

                            _encrypted_payload_count = int(
                                sum(
                                    0
                                    if _fedphe_is_empty_cipher_slot(_ct)
                                    else 1
                                    for _ct in cipher
                                )
                            )

                            if (
                                _encrypted_payload_count
                                != _selected_count
                            ):
                                raise RuntimeError(
                                    f"Local Top-k cipher/mask mismatch: "
                                    f"layout={_cipher_layout}, "
                                    f"cipher_slots={_cipher_slots}, "
                                    f"encrypted_payloads="
                                    f"{_encrypted_payload_count}, "
                                    f"mask_sum={_selected_count}"
                                )

                        elif _cipher_slots == _local_batch_num:
                            # Full-aligned compatibility layout:
                            # selected positions contain ciphertexts;
                            # skipped positions contain only 0/None sentinels.
                            _cipher_layout = "full_aligned"

                            _encrypted_payload_count = 0

                            for _batch_id, (
                                _mask_value,
                                _cipher_value,
                            ) in enumerate(
                                zip(_sent_mask_norm, cipher)
                            ):
                                _is_empty = (
                                    _fedphe_is_empty_cipher_slot(
                                        _cipher_value
                                    )
                                )

                                if int(_mask_value) == 1:
                                    if _is_empty:
                                        raise RuntimeError(
                                            f"Local Top-k selected package "
                                            f"has no ciphertext: "
                                            f"batch={_batch_id}, "
                                            f"cid={rank}, "
                                            f"t={int(auth.get('t', t_now))}"
                                        )

                                    _encrypted_payload_count += 1

                                elif not _is_empty:
                                    raise RuntimeError(
                                        f"Local Top-k skipped package "
                                        f"contains a ciphertext: "
                                        f"batch={_batch_id}, "
                                        f"cid={rank}, "
                                        f"t={int(auth.get('t', t_now))}"
                                    )

                            if (
                                _encrypted_payload_count
                                != _selected_count
                            ):
                                raise RuntimeError(
                                    f"Local Top-k cipher/mask mismatch: "
                                    f"layout={_cipher_layout}, "
                                    f"cipher_slots={_cipher_slots}, "
                                    f"encrypted_payloads="
                                    f"{_encrypted_payload_count}, "
                                    f"mask_sum={_selected_count}"
                                )

                        else:
                            raise RuntimeError(
                                f"Local Top-k unsupported cipher layout: "
                                f"cipher_slots={_cipher_slots}, "
                                f"mask_sum={_selected_count}, "
                                f"batch_num={_local_batch_num}"
                            )

                        # Preserve the existing log/parser meaning:
                        # cipher_count denotes actual encrypted packages,
                        # not the number of alignment slots.
                        _cipher_count = int(
                            _encrypted_payload_count
                        )

                        logging(
                            f"[client-{rank}]"
                            f"[local-topk-cipher-layout] "
                            f"t={int(auth.get('t', t_now))} "
                            f"layout={_cipher_layout} "
                            f"cipher_slots={_cipher_slots} "
                            f"encrypted_payloads="
                            f"{_encrypted_payload_count} "
                            f"mask_sum={_selected_count}",
                            args,
                        )

                        _selected_idx = [
                            str(_b + 1)
                            for _b, _v in enumerate(_sent_mask_norm)
                            if int(_v) == 1
                        ]

                        _mask_string = "".join(
                            str(int(_v))
                            for _v in _sent_mask_norm
                        )

                        logging(
                            f"[client-{rank}][local-topk-mask] "
                            f"pkg_mode=local "
                            f"t={int(auth.get('t', t_now))} "
                            f"batch_num={_local_batch_num} "
                            f"selected={_selected_count} "
                            f"cipher_count={_cipher_count} "
                            f"real_payload={_selected_count} "
                            f"zero_payload=0 "
                            f"skipped={_local_batch_num - _selected_count} "
                            f"selected_idx={','.join(_selected_idx)} "
                            f"mask={_mask_string}",
                            args,
                        )

                    _send_with_upload_traffic(pipe, [rank, mask, cipher, auth], rank, auth, args, mode="topk_enc")

                    # enc_end = time.time()
                    # logging("id:{},enc time:{}".format(rank,enc_end-enc_begin),args)
                    # lock.acquire()
                    # logging("client {}, send mask {}.".format(rank,mask),args)
                    # lock.release()
                elif args.isSpars == 'randk':
                    # 选择 Rand-K 随机稀疏上传 策略（每轮按共享随机性选 K 个位置）。
                    cipher, randk_list = enc_params(upload_params_list, enc_tools, args, self_weight, epoch=epoch)
                    # 仅在 0 号客户端 打一条日志，记录本轮选了哪些位置（randk_list）。
                    # 原因：每个客户端都打日志会很吵；只用一个代表客户端记录即可，便于调试复现。
                    if rank == 0:
                        logging("epoch:{},rand_K:{}".format(epoch, randk_list), args)
                    _send_with_upload_traffic(pipe, [rank, cipher, auth], rank, auth, args, mode="enc")

                elif args.isSpars == 'full':
                    # 选择 全量上传（不做稀疏）。通信量最大，但实现简单。
                    # enc_begin = time.time()
                    cipher = enc_params(upload_params_list, enc_tools, args, self_weight, epoch=epoch)
                    _send_with_upload_traffic(pipe, [rank, cipher, auth], rank, auth, args, mode="enc")
                    # enc_end = time.time()
                    # logging("id:{},enc time:{}".format(rank,enc_end-enc_begin),args)
            else:
                # enc=False 明文基线也必须每轮携带“当前轮 t_now”的完整 KDC auth。
                # 否则第 1 轮以后会复用旧 commitment，导致服务端 expected_c_hex 与客户端 c_hex 不一致。
                # enc=False 是明文 FedBiOT/FedAvg sanity baseline，不属于加密上传协议。
                # 因此不等待/要求 KDC commitment；服务端在 enc=False 下也应跳过 KDC-auth。
                # 正式隐私保护方案 enc=True 时仍然走完整 KDC-auth。
                auth = {"t": int(t_now), "cid": int(rank), "plain_baseline": True}
                if pp_decision is not None:
                    auth["pp_meta"] = {
                        "server_selected": True,
                        "participate": True,
                        "task": str(pp_decision.get("task", "")),
                        "adapter_profile": str(pp_decision.get("adapter_profile", "")),
                        "adapter_layers": list(pp_decision.get("adapter_layers", [])),
                        "task_head": str(pp_decision.get("task_head", "default")),
                        "self_select_p": float(pp_decision.get("self_select_p", 1.0)),
                    }
                _send_with_upload_traffic(pipe, [rank, params_list, auth], rank, auth, args, mode="plain")
        # lock.acquire()
        # logging("client {}, send params {}.".format(rank,params_list[0]),args)
        # lock.release()

        # 若服务器已发停止信号则跳出
        if flag.value:
            break

            # 等待服务器完成聚合
        # Waiting for server aggregation
        # agg_event 事件释放后，从 queue 收全局结果：
        #  involved_frac：参与客户端数或掩码计数和（用于做平均/还原）。
        #  global_weights：聚合后的密文或明文（视加密算法/稀疏）。
        agg_event.wait()

        global_list = queue.get()
        involved_frac = global_list[0]
        global_weights = global_list[1]

        server_payload_mode = None
        server_t_round = None
        if isinstance(global_weights, dict):
            server_payload_mode = global_weights.get('payload_mode')
            server_t_round = global_weights.get('t_round')

        server_noop_broadcast = (
            isinstance(global_weights, dict)
            and global_weights.get("type") == "pp_noop"
        )
        if server_noop_broadcast:
            noop_reason = str(global_weights.get("reason", "unknown"))
            if prev_global_list is None:
                prev_global_list, params_num, layer_shape = params_tolist(model)
            global_weights = list(prev_global_list)
            params_list = list(global_weights)
            total_sum = len(global_weights)
            lock.acquire()
            logging(
                f"[client-{rank}][PP][noop] t={int(epoch) + 1} "
                f"reason={noop_reason} restore=pre_round_state",
                args,
            )
            lock.release()

        # 兜底：理论上所有客户端现在都会先完成本地训练并得到 params_list / params_num /
        # layer_shape / total_sum；但为兼容异常分支或未来改动，仍在“解密/还原前”做一次懒初始化检查。
        if params_list is None or params_num is None or layer_shape is None:
            params_list, params_num, layer_shape = params_tolist(model)
        if total_sum is None:
            total_sum = sum(params_num.values())

        # 如有加密：解密与还原
        loaded_round_broadcast = False

        if (not server_noop_broadcast) and args.enc:
            if isinstance(global_weights, dict) and global_weights.get("type") == "plain_params":
                payload = list(global_weights.get("payload", []))
                if server_payload_mode == "round_full":
                    # 服务端已经解密并广播 {adapter/head, emulator} 的完整 round state。
                    round_params_list, round_params_num, round_layer_shape = round_params_tolist(model)
                    round_total_sum = sum(round_params_num.values())
                    payload = payload[:round_total_sum]

                    params_tomodel_round(
                        model,
                        payload,
                        round_params_num,
                        round_layer_shape,
                    )
                    loaded_round_broadcast = True

                    # 写回后重新导出 adapter-only 视图，供下一轮上传/选端继续使用。
                    global_weights, params_num, layer_shape = params_tolist(model)
                    params_list = list(global_weights)
                    total_sum = sum(params_num.values())
                else:
                    # full/delta 已在服务端侧解密并打包成明文。full 直接写回；
                    # delta 先恢复成完整 adapter 参数。
                    payload = payload[:total_sum]
                    if server_payload_mode == "delta":
                        if prev_global_list is None:
                            base_global = [0.0] * len(payload)
                        else:
                            base_global = list(prev_global_list)
                            if len(base_global) < len(payload):
                                base_global += [0.0] * (len(payload) - len(base_global))
                        global_weights = (
                                np.asarray(base_global[:len(payload)], dtype=np.float64)
                                + np.asarray(payload, dtype=np.float64)
                        ).tolist()
                    else:
                        global_weights = payload
            elif args.isSpars == 'topk':
                sum_masks = involved_frac
                dec_t_round = server_t_round if server_t_round is not None else int(t_now)

                # 支持两种下发格式：
                # 1) 服务端已解密后的明文广播：{"type":"plain_params", "payload": ...}
                # 2) 旧路径下发密文：{"type":"cipher_params", "payload": ...} 或直接密文列表
                decoded_weights = _as_pylist(
                    dec_params(global_weights, sum_masks, enc_tools, args, t_round=dec_t_round)
                )

                if server_payload_mode == 'round_full':
                    # 严格遵循 FedBiOT：服务器广播的是 {emulator LoRA, adapter LoRA} 这一对参数。
                    round_params_list, round_params_num, round_layer_shape = round_params_tolist(model)
                    round_total_sum = sum(round_params_num.values())
                    decoded_round_weights = decoded_weights[:round_total_sum]

                    params_tomodel_round(
                        model,
                        decoded_round_weights,
                        round_params_num,
                        round_layer_shape,
                    )
                    loaded_round_broadcast = True

                    # round broadcast 写回完成后，重新导出 adapter-only 视图，
                    # 供下一轮 ESHE delta、MinHash 选端等 FedPHE 逻辑继续使用。
                    global_weights, params_num, layer_shape = params_tolist(model)
                    params_list = list(global_weights)
                    total_sum = sum(params_num.values())
                else:
                    decoded_weights = decoded_weights[:total_sum]

                    # ESHE delta 模式下，服务端/本地解密拿到的是“相对上一轮全局模型的增量”，
                    # 客户端必须先恢复成“完整 adapter 全局参数”，再回写模型。
                    need_restore_delta = (server_payload_mode == 'delta') or (
                            server_payload_mode is None and eshe_delta_mode
                    )

                    if need_restore_delta:
                        if prev_global_list is None:
                            base_global = [0.0] * len(decoded_weights)
                        else:
                            base_global = list(prev_global_list)
                            if len(base_global) < len(decoded_weights):
                                base_global = base_global + [0.0] * (len(decoded_weights) - len(base_global))

                        global_weights = (
                                np.asarray(base_global[:len(decoded_weights)], dtype=np.float64)
                                + np.asarray(decoded_weights, dtype=np.float64)
                        ).tolist()
                    elif server_payload_mode == 'full':
                        # 服务端已经把完整 adapter 参数广播下来了，直接使用即可。
                        global_weights = decoded_weights
                    else:
                        # 旧路径/非 delta 路径：把未收到的 batch 用上一轮全局参数补回，
                        # 避免 topk 缺失批次被错误写成 0。
                        global_weights = _restore_missing_batches(
                            decoded_weights,
                            prev_global_list,
                            sum_masks,
                            args.enc_batch_size,
                        )

            elif args.isSpars == 'randk':
                global_weights = _as_pylist(dec_params(global_weights, sum_masks, enc_tools, args, randk_list))
                global_weights = global_weights[:total_sum]
            else:
                global_weights = _as_pylist(dec_params(global_weights, sum_masks, enc_tools, args) / involved_frac)
                global_weights = global_weights[:total_sum]
        elif not server_noop_broadcast:
            # [FIX][FedBiOT][plain] enc=False 明文 FedBiOT baseline 也可能收到服务器广播的 round_full。
            # round_full 表示 {adapter LoRA, emulator LoRA, optional task head}，
            # 不能再按普通 adapter 向量除以 involved_frac 后写回。
            if isinstance(global_weights, dict) and global_weights.get("type") == "plain_params":
                payload = list(global_weights.get("payload", []))
                if server_payload_mode == "round_full":
                    round_params_list, round_params_num, round_layer_shape = round_params_tolist(model)
                    round_total_sum = sum(round_params_num.values())
                    payload = payload[:round_total_sum]

                    params_tomodel_round(
                        model,
                        payload,
                        round_params_num,
                        round_layer_shape,
                    )
                    loaded_round_broadcast = True

                    # round_full 写回完成后，重新导出 adapter-only 视图，
                    # 供下一轮本地训练、上传和 FedAvg 使用。
                    global_weights, params_num, layer_shape = params_tolist(model)
                    params_list = list(global_weights)
                    total_sum = sum(params_num.values())
                else:
                    # full 表示服务器已经下发平均后的 adapter/head 参数，不需要再除以 involved_frac。
                    global_weights = payload
            else:
                global_weights = (np.array(global_weights) / involved_frac).tolist()

        # lock.acquire()
        # print('client{},receive{}'.format(rank,global_weights[0]))
        # lock.release()
        # 回写全局权重到本地模型:含义：把当前本地模型参数再展平一遍，拿到：params_list：本地旧参数的一维列表（用于稀疏“0 占位”回填）。
        # params_num：每层有多少个参数（计数）。layer_shape：每层参数的原始形状（回写时要 reshape）。
        # 为什么需要本地旧参数：Top-K/Rand-K 下，服务器的全局数组里没被上传的位置常用 0 做占位；回写时要用本地旧值替换这些 0，避免把真实参数抹成 0。
        if params_list is None or params_num is None or layer_shape is None:
            params_list, params_num, layer_shape = params_tolist(model)
        if total_sum is None:
            total_sum = sum(params_num.values())

        if not loaded_round_broadcast:
            load_fallback = prev_global_list if prev_global_list is not None else None
            if args.isSpars == 'topk':
                # 经过上面的 delta/full/缺失 batch 恢复后，global_weights 已经是“完整可写回 adapter 参数”。
                load_fallback = global_weights

            params_tomodel(model, global_weights, params_num, layer_shape, args, params_list,
                           fallback_list=load_fallback)
        # [FIX] 每轮收到全局模型后重置本地优化器状态（避免 Adam 动量跨轮污染）
        optimizer = _build_client_optimizer(model, args)

        # 可选：本地评估并上报
        # 评估后通过管道回传指标（此处条件为 args.enc，但也可无关）。


        if args.enc:
            try:
                if use_multi_gpu_slot_lock:
                    runtime_gpu_lock.acquire()
                    try:
                        model.to(runtime_device)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        client_acc, client_loss = test_epoch(model, runtime_device, test_loader)
                    finally:
                        model.to("cpu")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        runtime_gpu_lock.release()
                else:
                    client_acc, client_loss = test_epoch(model, runtime_device, test_loader)

                t_now = epoch + 1
                acc_pipe.send([rank, client_acc, client_loss])
                print('client{},acc:{},loss:{}'.format(rank, client_acc, client_loss))
            except Exception as e:
                # 把异常发回服务端，避免服务端只能看到 EOFError/空回包
                err = {
                    "error": type(e).__name__,
                    "rank": rank,
                    "detail": traceback.format_exc()[:2000]
                }
                try:
                    acc_pipe.send(err)
                except Exception:
                    pass
                # 客户端本地也打印一份
                print(f"[client-{rank}][acc][error] {err['error']}\n{err['detail']}")
                # 不要让进程直接无声死亡
                raise

        # 可选：客户端选择（MinHash）
        # 发送本客户端的哈希签名给服务器，用于下一轮筛选。
        if args.isSelection:
            t_now = epoch + 1
            hash_dir = os.path.join(args.data_dir, "selection_hashes")
            os.makedirs(hash_dir, exist_ok=True)
            hash_file = os.path.join(hash_dir, f"{args.dataset}_r{int(t_now)}_c{int(rank)}.pkl")

            try:
                hash_begin = time.time()

                # MinHash 必须比较：
                #   服务器本轮聚合后的 global_weights
                #   vs
                #   当前客户端“本轮本地训练结束时”的 local params
                # 不能直接用后面可能被 round_full 广播覆盖掉的 params_list。
                hash_source_params = selection_local_params_list
                if hash_source_params is None:
                    hash_source_params = params_list if params_list is not None else global_weights

                client_hash = minHash(rank, random_R, global_weights, hash_source_params, args)
                hash_cost = time.time() - hash_begin

                if isinstance(client_hash, np.ndarray):
                    client_hash = client_hash.tolist()
                elif not isinstance(client_hash, list):
                    client_hash = list(client_hash)

                # 先落盘，再走 queue；这样即使 multiprocessing.Queue 在重负载下投递失败/延迟，
                # server 也可以通过 sidecar 文件补齐本轮 hash。
                with open(hash_file, "wb") as f:
                    pickle.dump(
                        {"cid": int(rank), "round": int(t_now), "sketch": client_hash},
                        f,
                        protocol=pickle.HIGHEST_PROTOCOL
                    )

                try:
                    hash_queue.put([rank, int(t_now), client_hash])
                    lock.acquire()
                    logging(
                        f"[client-{rank}][selection] round={int(t_now)} hash_ready len={len(client_hash)} "
                        f"cost={hash_cost:.2f}s queue=ok sidecar={os.path.basename(hash_file)}",
                        args
                    )
                    lock.release()
                except Exception as qe:
                    lock.acquire()
                    logging(
                        f"[client-{rank}][selection][warn] hash_queue.put failed, fallback to sidecar file only. "
                        f"hash_cost={hash_cost:.2f}s err={type(qe).__name__}: {repr(qe)}",
                        args
                    )
                    lock.release()


            except Exception as e:

                # 兜底策略：即使 MinHash 失败，也发一个固定长度的 fallback sketch，

                # 保证服务端不会因为收不到该客户端 hash 而长时间阻塞。

                # 这里按“当前 minHash 正常输出长度”构造一致长度的 fallback，

                # 避免 fallback 长度和正常 hash 长度不一致。

                try:

                    _fallback_len = len(minHash(rank, random_R, global_weights, global_weights, args))

                except Exception:

                    _fallback_len = 8 * int(getattr(args, 'sim_len', 200)) + 108

                fallback_hash = [int(rank)] * int(_fallback_len)

                try:

                    with open(hash_file, "wb") as f:

                        pickle.dump(

                            {"cid": int(rank), "round": int(t_now), "sketch": fallback_hash},

                            f,

                            protocol=pickle.HIGHEST_PROTOCOL

                        )

                except Exception:

                    pass

                try:
                    hash_queue.put([rank, int(t_now), fallback_hash])
                except Exception:
                    pass

                lock.acquire()
                logging(
                    f"[client-{rank}][selection][warn] minHash failed, sent fallback sketch instead. "
                    f"err={type(e).__name__}: {repr(e)}",
                    args)
                lock.release()

            # 若 flag.value: break 再次检查终止。
            if flag.value:
                break

            # Wait for server to make client selection
            # 等待服务器完成选择并下发名单。
            #
            # 关键修复：
            # 1) 不能只做一次长时间 e_server.wait(timeout=...)，因为最后一轮训练结束后，
            #    server 可能已经写好了 selected 文件并准备退出，此时若事件被快速清掉/或 client
            #    尚未来得及醒来，就会在这里误报 timeout。
            # 2) 因此改成“小步轮询 + 检查 flag.value”：
            #    - 正常轮次：等到 e_server 被置位后读取 selected 文件；
            #    - 最后一轮：如果 server 已经结束（flag.value=True），客户端直接正常退出，不再把它当成错误。
            selection_wait_s = float(getattr(args, 'selection_timeout_s', 180)) + 30.0

            # 这里不能只用 selection_timeout_s 来当“客户端等 server 选端结果”的硬超时。
            # 原因是：
            # 1) server 生成 selected 文件之前，还要先等所有客户端完成本轮 acc/loss 回传；
            # 2) 在 MNIST_VLM + ESHE(topk) + 多卡槽位锁 下，最早完成 eval 的客户端会明显早于最慢客户端；
            # 3) 因而“最早完成的客户端”等待 selected 的时间，往往会远大于 selection 本身耗时。
            #
            # 所以这里把等待上限与 server 侧评估等待预算对齐，避免最早完成的客户端误报 timeout。
            acc_wait_hint_s = getattr(args, "acc_timeout_s", None)
            if acc_wait_hint_s is None:
                if bool(getattr(args, "enc", False)) and (getattr(args, "algorithm", "") == "ckks") \
                        and bool(getattr(args, "isBatch", False)) and (getattr(args, "isSpars", "") == "topk"):
                    acc_wait_hint_s = 3600.0
                else:
                    acc_wait_hint_s = 600.0
            else:
                acc_wait_hint_s = float(acc_wait_hint_s)

            round_wait_hint_s = float(getattr(args, 'round_time_timeout_s', 0) or 0)

            # 取一个更稳妥的硬超时：
            # - 至少不小于原 selection_wait_s
            # - 同时参考 server 侧可能的评估/回传等待预算
            # - 再额外留 120s 缓冲
            # - 但也设置上界，避免真正异常时无限卡住
            selection_result_wait_s = max(
                selection_wait_s,
                min(max(acc_wait_hint_s, round_wait_hint_s) + 120.0, 7200.0)
            )

            _sel_begin = time.time()
            _got_selection_signal = False
            _next_wait_warn = 30.0

            while True:
                # 每次只等 1 秒，避免最后一轮 server 已结束但客户端还在长时间阻塞
                if e_server.wait(timeout=1.0):
                    _got_selection_signal = True
                    break

                # server 已宣布结束：这是正常收尾，不应报错
                if flag.value:
                    break

                waited_s = time.time() - _sel_begin

                # 长等时打点，便于之后对日志定位，不影响流程
                if waited_s >= _next_wait_warn:
                    lock.acquire()
                    logging(
                        f"[client-{rank}][selection][wait] epoch={epoch} still waiting for server selection result. "
                        f"waited={waited_s:.1f}s, hard_timeout={selection_result_wait_s:.1f}s",
                        args
                    )
                    lock.release()
                    _next_wait_warn += 30.0

                if waited_s >= selection_result_wait_s:
                    raise RuntimeError(
                        f"client {rank} timeout waiting for server selection result at epoch {epoch}. "
                        f"waited {selection_result_wait_s:.1f}s"
                    )

            # 若 server 已结束，则直接退出客户端主循环，不再要求必须读到下一轮 selected 文件
            if flag.value and not _got_selection_signal:
                break

            # 读取二进制文件，pickle.loads 两次（看写入方式）：得到
            # clients_share：被选中的客户端列表
            # clients_weights：对应权重
            selected_file = os.path.join(args.data_dir, args.dataset + 'selected')

            # 最后一轮附近 server 可能已经结束；若 selected 文件此时短暂不可见，则把它视为正常收尾。
            if not os.path.exists(selected_file):
                if flag.value:
                    break
                raise FileNotFoundError(f"selected file not found: {selected_file}")

            with open(selected_file, "rb") as f:
                clients_share, clients_weights = pickle.loads(f.read())
                clients_share = list(clients_share)
                clients_weights = list(clients_weights)

            # 若 rank not in clients_share: self_flag = False（本轮不上传）
            if rank not in clients_share:
                self_flag = False
            else:
                # 否则：self_flag = True 并更新 self_weight（下一轮权重）。
                self_flag = True
                idx = clients_share.index(rank)
                self_weight = clients_weights[idx]
                # epoch_end = time.time()

            epoch += 1
        else:
            # 不启用客户端选择时，也必须推进本地轮次。
            # 否则 t_now = epoch + 1 会一直等于 1，导致第 1 轮以后仍上传旧 commitment。
            epoch += 1
    # 结束与日志
    lock.acquire()
    # 打印该客户端完成；释放锁并返回。
    logging("client {} finished!".format(rank), args)
    lock.release()
    return


def _as_pylist(x):
    if isinstance(x, list):
        return x
    if hasattr(x, "tolist"):
        return x.tolist()
    try:
        return list(x)
    except TypeError:
        return [x]



def _restore_missing_batches(decoded_list, prev_list, sum_masks, batch_size):
    """Restore batches that were not received/aggregated (sum_masks[b] == 0).

    In ESHE topk/randk, the server only aggregates selected *batches*.
    Unselected batches are returned as zeros after decryption. If we directly
    load them into the model, most weights get wiped to 0 and the global model
    stays near-random (≈10% on MNIST). We should keep the *previous global*
    parameters for those missing batches.

    decoded_list: list[float] length ~= num_batches * batch_size
    prev_list:    previous global flat params (len = total_sum)
    sum_masks:    list[float] per-batch denominator (0 means missing)
    batch_size:   enc_batch_size
    """
    if prev_list is None or sum_masks is None:
        return decoded_list

    try:
        bs = int(batch_size)
        if bs <= 0:
            return decoded_list
    except Exception:
        return decoded_list

    # Work on a mutable list
    out = decoded_list if isinstance(decoded_list, list) else list(decoded_list)

    total = len(prev_list)
    # Pad prev to match out length so slicing is safe
    if len(out) > total:
        prev_pad = list(prev_list) + [0.0] * (len(out) - total)
    else:
        prev_pad = list(prev_list)

    # Restore missing batches
    for b, denom in enumerate(sum_masks):
        try:
            if float(denom) != 0.0:
                continue
        except Exception:
            # If denom is not numeric, skip restoration for safety
            continue

        s = b * bs
        if s >= total:
            break
        e = min(s + bs, total)
        out[s:e] = prev_pad[s:e]

    return out

# 测试封装
def test(args, model, device, dataset, kwargs):
    torch.manual_seed(args.seed)  # 固定种子（可复现）。

    test_loader = torch.utils.data.DataLoader(dataset, **kwargs)  # 构建测试加载器。

    return test_epoch(model, device, test_loader)  # 直接调用下方 test_epoch。


# 训练一轮：train_epoch(...)
def train_epoch(epoch, args, model, device, data_loader, optimizer, rank):
    model.to(device)
    model.train()
    loss_fn = torch.nn.CrossEntropyLoss(
        label_smoothing=float(getattr(args, "ce_label_smoothing", 0.05))
    )

    max_local_steps = -1
    if getattr(args, "dataset", None) in VLM_DATASETS:
        max_local_steps = int(getattr(args, "vlm_local_steps", 30))

    step_cnt = 0

    # FedProx: constrain local client updates under Non-IID to reduce client drift.
    fedprox_mu = float(os.environ.get("FEDPROX_MU", "0.0"))
    fedprox_refs = None
    if fedprox_mu > 0:
        fedprox_refs = OrderedDict(
            (name, param.detach().clone())
            for name, param in model.named_parameters()
            if param.requires_grad
        )

    def _snapshot_trainable_params():
        return OrderedDict(
            (name, param.detach().cpu().clone())
            for name, param in model.named_parameters()
            if param.requires_grad
        )

    def _restore_trainable_params(snapshot):
        named_params = dict(model.named_parameters())
        for name, tensor in snapshot.items():
            if name not in named_params:
                continue
            named_params[name].data.copy_(
                tensor.to(named_params[name].device, dtype=named_params[name].dtype)
            )

    for batch_idx, batch in enumerate(data_loader):
        safe_snapshot = _snapshot_trainable_params()

        if isinstance(batch, dict):
            images = batch["images"]
            target = batch["labels"].to(device)
            texts = batch.get("texts", None)

            if str(getattr(args, "vlm_task_mode", "classification")).strip().lower() == "multilabel":
                target = batch["multi_labels"].to(device).float()
                output = model(images, texts=texts) if texts is not None else model(images)
            elif str(getattr(args, "vlm_task_mode", "classification")).strip().lower() == "generation":
                target_texts = batch.get("target_texts", None)
                if target_texts is None:
                    raise RuntimeError("generation mode requires target_texts in batch.")
                loss = model(images, texts=texts, target_texts=target_texts)
                output = None
            else:
                output = model(images, texts=texts) if texts is not None else model(images)
        else:
            data, target = batch
            output = model(data.to(device))
            target = target.to(device)

        if output is not None and not torch.isfinite(output).all():
            _restore_trainable_params(safe_snapshot)
            optimizer.zero_grad(set_to_none=True)
            logging(
                f"[client-{rank}][train][warn] non-finite forward detected at local epoch={epoch}, batch={batch_idx}; "
                f"rollback this local step and stop local update for this round.",
                args,
            )
            break

        if output is not None:
            if str(getattr(args, "vlm_task_mode", "classification")).strip().lower() == "multilabel":
                loss = F.binary_cross_entropy_with_logits(output, target)
            else:
                loss = loss_fn(output, target)
        if fedprox_mu > 0 and fedprox_refs is not None:
            named_params_for_prox = dict(model.named_parameters())
            prox_loss = torch.zeros((), device=device, dtype=torch.float32)
            for prox_name, prox_ref in fedprox_refs.items():
                if prox_name not in named_params_for_prox:
                    continue
                prox_param = named_params_for_prox[prox_name]
                prox_loss = prox_loss + torch.sum(
                    (prox_param.float() - prox_ref.to(prox_param.device).float()) ** 2
                )
            loss = loss + 0.5 * fedprox_mu * prox_loss

        if not torch.isfinite(loss):
            _restore_trainable_params(safe_snapshot)
            optimizer.zero_grad(set_to_none=True)
            logging(
                f"[client-{rank}][train][warn] non-finite loss detected at local epoch={epoch}, batch={batch_idx}; "
                f"rollback this local step and stop local update for this round.",
                args,
            )
            break

        optimizer.zero_grad()
        loss.backward()

        trainable_params = model.get_trainable_parameters() if hasattr(model, "get_trainable_parameters") \
            else [p for p in model.parameters() if p.requires_grad]

        bad_grad = False
        for param in trainable_params:
            if param.grad is not None and (not torch.isfinite(param.grad).all()):
                bad_grad = True
                break

        if bad_grad:
            _restore_trainable_params(safe_snapshot)
            optimizer.zero_grad(set_to_none=True)
            logging(
                f"[client-{rank}][train][warn] non-finite gradient detected at local epoch={epoch}, batch={batch_idx}; "
                f"rollback this local step and stop local update for this round.",
                args,
            )
            break

        grad_clip_norm = float(getattr(args, "vlm_grad_clip_norm", 1.0))
        if grad_clip_norm > 0 and getattr(args, "dataset", None) in VLM_DATASETS:
            torch.nn.utils.clip_grad_norm_(
                trainable_params,
                max_norm=grad_clip_norm,
            )

        optimizer.step()

        bad_param = False
        for param in trainable_params:
            if not torch.isfinite(param.detach()).all():
                bad_param = True
                break

        if bad_param:
            _restore_trainable_params(safe_snapshot)
            optimizer.zero_grad(set_to_none=True)
            logging(
                f"[client-{rank}][train][warn] non-finite parameter detected after step at local epoch={epoch}, batch={batch_idx}; "
                f"rollback this local step and stop local update for this round.",
                args,
            )
            break

        step_cnt += 1
        if max_local_steps > 0 and step_cnt >= max_local_steps:
            break


def test_epoch(model, device, data_loader):
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    test_loss = 0

    with torch.no_grad():
        for batch in data_loader:
            if isinstance(batch, dict) and str(getattr(getattr(model, "args", None), "vlm_task_mode", "classification")).strip().lower() == "multilabel":
                images = batch["images"]
                texts = batch.get("texts", None)
                target = batch["multi_labels"].to(device).float()

                output = model(images, texts=texts) if texts is not None else model(images)
                loss = F.binary_cross_entropy_with_logits(output, target, reduction='sum')
                test_loss += float(loss.item()) / max(1, target.size(1))

                probs = torch.sigmoid(output)
                pred = probs >= 0.5

                # ensure at least one positive label
                empty = pred.sum(dim=1) == 0
                if empty.any():
                    max_idx = probs[empty].argmax(dim=1)
                    pred[empty] = False
                    pred[empty, max_idx] = True

                correct += pred.eq(target.bool()).all(dim=1).sum().item()
                total += int(target.size(0))
                continue

            if isinstance(batch, dict) and str(getattr(getattr(model, "args", None), "vlm_task_mode", "classification")).strip().lower() == "generation":
                images = batch["images"]
                texts = batch.get("texts", None)
                target_texts = batch.get("target_texts", None)
                if target_texts is None:
                    raise RuntimeError("generation mode evaluation requires target_texts in batch.")

                loss = model(images, texts=texts, target_texts=target_texts)
                test_loss += float(loss.item()) * len(target_texts)

                label_names = list(getattr(model, "label_names", []))
                if len(label_names) == 0:
                    raise RuntimeError("generation scoring eval requires model.label_names / --emotion_labels.")

                label_names = [str(x).strip() for x in label_names]
                scores = model.score_label_candidates(texts, label_names)
                pred_indices = scores.argmax(dim=1).detach().cpu().tolist()

                max_eval = int(getattr(getattr(model, "args", None), "generation_eval_max_samples", 0) or 0)
                debug_n = int(getattr(getattr(model, "args", None), "generation_debug_print", 0) or 0)

                def norm(x):
                    return str(x).strip().replace(" ", "").replace("\n", "").replace("\r", "")

                for j, gold in enumerate(target_texts):
                    pred_label = label_names[int(pred_indices[j])]
                    pred_norm = norm(pred_label)
                    gold_norm = norm(gold)

                    if debug_n > 0 and total < debug_n:
                        topk = min(3, len(label_names))
                        top_ids = scores[j].detach().cpu().topk(topk).indices.tolist()
                        top_str = [(label_names[int(k)], round(float(scores[j, int(k)].detach().cpu()), 4)) for k in top_ids]
                        print(f"[GEN-SCORE-DEBUG] idx={total} gold={gold!r} pred={pred_label!r} top3={top_str}", flush=True)

                    if pred_norm == gold_norm:
                        correct += 1
                    total += 1

                    if max_eval > 0 and total >= max_eval:
                        break

                if max_eval > 0 and total >= max_eval:
                    break

                continue

            if isinstance(batch, dict):
                images = batch["images"]
                target = batch["labels"].to(device)
                texts = batch.get("texts", None)
                output = model(images, texts=texts) if texts is not None else model(images)
            else:
                data, target = batch
                output = model(data.to(device))
                target = target.to(device)

            test_loss += F.cross_entropy(output, target, reduction='sum')
            pred = output.max(1)[1]
            correct += pred.eq(target).sum().item()

    mode = str(getattr(getattr(model, "args", None), "vlm_task_mode", "classification")).strip().lower()
    if mode in ("generation", "multilabel") and total > 0:
        denom = total
    else:
        denom = len(data_loader.dataset)

    test_loss /= denom
    client_acc = correct / denom

    test_loss = round(float(test_loss), 3)
    client_acc = round(client_acc, 4) * 100
    return client_acc, test_loss


# Encrypt all parameters of a client
# 把本地展平后的参数列表 params_list 按所选算法（CKKS/Paillier/BFV）加密，并按稀疏策略（full/topk/randk）打包好要发给服务器的载荷。
def enc_params(params_list, enc_tools, args, self_weight, epoch=0, prev_global_list=None):
    kdc_ctx = enc_tools.get("kdc")  # None or dict
    P_rank = self_weight
    if kdc_ctx is not None:
        a0 = kdc_ctx["a0"];
        S_i = kdc_ctx["S_i"];
        S = kdc_ctx["S"];
        B = kdc_ctx["B"];
        pp = kdc_ctx["pp"]
    if args.algorithm == 'ckks':
        # 目标：定位 CKKS 上下文文件（包含加密参数、公钥、可选私钥等序列化信息）。
        ckks_file = os.path.join(args.data_dir, 'context_params')
        # 二进制方式读取上下文（TenSEAL 的 context 序列化内容）。
        with open(ckks_file, "rb") as f:
            params = f.read()
        # 用 TenSEAL 反序列化成 CKKS 上下文对象 ckks_ctx（里头包含公钥，若序列化时保存了私钥，也包含私钥）。
        ckks_ctx = ts.context_from(params)
        # 调你自定义的 ckks_enc(...) 完成 编码→打包→加密。
        return ckks_enc(
            params_list,
            ckks_ctx,
            P_rank,
            isBatch=args.isBatch,
            batch_size=args.enc_batch_size,
            topk=args.topk,
            round=epoch,
            randk_seed=args.randk_seed,
            kdc_ctx=kdc_ctx,
            is_spars=args.isSpars,
            prev_global_list=prev_global_list,
        )
    elif args.algorithm == 'paillier':
        cls_paillier = enc_tools['cls_paillier']
        return paillier_enc(params_list, cls_paillier, args)
    elif args.algorithm == 'bfv':
        bfv_file = os.path.join(args.data_dir, 'bfv_ctx')
        with open(bfv_file, "rb") as f:
            params = f.read()
        bfv_ctx = ts.context_from(params)
        return bfv_enc(params_list, bfv_ctx, args)
    else:
        raise ValueError("please select valid algorithm")


def ckks_dec_eshe(cipher_list, kdc_ctx, sum_masks, batch_size, t_round):
    """
    ESHE + EP 客户端解密路径。

    关键修复
    --------
    1) 不再试探一堆 HE_Dec 的“模糊签名”，只走唯一精确签名：
           HE_Dec(pp, Ct, t_round, Keys)

    2) 解密聚合密文时，优先使用聚合密钥 S，而不是 S_i。
       旧版本通过 _get_eshe_keys_obj() 默认优先 S_i，会导致聚合密文解密口径错误。

    3) 若聚合密钥 S 路径失败，再退化尝试 S_i，仅作兼容兜底。

    说明
    ----
    这个函数不是你当前 FATAL 的直接触发点，但它本身也有问题。
    修掉它，能避免你后面切回客户端解密时继续踩雷。
    """

    if ckksConfig is None:
        raise RuntimeError("ckksConfig unavailable: cannot build EP params for ESHE decode")

    cfg = ckksConfig()

    pp = kdc_ctx.get("pp", None)
    if pp is None:
        raise RuntimeError("kdc_ctx 缺少 pp（PublicParams）")

    N_val = kdc_ctx.get("N", None)
    if N_val is None:
        N_val = 10
    N = int(N_val)

    E = kdc_ctx.get("_eshe_E", None)
    if E is None:
        try:
            E = eshe.EP_Setup(int(cfg.n), int(cfg.q0_bits), 0, 0, pp, N)
        except TypeError:
            E = eshe.EP_Setup(int(cfg.n), int(cfg.q0_bits), 0, 0, pp)
        kdc_ctx["_eshe_E"] = E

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

    n_val = int(getattr(E, "n", cfg.n))
    h = int(n_val // 2)
    if h <= 0:
        raise RuntimeError(f"Invalid EP param: E.n={n_val}, cannot compute slots")

    chunks = int(math.ceil(float(batch_size) / float(h)))
    if chunks < 1:
        chunks = 1

    plain_list = []

    ESHE_EP_SCALE = float(kdc_ctx.get("ep_scale", os.environ.get("ESHE_EP_SCALE", "128.0")))
    if ESHE_EP_SCALE <= 0:
        ESHE_EP_SCALE = 128.0

    for batch, Ct_raw in enumerate(cipher_list):
        if Ct_raw is None or (isinstance(Ct_raw, int) and Ct_raw == 0) or (float(sum_masks[batch]) == 0.0):
            plain_list.extend([0.0] * int(batch_size))
            continue

        Ct = _ensure_int_list(Ct_raw)
        if Ct is None or (isinstance(Ct, int) and Ct == 0):
            plain_list.extend([0.0] * int(batch_size))
            continue

        # 候选 key：优先 S（聚合密钥），失败再试 S_i（仅兼容）
        key_candidates = []

        K_agg = _get_eshe_keys_obj(kdc_ctx, prefer_agg=True)
        if K_agg is not None:
            key_candidates.append(("S", K_agg))

        K_cli = _get_eshe_keys_obj(kdc_ctx, prefer_agg=False)
        if K_cli is not None:
            # 避免重复对象
            if len(key_candidates) == 0 or (K_cli is not key_candidates[0][1]):
                key_candidates.append(("S_i", K_cli))

        if len(key_candidates) == 0:
            raise RuntimeError("ckks_dec_eshe: failed to rebuild any eshe.Keys object")

        best_real = None
        best_score = None
        last_exc = None

        for key_name, K_dec in key_candidates:
            try:
                M_poly = eshe.HE_Dec(pp, Ct, int(t_round), K_dec)

                ppt = eshe.PackedPlaintext()
                ppt.m = M_poly if isinstance(M_poly, list) else list(M_poly)
                ppt.T = int(getattr(E, "T", 1))
                ppt.chunks = int(chunks)
                ppt.slot_count_per_poly = int(h)

                M_real_raw = eshe.EP_DcdUnpk(E, pp, ppt)
                M_real = [float(x) / ESHE_EP_SCALE for x in M_real_raw]

                denom = float(sum_masks[batch])
                if denom > 0.0:
                    M_real = [x / denom for x in M_real]

                if len(M_real) < int(batch_size):
                    M_real = M_real + [0.0] * (int(batch_size) - len(M_real))
                else:
                    M_real = M_real[: int(batch_size)]

                arr = np.abs(np.asarray(M_real, dtype=np.float64))
                if arr.size == 0:
                    score = (float("inf"), float("inf"), float("inf"))
                else:
                    score = (
                        float(np.percentile(arr, 99)),
                        float(np.max(arr)),
                        float(np.mean(arr)),
                    )

                if (best_score is None) or (score < best_score):
                    best_score = score
                    best_real = M_real

            except Exception as e:
                last_exc = e
                continue

        if best_real is None:
            print(f"[Client][Dec] HE_Dec/EP_DcdUnpk failed in batch {batch}: {last_exc}")
            best_real = [0.0] * int(batch_size)

        plain_list.extend(best_real)

    return plain_list


# Decrypt all parameters of a client
# 客户端侧对服务器返回的聚合密文进行解密；并按策略（full/topk/randk）把“逐元素和/部分和”等恢复成可回写的明文全局权重向量。
def dec_params(cipher_list, sum_masks, enc_tools, args, randk_list=[], t_round=None):
    if args.algorithm == 'ckks':
        # [ServerBroadcast] 若服务端已解密并广播明文，会把 payload 包在 dict 里发下来。
        # 这里做一次统一拆包，避免后续误走 HE_Dec。
        if isinstance(cipher_list, dict):
            msg_type = cipher_list.get('type')
            if msg_type == 'plain_params':
                return cipher_list.get('payload', [])
            if msg_type == 'cipher_params':
                cipher_list = cipher_list.get('payload', cipher_list)

        kdc_ctx = enc_tools.get("kdc", {})  # 里边应有 a0, S, B, pp（KDC 下发）
        # 仅在 批模式 & topk & 有 KDC 材料 时走 ESHE 解密
        use_eshe_topk = bool(args.isBatch) and (args.isSpars == 'topk') and kdc_ctx and hasattr(eshe, "HE_Dec")

        if use_eshe_topk:
            if t_round is None:
                # ESHE 解密需要轮次 t；与加密端 ckks_enc(round=epoch) 对齐
                raise ValueError(
                    "ESHE decryption requires t_round (the KDC commitment round t). Please pass the same t_round you used for encryption (auth['t']).")
            # 如果服务器端已解密并直接下发明文（加速/避免客户端解密卡死），
            # cipher_list 会是扁平的 float/int 列表（长度远大于 batch_num）。
            if isinstance(cipher_list, list) and len(cipher_list) >= max(1,
                                                                         int(getattr(args, "enc_batch_size", 0) or 0)):
                # 进一步：若看起来就是扁平 float 明文（server-side decrypt），直接返回
                if len(cipher_list) > 0 and isinstance(cipher_list[0], (float, np.floating)):
                    return cipher_list
                has_nested = any(
                    isinstance(x, (list, tuple, np.ndarray, bytes, bytearray, dict)) for x in cipher_list[:64])
                if not has_nested:
                    return cipher_list
            return ckks_dec_eshe(cipher_list, kdc_ctx, sum_masks, args.enc_batch_size, t_round)
        # 再次从磁盘读取 CKKS 上下文并反序列化（同样建议缓存）。
        ckks_file = os.path.join(args.data_dir, 'context_params')
        with open(ckks_file, "rb") as f:
            params = f.read()
        ckks_ctx = ts.context_from(params)
        # 从上下文拿私钥；TenSEAL 支持把私钥也序列化进 context（注意安全：私钥不应上服务器）。
        sk = ckks_ctx.secret_key()
        # 返回：明文数组（通常是 numpy.ndarray），上层会 .tolist() 并（在 full/明文场景）做 / involved_frac 或（Top-K）直接使用。
        return ckks_dec(cipher_list, ckks_ctx, sk, args.isBatch, randk_list, sum_masks, args.enc_batch_size)
    elif args.algorithm == 'paillier':
        cls_paillier = enc_tools['cls_paillier']
        total_params = enc_tools['total_params']
        return paillier_dec(cipher_list, cls_paillier, total_params, args)
    elif args.algorithm == 'bfv':
        bfv_file = os.path.join(args.data_dir, 'bfv_ctx')
        with open(bfv_file, "rb") as f:
            params = f.read()
        bfv_ctx = ts.context_from(params)
        sk = bfv_ctx.secret_key()
        return bfv_dec(cipher_list, bfv_ctx, sk, args.isBatch, args.quan_bits, args.n_clients, sum_masks,
                       args.enc_batch_size)
    else:
        raise ValueError("please select valid algorithm")  

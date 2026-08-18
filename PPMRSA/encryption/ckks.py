import tenseal as ts  # CKKS/ BFV 的 Python 库（基于 SEAL）。
import numpy as np  # 数值处理。
from encryption.encrypt import Encrypt  # 自定义的加密基类（统一接口）。
from functools import reduce  # 用来把一组对象通过二元运算折叠（比如连续相加）。
from utils.util import pseudo_random  # 项目自带的伪随机选取函数（下方 rand-k 用）。
import os

# ===== ESHE Python 包装 =====
import eshe_py as eshe  # 需提供：HE_Setup(n,p_bits,q_bits,Bs,Be) / HE_KeyGen(pp,N,k_bits,rng)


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
    """
    将底层( C/C++ ) stdout/stderr 重定向到 /dev/null，避免 eshe_py 在正常调用时刷屏输出巨量大整数。
    注意：这不是 sys.stdout 重定向，而是文件描述符级别，能屏蔽 .so 内部 printf/std::cout。
    """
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

    # 尽量在 C++ 层打印之前就重定向 stdout/stderr
    with _silence_fds():
        # 0) 优先尝试 keyword seed（有些 pybind 显式命名了参数）
        try:
            return fn(*args, seed=int(seed))
        except TypeError as e:
            last_exc = e

        # 1) positional seed
        try:
            return fn(*args, int(seed))
        except TypeError as e:
            last_exc = e

        # 2) no seed (library internal RNG)
        try:
            return fn(*args)
        except TypeError as e:
            last_exc = e

        # 3) rng object if available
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

    # 统一抛一个短错误，避免把 args 全部 repr 出来
    msg = str(last_exc).splitlines()[0] if last_exc is not None else "unknown TypeError"
    raise TypeError(f"eshe_py call failed (signature mismatch). {msg}") from None


def _get_eshe_keys_obj(kdc_ctx: dict, prefer_agg: bool = False, s_override=None):
    """
    严格重建 eshe.Keys 对象。

    关键修复
    --------
    1) 只允许走 pybind 正式构造器 Keys_from_parts；
       不再静默 fallback 到手工 Keys() 赋值。
    2) 一旦 Keys_from_parts 失败，直接抛出真实异常，避免“看起来能跑，实际上 key 已经不可信”。
    3) 保留缓存逻辑。
    """

    if kdc_ctx is None:
        return None

    cache_key = None
    if s_override is None:
        cache_key = "eshe_keys_obj_agg" if prefer_agg else "eshe_keys_obj_enc"

    if cache_key is not None and kdc_ctx.get(cache_key, None) is not None:
        return kdc_ctx[cache_key]

    def _as_int_list(x):
        if x is None:
            return None
        if isinstance(x, list):
            return [int(v) for v in x]
        if isinstance(x, np.ndarray):
            return [int(v) for v in x.tolist()]
        if isinstance(x, tuple):
            return [int(v) for v in x]
        try:
            return [int(v) for v in list(x)]
        except Exception as e:
            raise RuntimeError(f"_get_eshe_keys_obj: cannot convert to int list: {repr(e)}")

    def _as_bytes(x):
        if x is None:
            return b""
        if isinstance(x, bytes):
            return x
        if isinstance(x, bytearray):
            return bytes(x)
        if isinstance(x, np.ndarray):
            return bytes([int(v) & 0xFF for v in x.tolist()])
        if isinstance(x, list):
            return bytes([int(v) & 0xFF for v in x])
        try:
            return bytes(x)
        except Exception as e:
            raise RuntimeError(f"_get_eshe_keys_obj: cannot convert B to bytes: {repr(e)}")

    a0_part = _as_int_list(kdc_ctx.get("a0", None))
    B_part = _as_bytes(kdc_ctx.get("B", b""))

    s_client = _as_int_list(kdc_ctx.get("S_i", None))
    s_agg = _as_int_list(kdc_ctx.get("S", None))

    if s_override is not None:
        s_part = _as_int_list(s_override)
        si_parts = None
    else:
        if prefer_agg:
            if s_agg is not None:
                s_part = s_agg
                si_parts = None
            elif s_client is not None:
                s_part = s_client
                si_parts = [s_client]
            else:
                raise RuntimeError("_get_eshe_keys_obj(prefer_agg=True): both S and S_i are missing")
        else:
            if s_client is not None:
                s_part = s_client
                si_parts = [s_client]
            elif s_agg is not None:
                s_part = s_agg
                si_parts = None
            else:
                raise RuntimeError("_get_eshe_keys_obj(prefer_agg=False): both S_i and S are missing")

    if not hasattr(eshe, "Keys_from_parts"):
        raise RuntimeError("eshe_py does not expose Keys_from_parts")

    try:
        if si_parts is not None:
            K = eshe.Keys_from_parts(a0_part, s_part, B_part, si_parts)
        else:
            K = eshe.Keys_from_parts(a0_part, s_part, B_part)
    except Exception as e:
        raise RuntimeError(f"Keys_from_parts failed in _get_eshe_keys_obj: {repr(e)}")

    if cache_key is not None:
        kdc_ctx[cache_key] = K
    return K


def _normalize_pkg_coord_mask(mask, batch_num: int, missing_value: int = 1):
    batch_num = max(0, int(batch_num))
    if batch_num == 0:
        return []
    if mask is None:
        return [1 if int(missing_value) != 0 else 0] * batch_num

    out = []
    try:
        src = list(mask)
    except Exception:
        src = []
    for x in src[:batch_num]:
        try:
            out.append(1 if int(x) != 0 else 0)
        except Exception:
            out.append(0)
    if len(out) < batch_num:
        out.extend([0] * (batch_num - len(out)))
    return out


class ckksConfig:
    # —— 论文强制参数 —— #
    n_bits: int = 15  # log n = 15
    p_bits: int = 460  # log p = 460
    q_bits: int = 478  # log q = 478
    Bs: int = 64  # χ_s 的“参数 64”（传给 HE_Setup）
    Be: int = 122  # χ_e 方差 1.22（这里仅占位传入；库里 sigma=√1.22 已固定）
    k_bits: int = 256  # 论文安全等级 λ=256，这里对 KeyGen 的强度占位（若包装忽略也不影响）
    q0_bits: int = 32

    @property
    def n(self) -> int:
        return 1 << self.n_bits  # n = 2^15


class CKKSCipher(Encrypt):  # 定义一个继承自 Encrypt 的加密器类，专门封装 CKKS。
    # 初始化；给接口留了默认参数（环维度、系数模链位宽、全局缩放）。
    def __init__(self, poly_modulus_degree=8192,
                 coeff_mod_bit_sizes=None,
                 global_scale=2 ** 40):
        super(CKKSCipher, self).__init__()

        # 直接创建 CKKS 上下文：方案：CKKS；poly_modulus_degree=8192（槽位上限 4096）；模链比特段：[60,40,40,60]（典型 128 位总模量，支持少量乘法）；设置全局缩放 2**40（编码量化尺度）。
        self.context = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192, coeff_mod_bit_sizes=[60, 40, 40, 60])
        self.context.global_scale = 2 ** 40
        # ckks_sk=ckks_ctx.secret_key()
        # ckks_ctx.make_context_public()

        # self.poly_modulus_degree = poly_modulus_degree
        # if coeff_mod_bit_sizes:
        #     self.coeff_mod_bit_sizes = coeff_mod_bit_sizes
        # else:
        #     self.coeff_mod_bit_sizes = []  # should be this since we do no do any multiplication
        # self.global_scale = global_scale

        # self.context = ts.context(
        #     scheme=ts.SCHEME_TYPE.CKKS,
        #     poly_modulus_degree=self.poly_modulus_degree,
        #     coeff_mod_bit_sizes=self.coeff_mod_bit_sizes,
        #     encryption_type=ts.ENCRYPTION_TYPE.SYMMETRIC
        # )
        # self.context.generate_galois_keys()
        # self.context.global_scale = self.global_scale

    # 反序列化（bytes → CKKSVector 或列表）,如果 arr 是列表，就对每个元素递归反序列化；否则把单个序列化字节 arr 通过 self.context 加载成 CKKSVector。
    def from_bytes(self, arr):
        if isinstance(arr, list):
            ret = []
            for e in arr:
                ret.append(self.from_bytes(e))
            return ret
        else:
            c = ts.CKKSVector.load(self.context, arr)
            return c

    # 序列化（CKKSVector 或列表 → bytes）,列表就递归序列化；单个向量直接 .serialize()。
    def to_bytes(self, arr):
        if isinstance(arr, list):
            ret = []
            for e in arr:
                ret.append(self.to_bytes(e))
            return ret
        else:
            return arr.serialize()

    # 单批加密（把 1D 向量一次性装入一个 CKKS 向量）,value：一维 np.array（或兼容序列）。
    # ts.ckks_vector 把它编码并加密为一个 CKKSVector；
    # 序列化后返回字节串（便于网络传输/保存）。
    # batch_size=[] 这行没用，可删。
    def encrypt(self, value):
        batch_size = []
        # value should be a 1-d np.array
        cipher = ts.ckks_vector(self.context, value)
        cipher_serial = cipher.serialize()
        return cipher_serial

    # 分批加密（把长向量按固定块大小拆分为多个密文）
    # 固定块 50，切成 batch_num 份；
    # 每块建一个 CKKS 向量并序列化，返回密文字节列表。
    def enc_batch(self, value):
        batch_size = 50
        batch_num = int(np.ceil(len(value) / batch_size))
        cipher_list = []
        for i in range(batch_num):
            cipher = ts.ckks_vector(self.context, value[i * batch_size: (i + 1) * batch_size])
            cipher_list.append(cipher.serialize())
        return cipher_list

    # 按权重求和（聚合）,arr：若干序列化密文；idx_weights：对应权重列表。逐个反序列化并乘权重，reduce 连加得到和，序列化返回。
    def sum(self, arr, idx_weights):
        loaded = [ts.CKKSVector.load(self.context, e) * idx_weights[arr.index(e)] for e in arr]
        res = reduce(lambda x, y: x + y, loaded)
        return res.serialize()

    # 分批求和（每个 batch 独立聚合）,
    # arr 形状近似 [num_clients][num_batches]；
    # 对每个 batch 位置，把所有客户端该位置的密文相加（乘权重）；
    # 返回每个批的和（序列化）。
    def sum_batch(self, arr, idx_weights):
        batch_num = len(arr[0])
        res_list = []
        for batch in range(batch_num):
            res = 0
            for client_cipher in range(len(arr)):
                res += ts.CKKSVector.load(self.context, arr[client_cipher][batch]) * idx_weights[client_cipher]
            res_list.append(res.serialize())
        return res_list

    # 解密（反序列化→解密→numpy）
    def decrypt(self, value):
        return np.array(ts.CKKSVector.load(self.context, value).decrypt())

    # 非批模式下“逐标量”加密/求和/解密（每个元素一个密文）

    def encrypt_no_batch(self, value):
        return [ts.ckks_vector(self.context, [i]).serialize() for i in value]

    # 把 value 每个标量单独加密为长度 1 的 CKKS 向量；encrypt_no_batch1 返回对象本身（不序列化）。
    def encrypt_no_batch1(self, value):
        return [ts.ckks_vector(self.context, [i]) for i in value]

    # arr 近似 [num_clients][num_scalars]（每个元素是序列化的“标量密文”）；按列相加，得到每个位置的聚合密文（序列化）。
    def sum_no_batch(self, arr):
        l = len(arr[0])
        result = []
        for i in range(l):
            scalars = [ts.CKKSVector.load(self.context, e[i]) for e in arr]

            result.append(reduce(lambda x, y: x + y, scalars).serialize())
        return result

    # 与上类似，但这里 cipher_lists 是未序列化的 CKKSVector 对象；
    # 逐位置乘权相加，返回对象本身（不序列化）。
    def sum_no_batch1(self, cipher_lists, idx_weights):
        l = len(cipher_lists[0])
        result = []
        for i in range(l):
            scalars = [e[i] * idx_weights[cipher_lists.index(e)] for e in cipher_lists]
            result.append(reduce(lambda x, y: x + y, scalars))
        return result

    # 对一组序列化的批密文逐个解密，并把明文拼接成一个长向量。
    def dec_batch(self, serial_list):
        plain_list = []
        for cipher_serial in serial_list:
            plain = ts.CKKSVector.load(self.context, cipher_serial).decrypt()
            plain_list.extend(plain)

        return np.array(plain_list)

    # 分别对应“逐标量的序列化/未序列化对象”的解密。
    def decrypt_no_batch(self, value):
        return np.array([ts.CKKSVector.load(self.context, i).decrypt() for i in value])

    def decrypt_no_batch1(self, value):
        return np.array([ts.CKKSVector(self.context, i).decrypt() for i in value])

    # 从字节反序列化一个 Context（包含公钥/秘钥/参数），替换当前上下文。
    def set_context(self, bytes):
        context = ts.Context.load(bytes)
        self.context = context

    # 序列化上下文；可选择是否包含私钥（默认不带），便于把仅公参发给别处进行加密/运算。
    def get_context(self, save_secret_key=False):
        return self.context.serialize(save_secret_key=save_secret_key,
                                      save_galois_keys=False,
                                      save_relin_keys=False)


# 独立函数：ckks_enc（带稀疏化的分批加密）
# 一个独立工具：把 plain_list 按需求分批加密，并可做 top-k 或 rand-k 稀疏选择，减少上传量。ckks_ctx 是上下文对象（ts.Context）
def ckks_enc(
    plain_list,
    ckks_ctx,
    P_rank,
    isBatch,
    batch_size,
    topk,
    round,
    randk_seed,
    kdc_ctx,
    is_spars='topk',
    prev_global_list=None,
):
    cfg = ckksConfig()
    # 计算批数；若不能整除，就在末尾补零到整批。

    a0 = S_i = S = B = pp = None
    if kdc_ctx is not None:
        a0 = kdc_ctx.get("a0")
        S_i = kdc_ctx.get("S_i")
        S = kdc_ctx.get("S")
        B = kdc_ctx.get("B")
        pp = kdc_ctx.get("pp")

    # 权重分块打包:
    # 代码中的batch_num计算了数据需要分成多少批。如果数据不能被batch_size整除，它会在末尾填充零，使得所有批的大小一致。这里通过 np.ceil(len(plain_list) / batch_size) 来确保每个批次的大小一致。
    batch_num = int(np.ceil(len(plain_list) / batch_size))
    if isBatch:
        # padding
        if len(plain_list) % batch_size != 0:
            padding_num = batch_num * batch_size - len(plain_list)
            plain_list.extend([0] * padding_num)

        # 分支：top-k 选择“最重要的批”
        # 依据每个批的估计“重要性”选择 top-k 个批：
        #   重要性度量：批内元素绝对值的平均值（也可换 L2 范数，注释里给了备选）。
        #   mask_list：被选中的批下标；res_mask：长度为 batch_num 的 0/1 掩码（用于对齐聚合/解密）。
        if is_spars == 'topk':
            # 这里不要再做“batch 级裁剪后只上传部分 batch”。
            # 对当前这个 MNIST_VLM + FedBiOT + LoRA 路径来说，真正导致精度长期卡在随机附近的，
            # 不是选端，而是 batch-mask 让大量参数块整批缺失，只靠上一轮全局参数回填，
            # 首轮开始就会把有效更新压得过弱。
            #
            # 这里改回“所有 batch 都上传，但 batch 内部做 slot 级 top-k 稀疏”的旧方案：
            # 1) 保持每个 batch 都有密文，server 端聚合/解密口径稳定；
            # 2) 真正的稀疏发生在 batch 内部，只保留该 batch 内最重要的槽位；
            # 3) 不改你的选端逻辑，只修训练更新本身。
            topk_ratio = float(topk)
            topk_ratio = max(0.0, min(1.0, topk_ratio))

            dataset_name = ""
            if kdc_ctx is not None:
                dataset_name = str(kdc_ctx.get("dataset", "") or "")

            # 对 MNIST_VLM / DRIVER_EMOTION 这条 FedBiOT adapter/head 上传链路，
            # 不再做 batch 内 slot 级 top-k 稀疏，避免把本就很小的联邦参数空间再压掉。
            effective_topk_ratio = topk_ratio
            if dataset_name in ("MNIST_VLM", "DRIVER_EMOTION", "MIVS", "NUSCENES_QA"):
                effective_topk_ratio = 1.0

            use_delta = prev_global_list is not None
            prev_padded = None
            if use_delta:
                prev_padded = list(prev_global_list)
                if len(prev_padded) < len(plain_list):
                    prev_padded.extend([0] * (len(prev_padded) - len(prev_padded) + len(plain_list) - len(prev_padded)))
                elif len(prev_padded) > len(plain_list):
                    prev_padded = prev_padded[: len(plain_list)]

            if kdc_ctx is not None:
                warmup_rounds = int(
                    kdc_ctx.get(
                        "topk_warmup_rounds",
                        os.environ.get('FEDPHE_WARMUP_ROUNDS', '0')
                    )
                )
            else:
                warmup_rounds = int(os.environ.get('FEDPHE_WARMUP_ROUNDS', '0'))
            warmup_rounds = max(0, warmup_rounds)
            warmup_active = int(round) < warmup_rounds

            if kdc_ctx is None or pp is None or a0 is None or S_i is None or S is None or B is None:
                raise RuntimeError(
                    "ckks_enc(topk): missing KDC context fields (need pp/a0/S_i/S/B). "
                    "Please ensure client_new.py packs KDC bundle into enc_tools['kdc'] correctly."
                )

            N_ep = int(kdc_ctx.get("N") or 10)
            try:
                E = eshe.EP_Setup(int(cfg.n), int(cfg.q0_bits), pad_bits=0, T_req=0, PP=pp, N=N_ep)
            except TypeError:
                try:
                    E = eshe.EP_Setup(int(cfg.n), int(cfg.q0_bits), 0, 0, pp, N_ep)
                except TypeError:
                    E = eshe.EP_Setup(int(cfg.n), int(cfg.q0_bits))

            keys_obj = _get_eshe_keys_obj(kdc_ctx)
            if keys_obj is None:
                raise RuntimeError(
                    "ckks_enc(topk): failed to construct eshe.Keys from KDC bundle. "
                    "Current eshe_py.HE_Enc expects a Keys object."
                )

            t_use = int(kdc_ctx.get("t_round", int(round) + 1))

            cipher_list = []
            res_mask = [1 for _ in range(batch_num)]
            pkg_coord_enabled = bool(kdc_ctx.get("pkg_coord_enabled", False))
            pkg_local_mask = _normalize_pkg_coord_mask(kdc_ctx.get("pkg_local_mask", None), batch_num, missing_value=1)
            pkg_global_mask = _normalize_pkg_coord_mask(kdc_ctx.get("pkg_global_mask", None), batch_num, missing_value=1)
            pkg_real_payload = 0
            pkg_zero_payload = 0
            pkg_skipped = 0
            if pkg_coord_enabled:
                try:
                    P_rank = float(kdc_ctx.get("pkg_lambda_weight", P_rank))
                except Exception:
                    P_rank = float(P_rank)

            ESHE_EP_SCALE = float(kdc_ctx.get("ep_scale", os.environ.get("ESHE_EP_SCALE", "128.0")))
            if ESHE_EP_SCALE <= 0:
                ESHE_EP_SCALE = 128.0
            ESHE_EP_CLIP = float(kdc_ctx.get("ep_clip", os.environ.get("ESHE_EP_CLIP", "0.0")))

            for batch_id in range(batch_num):
                if pkg_coord_enabled and not bool(pkg_global_mask[batch_id]):
                    cipher_list.append(0)
                    res_mask[batch_id] = 0
                    pkg_skipped += 1
                    continue

                s = batch_id * batch_size
                e = (batch_id + 1) * batch_size
                raw_slots = [float(x) for x in plain_list[s:e]]
                weighted_slots = [float(x) * float(P_rank) for x in raw_slots]

                use_zero_payload = (
                    pkg_coord_enabled
                    and bool(pkg_global_mask[batch_id])
                    and not bool(pkg_local_mask[batch_id])
                )

                if use_zero_payload:
                    sparse_weighted_slots = [0.0 for _ in range(len(weighted_slots))]
                    pkg_zero_payload += 1
                elif warmup_active or effective_topk_ratio >= 1.0:
                    keep_idx = list(range(len(weighted_slots)))
                    sparse_weighted_slots = list(weighted_slots)
                    if pkg_coord_enabled:
                        pkg_real_payload += 1
                else:
                    slot_num = len(weighted_slots)
                    keep_n = int(np.ceil(slot_num * effective_topk_ratio))
                    keep_n = max(1, min(slot_num, keep_n))

                    if use_delta and prev_padded is not None:
                        cur = np.asarray(plain_list[s:e], dtype=np.float64)
                        prev = np.asarray(prev_padded[s:e], dtype=np.float64)
                        slot_scores = np.abs(cur - prev)
                    else:
                        slot_scores = np.abs(np.asarray(raw_slots, dtype=np.float64))

                    if keep_n >= slot_num:
                        keep_idx = list(range(slot_num))
                    else:
                        keep_idx = np.argpartition(slot_scores, -keep_n)[-keep_n:]
                        keep_idx = sorted(int(i) for i in keep_idx)

                    sparse_weighted_slots = [0.0 for _ in range(slot_num)]
                    for idx_keep in keep_idx:
                        sparse_weighted_slots[idx_keep] = weighted_slots[idx_keep]
                    if pkg_coord_enabled:
                        pkg_real_payload += 1

                batch_slots = [float(x) * ESHE_EP_SCALE for x in sparse_weighted_slots]
                if ESHE_EP_CLIP > 0:
                    batch_slots = [max(-ESHE_EP_CLIP, min(ESHE_EP_CLIP, float(x))) for x in batch_slots]

                packed = eshe.EP_EcdPack(E, pp, batch_slots)

                seed_base = int(kdc_ctx.get("rng_seed", 0) or 0)
                seed = (seed_base + int(round) * 1315423911 + int(batch_id) * 2654435761) & 0xFFFFFFFFFFFFFFFF
                Ct = _eshe_call_with_seed_or_rng(
                    eshe.HE_Enc,
                    pp,
                    packed.m,
                    list(S_i),
                    int(t_use),
                    keys_obj,
                    seed=seed,
                )

                if Ct is None:
                    raise RuntimeError(
                        f"ckks_enc(topk/internal-sparse): batch {batch_id} returned None ciphertext"
                    )
                if isinstance(Ct, int) and Ct == 0:
                    raise RuntimeError(
                        f"ckks_enc(topk/internal-sparse): batch {batch_id} returned 0 ciphertext"
                    )
                try:
                    if len(Ct) == 0:
                        raise RuntimeError(
                            f"ckks_enc(topk/internal-sparse): batch {batch_id} returned empty ciphertext (0-bit)"
                        )
                except TypeError:
                    pass

                cipher_list.append(Ct)

            if len(cipher_list) != batch_num:
                raise RuntimeError(
                    f"ckks_enc(topk/internal-sparse): cipher length mismatch: "
                    f"len(cipher)={len(cipher_list)} vs batch_num={batch_num}"
                )

            kdc_ctx["pkg_coord_stats"] = {
                "enabled": bool(pkg_coord_enabled),
                "batch_num": int(batch_num),
                "local_selected": int(sum(pkg_local_mask)),
                "global_valid": int(sum(pkg_global_mask)),
                "real_payload": int(pkg_real_payload if pkg_coord_enabled else batch_num),
                "zero_payload": int(pkg_zero_payload if pkg_coord_enabled else 0),
                "skipped": int(pkg_skipped if pkg_coord_enabled else 0),
                "partial_weight": float(kdc_ctx.get("pkg_partial_weight", P_rank) if pkg_coord_enabled else P_rank),
                "coverage_score": float(kdc_ctx.get("pkg_coverage_score", 0.0) if pkg_coord_enabled else 0.0),
                "coverage_weight": float(kdc_ctx.get("pkg_coverage_weight", 0.0) if pkg_coord_enabled else 0.0),
                "lambda_weight": float(P_rank),
            }

            return cipher_list, res_mask
        # 分支：rand-k 随机选择批
        #   用种子、批数、选取个数、轮次生成随机下标 randk_list；
        #   只加密这些批，返回密文和随机索引。
        elif is_spars == 'randk':
            randk = topk
            plain_batchs = [plain_list[i * batch_size: (i + 1) * batch_size] for i in range(batch_num)]
            randk_list = pseudo_random(randk_seed, batch_num, randk, round)
            # batch for encryption
            plain_list = [plain_list[randk_list[i] * batch_size: (randk_list[i] + 1) * batch_size] for i in
                          range(len(randk_list))]
            cipher_list = []
            for i in range(len(randk_list)):
                cipher = ts.ckks_vector(ckks_ctx, plain_list[i])
                cipher_list.append(cipher.serialize())
            return cipher_list, randk_list
        # 分支：不做稀疏化，整批加密
        else:
            cipher_list = []
            for i in range(batch_num):
                cipher = ts.ckks_vector(ckks_ctx, plain_list[i * batch_size: (i + 1) * batch_size])
                cipher_list.append(cipher.serialize())
            return cipher_list
    # 非批模式：每个元素单独加密
    else:
        cipher = [ts.ckks_vector(ckks_ctx, [i]).serialize() for i in plain_list]
        return cipher

# 独立函数：ckks_dec（带对齐的分批解密）
def ckks_dec(cipher_list, ckks_ctx, sk, isBatch, randk_list, sum_masks=[], batch_size=0):
    # 解密工具；支持批模式/非批模式，以及 rand-k 对齐和求和掩码归一化。
    # 如果是 rand-k：把收到的密文放回到应有的批位置，其它位置填 0。
    if isBatch:
        # randk align
        if randk_list != []:
            tmp_list = [0] * len(cipher_list)
            for i, radnk_idx in enumerate(randk_list):
                tmp_list[radnk_idx] = cipher_list[i]
            cipher_list = tmp_list
        # 逐批解密：
        #   0 表示这个批没被发送（top-k/rand-k未选中），解密结果填 0；
        #   否则反序列化并解密（传入 sk，若使用 TenSEAL 公钥上下文这行可省），并在聚合场景按 sum_masks[idx] 做归一化（例如多个客户端有掩码求和时需要平均）。
        #   返回拼接好的明文向量。
        plain_list = []
        for idx, cipher_serial in enumerate(cipher_list):
            if cipher_serial == 0:
                zero_pad = [0] * batch_size
                plain_list.extend(zero_pad)
            else:
                plain = ts.CKKSVector.load(ckks_ctx, cipher_serial).decrypt(sk)
                if sum_masks != []:
                    plain = np.array(plain) / sum_masks[idx]
                plain_list.extend(plain)
        return np.array(plain_list)
    # 非批模式：逐元素解密，最后 squeeze 后返回。
    else:
        plains = [ts.CKKSVector.load(ckks_ctx, i).decrypt() for i in cipher_list]
        plains = [plains.squeeze()]

        return np.array(plains)

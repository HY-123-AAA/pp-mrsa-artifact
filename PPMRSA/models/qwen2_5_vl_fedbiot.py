import math
from collections import OrderedDict
from typing import List, Dict, Any, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoConfig, AutoProcessor, AutoTokenizer, AutoModelForCausalLM, Qwen2_5_VLForConditionalGeneration
try:
    from transformers import LlavaForConditionalGeneration
except Exception:
    LlavaForConditionalGeneration = None
try:
    from transformers import LlavaNextForConditionalGeneration
except Exception:
    LlavaNextForConditionalGeneration = None
from peft import LoraConfig, get_peft_model


DEFAULT_EMOTION_LABELS = [
    "anger",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
]

TASK_HEAD_PREFIXES = (
    "task_heads.",
    "emotion_head.",
    "vision_head.",
    "fusion_head.",
    "visual_attn_pool.",
    "classifier_head.",
)


def _is_task_head_parameter_name(name: str) -> bool:
    return any(str(name).startswith(prefix) for prefix in TASK_HEAD_PREFIXES)


def _make_classifier_head(input_dim: int, num_labels: int, args) -> nn.Module:
    head_type = str(getattr(args, "vlm_head_type", "mlp") or "mlp").strip().lower()
    if head_type == "linear":
        return nn.Linear(int(input_dim), int(num_labels))

    hidden_dim = int(getattr(args, "vlm_head_hidden_dim", 1024))
    hidden_dim = max(1, hidden_dim)
    dropout = float(getattr(args, "vlm_head_dropout", 0.2))
    dropout = max(0.0, min(1.0, dropout))
    return nn.Sequential(OrderedDict([
        ("norm", nn.LayerNorm(int(input_dim))),
        ("fc1", nn.Linear(int(input_dim), hidden_dim)),
        ("act", nn.GELU()),
        ("dropout", nn.Dropout(dropout)),
        ("fc2", nn.Linear(hidden_dim, int(num_labels))),
    ]))


def emotion_collate_fn(batch):
    if len(batch) > 0 and isinstance(batch[0], dict):
        images = [
            item["images"] if "images" in item else item["image"]
            for item in batch
        ]
        labels = [
            item["labels"] if "labels" in item else item["label"]
            for item in batch
        ]
        out = {
            "images": list(images),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
        if any(("texts" in item) or ("text" in item) for item in batch):
            out["texts"] = [
                str(item.get("texts", item.get("text", "")))
                for item in batch
            ]
        if any("target_texts" in item for item in batch):
            out["target_texts"] = [
                str(item.get("target_texts", ""))
                for item in batch
            ]
        if any("multi_labels" in item for item in batch):
            out["multi_labels"] = torch.tensor(
                [item.get("multi_labels", []) for item in batch],
                dtype=torch.float32,
            )
        return out

    images, labels = zip(*batch)
    return {
        "images": list(images),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def _parse_csv_arg(value: Any, fallback: List[str]) -> List[str]:
    if value is None:
        return list(fallback)
    if isinstance(value, (list, tuple)):
        return [str(x).strip() for x in value if str(x).strip()]
    items = [x.strip() for x in str(value).split(",")]
    items = [x for x in items if x]
    return items if items else list(fallback)


def _parse_kv_arg(value: Any, fallback: Dict[str, str] = None) -> Dict[str, str]:
    out = dict(fallback or {})
    if value is None:
        return out
    if isinstance(value, dict):
        for key, val in value.items():
            key_norm = str(key or "").strip().lower()
            if key_norm:
                out[key_norm] = str(val).strip()
        return out
    text = str(value).strip()
    if not text:
        return out
    for pair in text.replace(";", ",").split(","):
        pair = pair.strip()
        if not pair or ":" not in pair:
            continue
        key, val = pair.split(":", 1)
        key_norm = str(key or "").strip().lower()
        if key_norm:
            out[key_norm] = str(val).strip()
    return out


def _normalize_task_token(value: Any, default: str = "default") -> str:
    text = str(value if value is not None else "").strip().lower()
    text = text.replace("-", "_").replace(" ", "_")
    while "__" in text:
        text = text.replace("__", "_")
    text = text.strip("_")
    return text or str(default)


def _parse_layer_index_spec(value: Any, total_layers: int) -> List[int]:
    total_layers = max(1, int(total_layers))
    if value is None:
        return list(range(total_layers))

    raw_items = []
    if isinstance(value, (list, tuple, set)):
        raw_items = list(value)
    else:
        text = str(value).strip().lower()
        if not text or text in ("all", "full", "*"):
            return list(range(total_layers))
        if text.startswith("last"):
            tail = text[4:].strip("_- :")
            try:
                count = max(1, min(int(tail), total_layers))
                return list(range(total_layers - count, total_layers))
            except Exception:
                return list(range(total_layers))
        normalized = text
        for sep in [",", ";", "/", "\\", " "]:
            normalized = normalized.replace(sep, "|")
        raw_items = [part for part in normalized.split("|") if part != ""]

    layers = []
    for item in raw_items:
        try:
            idx = int(str(item).strip())
        except Exception:
            continue
        if 0 <= idx < total_layers:
            layers.append(idx)

    layers = sorted(set(layers))
    return layers if layers else list(range(total_layers))


def _resolve_torch_dtype(dtype_name: str):
    if hasattr(torch, str(dtype_name)):
        return getattr(torch, str(dtype_name))
    return torch.bfloat16


def _detect_vlm_backend(model_name: str) -> str:
    lower_name = str(model_name).lower()
    model_type = ""

    try:
        cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
        model_type = str(getattr(cfg, "model_type", "")).lower()
    except Exception:
        model_type = ""

    if model_type == "qwen2_5_vl" or "qwen2.5-vl" in lower_name or "qwen2_5_vl" in lower_name:
        return "qwen2_5_vl"
    if model_type == "llava_next" or "llava-next" in lower_name or "llava_next" in lower_name:
        return "llava_next"
    if model_type == "llava" or "llava" in lower_name:
        return "llava"
    if model_type == "llama" or "llama" in lower_name:
        return "llama"

    raise ValueError(
        f"Unsupported backend for model '{model_name}'. "
        f"Currently supported backends: Qwen2.5-VL / LLaVA / LLaVA-Next / LLaMA."
    )


def _load_model_with_fallback(model_cls, model_name: str, load_kwargs: Dict[str, Any]):
    try:
        return model_cls.from_pretrained(model_name, **load_kwargs)
    except TypeError:
        load_kwargs = dict(load_kwargs)
        load_kwargs.pop("attn_implementation", None)
        return model_cls.from_pretrained(model_name, **load_kwargs)


def _load_vlm_processor_and_backbone(model_name: str, args):
    backend = _detect_vlm_backend(model_name)

    if backend == "llama":
        processor = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if getattr(processor, "pad_token", None) is None:
            processor.pad_token = getattr(processor, "eos_token", None) or getattr(processor, "unk_token", None)
        try:
            processor.padding_side = "right"
        except Exception:
            pass
    else:
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

    load_kwargs = {
        "torch_dtype": _resolve_torch_dtype(getattr(args, "qwen_dtype", "bfloat16")),
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
    }

    attn_impl = getattr(args, "qwen_attn_impl", "sdpa")
    if attn_impl not in (None, "", "none"):
        load_kwargs["attn_implementation"] = attn_impl

    if backend == "qwen2_5_vl":
        backbone = _load_model_with_fallback(
            Qwen2_5_VLForConditionalGeneration,
            model_name,
            load_kwargs,
        )
    elif backend == "llava":
        if LlavaForConditionalGeneration is None:
            raise ImportError(
                "Current transformers does not provide LlavaForConditionalGeneration. "
                "Please upgrade transformers or use a HF-format LLaVA checkpoint."
            )
        backbone = _load_model_with_fallback(
            LlavaForConditionalGeneration,
            model_name,
            load_kwargs,
        )
    elif backend == "llava_next":
        if LlavaNextForConditionalGeneration is None:
            raise ImportError(
                "Current transformers does not provide LlavaNextForConditionalGeneration. "
                "Please upgrade transformers or use a standard llava checkpoint."
            )
        backbone = _load_model_with_fallback(
            LlavaNextForConditionalGeneration,
            model_name,
            load_kwargs,
        )
    elif backend == "llama":
        backbone = _load_model_with_fallback(
            AutoModelForCausalLM,
            model_name,
            load_kwargs,
        )
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    return backend, processor, backbone


def _locate_decoder_layers(model: nn.Module):
    """
    Locate decoder layers for Qwen2.5-VL / LLaVA style HuggingFace VLM models.
    Different wrappers put the language model under different paths.
    """
    candidates = [
        ("model.layers", lambda m: m.model.layers, lambda m, v: setattr(m.model, "layers", v)),
        ("model.model.layers", lambda m: m.model.model.layers, lambda m, v: setattr(m.model.model, "layers", v)),

        # Generic language_model wrappers
        ("language_model.model.layers", lambda m: m.language_model.model.layers, lambda m, v: setattr(m.language_model.model, "layers", v)),
        ("language_model.layers", lambda m: m.language_model.layers, lambda m, v: setattr(m.language_model, "layers", v)),

        # LLaVA HF wrappers
        ("model.language_model.model.layers", lambda m: m.model.language_model.model.layers, lambda m, v: setattr(m.model.language_model.model, "layers", v)),
        ("model.language_model.layers", lambda m: m.model.language_model.layers, lambda m, v: setattr(m.model.language_model, "layers", v)),

        # Some PEFT/base_model wrappers
        ("language_model.base_model.model.model.layers", lambda m: m.language_model.base_model.model.model.layers, lambda m, v: setattr(m.language_model.base_model.model.model, "layers", v)),
        ("model.language_model.base_model.model.model.layers", lambda m: m.model.language_model.base_model.model.model.layers, lambda m, v: setattr(m.model.language_model.base_model.model.model, "layers", v)),
    ]

    for path, getter, setter in candidates:
        try:
            layers = getter(model)
            if isinstance(layers, nn.ModuleList):
                print(f"[FedBiOT] decoder layers located at: {path}, num_layers={len(layers)}")
                return path, layers, setter
        except Exception:
            continue

    likely = []
    for name, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and ("layers" in name or "decoder" in name or "language_model" in name):
            likely.append((name, len(module)))

    msg = "\\n".join([f"  - {name}: len={n}" for name, n in likely[:50]])
    raise RuntimeError(
        "Unable to locate decoder layers for the current VLM. "
        "Known candidates failed. Likely ModuleList paths are:\\n" + msg
    )


def _get_nested_attr(obj: Any, path: str):
    cur = obj
    for part in path.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def _locate_vision_tower(model: nn.Module):
    candidates = [
        "vision_tower",
        "model.vision_tower",
        "base_model.model.vision_tower",
        "base_model.model.model.vision_tower",
        "model.model.vision_tower",
        "model.vision_model",
        "vision_model",
        "visual",
        "model.visual",
        "base_model.model.visual",
        "base_model.model.model.visual",
    ]

    for path in candidates:
        module = _get_nested_attr(model, path)
        if isinstance(module, nn.Module):
            return path, module

    for name, module in model.named_modules():
        if name.endswith("vision_tower") or name.endswith("vision_model"):
            return name, module

    return None, None


def _infer_vision_feature_dim(backbone: nn.Module, vision_tower: nn.Module) -> int:
    for cfg in (
        getattr(vision_tower, "config", None),
        getattr(getattr(backbone, "config", None), "vision_config", None),
    ):
        if cfg is None:
            continue
        for attr in ("hidden_size", "projection_dim", "embed_dim"):
            value = getattr(cfg, attr, None)
            if value is not None:
                return int(value)

    raise RuntimeError(
        "Unable to infer vision pooled feature dim from vision_tower/config. "
        "Please use a HuggingFace LLaVA-style CLIP vision tower."
    )


def _infer_fusion_vision_feature_dim(
        vlm_backend: str,
        backbone: nn.Module,
        vision_tower: nn.Module,
        text_hidden_size: int,
) -> int:
    if str(vlm_backend) == "qwen2_5_vl":
        return int(text_hidden_size)

    if vision_tower is not None:
        try:
            return int(_infer_vision_feature_dim(backbone, vision_tower))
        except Exception:
            pass

    for cfg in (
        getattr(getattr(backbone, "config", None), "vision_config", None),
        getattr(vision_tower, "config", None) if vision_tower is not None else None,
    ):
        if cfg is None:
            continue
        for attr in ("hidden_size", "projection_dim", "embed_dim", "output_dim"):
            value = getattr(cfg, attr, None)
            if value is not None:
                return int(value)

    return int(text_hidden_size)


def _drop_layers_keep_order(layers: nn.ModuleList, drop_ratio: float) -> Tuple[nn.ModuleList, List[int]]:
    total = len(layers)
    if total == 0:
        return nn.ModuleList(), []
    keep = max(1, int(round(total * (1.0 - float(drop_ratio)))))
    if keep >= total:
        return nn.ModuleList(list(layers)), list(range(total))

    stride = (total - 1) / float(keep - 1) if keep > 1 else 1.0
    picked = []
    for i in range(keep):
        idx = int(round(i * stride))
        idx = min(idx, total - 1)
        picked.append(idx)
    picked = sorted(set(picked))
    if picked[-1] != total - 1:
        picked[-1] = total - 1

    new_layers = nn.ModuleList([layers[i] for i in picked])
    return new_layers, picked


class QwenVLFedBiOTEmotionModel(nn.Module):
    """
    role='teacher'        : 服务器完整模型（冻结），用于 FedBiOT 风格的 server-side alignment
    role='client'         : 客户端 emulator + adapter（若开启 federated_include_head，则 emotion head 也视为 adapter 路径的一部分）
    role='server_student' : 服务端维护的 student（与客户端同结构），用于聚合后对齐
    """

    def __init__(self, args, role: str = "client"):
        super().__init__()
        self.args = args
        self.role = role
        self.task_mode = str(getattr(args, "vlm_task_mode", "classification") or "classification").strip().lower()
        self.classifier_mode = str(getattr(args, "vlm_classifier_mode", "last_token")).strip().lower()
        if self.classifier_mode not in ("last_token", "mean_pool", "vision_pool", "fusion_pool"):
            raise ValueError(
                f"Unsupported vlm_classifier_mode={self.classifier_mode!r}; "
                "expected 'last_token', 'mean_pool', 'vision_pool', or 'fusion_pool'."
            )
        self.use_vision_pool_classifier = self.classifier_mode == "vision_pool"
        self.use_fusion_pool_classifier = self.classifier_mode == "fusion_pool"
        self.model_name = getattr(args, "vlm_model_name", None) or getattr(
            args,
            "qwen_model_name",
            "Qwen/Qwen2.5-VL-3B-Instruct",
        )
        self.prompt_text = getattr(
            args,
            "emotion_prompt",
            "Classify the driver's facial emotion into one of: anger, disgust, fear, happy, neutral, sad, surprise.",
        )
        self.label_names = _parse_csv_arg(getattr(args, "emotion_labels", None), DEFAULT_EMOTION_LABELS)
        self.num_labels = int(getattr(args, "num_labels", len(self.label_names)))

        # For MIVS generation-mode classification, the training target is a compact
        # code label A-T rather than the original Chinese category string.
        # Evaluation must score the same candidate space; otherwise gold='B' is
        # compared against pred='地图'/'天气', which always gives 0%.
        if (
            str(getattr(args, "vlm_task_mode", "classification")).strip().lower() == "generation"
            and str(getattr(args, "dataset", "")).strip().upper() == "MIVS"
            and str(getattr(args, "json_label_field", "")).strip().lower() == "category"
        ):
            self.label_names = [chr(ord("A") + i) for i in range(self.num_labels)]
            print(f"[FedBiOT] generation code label_names={self.label_names}")

        # 这个标志非常关键：
        # 对接 ESHE + topk 时，这里必须走 delta 恢复。
        # 否则未上传的稀疏槽位会在聚合后被当成 0，客户端回写时会把对应参数错误置零。
        self.federated_no_delta = False

        self.vlm_backend, self.processor, self.backbone = _load_vlm_processor_and_backbone(
            self.model_name,
            args,
        )

        self.decoder_layer_path, decoder_layers, decoder_setter = _locate_decoder_layers(self.backbone)
        self._decoder_setter = decoder_setter

        total_layers = len(decoder_layers)

        # 兼容旧命令行：
        # - 旧版用 offsite_emu_r 表示“中段右边界”
        # - 现在改成更贴近 FedBiOT 的结构：最后若干层作为 adapter，前面的层作为 emulator 源区间
        # 如果用户没有显式传 offsite_adapter_layers，就沿用旧参数推导一个默认值：
        #   adapter_layers = total_layers - offsite_emu_r
        legacy_emu_r = int(getattr(args, "offsite_emu_r", total_layers - 8))
        legacy_emu_r = max(1, min(legacy_emu_r, total_layers - 1))
        default_adapter_layers = max(1, total_layers - legacy_emu_r)

        raw_adapter_layers = int(getattr(args, "offsite_adapter_layers", -1))
        if raw_adapter_layers <= 0:
            adapter_layers_num = default_adapter_layers
        else:
            adapter_layers_num = raw_adapter_layers

        adapter_layers_num = max(1, min(adapter_layers_num, total_layers - 1))
        emulator_source_end = total_layers - adapter_layers_num

        self.adapter_layers_num = adapter_layers_num
        self.emulator_source_end = emulator_source_end
        self.teacher_layer_count = total_layers
        self.student_mapping = list(range(total_layers))

        # ========== FedBiOT 核心：teacher 在 server，client 只保留“前部压缩 emulator + 尾部 adapter” ==========
        if role in ("client", "server_student"):
            emulator_source_layers = nn.ModuleList(list(decoder_layers[:emulator_source_end]))
            adapter_tail_layers = list(decoder_layers[emulator_source_end:])

            student_layers, kept_mapping = _drop_layers_keep_order(
                emulator_source_layers,
                getattr(args, "offsite_drop_ratio", 0.5)
            )

            new_layers = nn.ModuleList(list(student_layers) + adapter_tail_layers)
            self._decoder_setter(self.backbone, new_layers)

            # adapter = 最后的若干层（符合 FedBiOT “只微调最后几层 adapter”的原意）
            self.adapter_layers = list(new_layers[len(student_layers):])
            # emulator = 前部 teacher block 经过线性抽样压缩后保留下来的学生层
            self.student_layers = list(new_layers[:len(student_layers)])
            # 由于 emulator 源区间从第 0 层开始，所以 kept_mapping 可直接作为 teacher->student 的层映射
            self.student_mapping = kept_mapping
        else:
            # teacher 不删层，保留完整模型
            self.adapter_layers = []
            self.student_layers = []

        text_hidden_size = getattr(getattr(self.backbone.config, "text_config", self.backbone.config), "hidden_size")
        self.text_hidden_size = int(text_hidden_size)
        self.vision_tower_path = None
        self.vision_feature_dim = None
        self.fusion_feature_dim = None
        self.emotion_head = None
        self.visual_attn_pool = None
        self.fusion_head = None
        hidden_size = text_hidden_size
        if self.use_vision_pool_classifier:
            self.vision_tower_path, vision_tower = _locate_vision_tower(self.backbone)
            if vision_tower is None:
                raise RuntimeError(
                    "vlm_classifier_mode=vision_pool requires a LLaVA-style backbone with vision_tower."
                )
            hidden_size = _infer_vision_feature_dim(self.backbone, vision_tower)
            self.vision_feature_dim = int(hidden_size)
            print("[FedBiOT] classifier_mode=vision_pool, using vision pooled features")
            print(f"[FedBiOT] vision_feature_dim={self.vision_feature_dim}, num_classes={self.num_labels}")
            print(
                f"[FedBiOT] vision_pool head_type={getattr(args, 'vlm_head_type', 'mlp')}, "
                f"hidden_dim={getattr(args, 'vlm_head_hidden_dim', 1024)}, "
                f"dropout={getattr(args, 'vlm_head_dropout', 0.2)}"
            )
            self.emotion_head = _make_classifier_head(hidden_size, self.num_labels, args)
        elif self.use_fusion_pool_classifier:
            self.vision_tower_path, vision_tower = _locate_vision_tower(self.backbone)
            self.vision_feature_dim = _infer_fusion_vision_feature_dim(
                self.vlm_backend,
                self.backbone,
                vision_tower,
                self.text_hidden_size,
            )
            self.fusion_feature_dim = int(self.vision_feature_dim) * 3 + int(self.text_hidden_size)
            self.visual_attn_pool = nn.Sequential(OrderedDict([
                ("norm", nn.LayerNorm(int(self.vision_feature_dim))),
                ("score", nn.Linear(int(self.vision_feature_dim), 1)),
            ]))
            self.fusion_head = _make_classifier_head(self.fusion_feature_dim, self.num_labels, args)
            print("[FedBiOT] classifier_mode=fusion_pool")
            print("[FedBiOT] fusion feature = visual_mean + visual_max + visual_attn + adapter_last_token")
            print(
                f"[FedBiOT] head_type={getattr(args, 'vlm_head_type', 'mlp')}, "
                f"hidden_dim={getattr(args, 'vlm_head_hidden_dim', 1024)}, "
                f"dropout={getattr(args, 'vlm_head_dropout', 0.2)}"
            )
        else:
            self.emotion_head = nn.Linear(hidden_size, self.num_labels)

        self.pp_task_specific_heads = bool(
            getattr(args, "pp_task_specific_heads", True)
        ) and bool(getattr(args, "pp_task_adaptive_adapter", False))
        self.task_head_alias_map = _parse_kv_arg(
            getattr(args, "pp_task_head_map", ""),
            {},
        )
        self.task_heads = nn.ModuleDict()
        self.active_task_head = "default"
        if self.pp_task_specific_heads:
            task_head_names = {"default", "intent", "route", "emotion", "safety"}
            for head_name in self.task_head_alias_map.values():
                task_head_names.add(_normalize_task_token(head_name))

            if self.use_fusion_pool_classifier:
                task_head_input_dim = int(self.fusion_feature_dim)
            else:
                task_head_input_dim = int(hidden_size)

            for head_name in sorted(task_head_names):
                if self.use_vision_pool_classifier or self.use_fusion_pool_classifier:
                    self.task_heads[head_name] = _make_classifier_head(
                        task_head_input_dim,
                        self.num_labels,
                        args,
                    )
                else:
                    self.task_heads[head_name] = nn.Linear(
                        task_head_input_dim,
                        self.num_labels,
                    )

        # 对 VLM 分类任务，emotion_head 不能再作为“本地私有漂移分支”存在。
        # 若 federated_include_head=True，则把它并入 adapter 路径一起联邦。
        self.include_head_in_adapter = bool(getattr(args, "federated_include_head", True))
        self.task_head_param_names = set()
        self._refresh_task_head_param_names()

        # ========== LoRA 安装在整个 student(backbone) 上，但不同 role 只开放不同子集 ==========
        self.adapter_lora_param_names = set()
        self.adapter_lora_layer_index = {}
        self.emulator_lora_param_names = set()
        self.federated_param_names = set()
        self.round_broadcast_param_names = set()
        self.active_task_adapter_profile = "default"
        self.active_task_name = ""
        self.active_adapter_layer_indices = []

        if role in ("client", "server_student"):
            target_modules = _parse_csv_arg(getattr(args, "qwen_lora_targets", None), ["q_proj", "v_proj"])
            peft_cfg = LoraConfig(
                r=int(getattr(args, "qwen_lora_r", 8)),
                lora_alpha=int(getattr(args, "qwen_lora_alpha", 16)),
                target_modules=target_modules,
                lora_dropout=float(getattr(args, "qwen_lora_dropout", 0.05)),
                bias="none",
            )
            self.backbone = get_peft_model(self.backbone, peft_cfg)

            # 显存优化：LoRA 训练阶段关闭 KV cache，并开启 gradient checkpointing
            if hasattr(self.backbone, "config") and hasattr(self.backbone.config, "use_cache"):
                self.backbone.config.use_cache = False
            if hasattr(self.backbone, "enable_input_require_grads"):
                self.backbone.enable_input_require_grads()
            if hasattr(self.backbone, "gradient_checkpointing_enable"):
                self.backbone.gradient_checkpointing_enable()

            # 默认先全部冻结，后面再按 role 精确打开 adapter / emulator 对应的 LoRA 子集
            for param in self.backbone.parameters():
                param.requires_grad = False

            adapter_param_ids = set()
            adapter_param_layer_by_id = {}
            for adapter_idx, layer in enumerate(self.adapter_layers):
                for _, param in layer.named_parameters():
                    adapter_param_ids.add(id(param))
                    adapter_param_layer_by_id[id(param)] = int(adapter_idx)

            emulator_param_ids = set()
            for layer in self.student_layers:
                for _, param in layer.named_parameters():
                    emulator_param_ids.add(id(param))

            for name, param in self.named_parameters():
                if "lora_" not in name:
                    continue
                if id(param) in adapter_param_ids:
                    self.adapter_lora_param_names.add(name)
                    self.adapter_lora_layer_index[name] = int(adapter_param_layer_by_id.get(id(param), -1))
                elif id(param) in emulator_param_ids:
                    self.emulator_lora_param_names.add(name)

            # ESHE / FedPHE 只作用在 adapter 上传链路上；
            # 对 VLM 分类任务，emotion_head 若参与训练，就必须并入 adapter 路径一起上传/广播，
            # 不能继续作为本地私有分支漂移。
            self.federated_param_names = set(self.adapter_lora_param_names)
            if self.include_head_in_adapter:
                self.federated_param_names |= set(self.task_head_param_names)

            # FedBiOT 广播给客户端的是 {adapter, emulator}；
            # 若 emotion_head 被视为任务头，则也必须包含在 round broadcast 里。
            self.round_broadcast_param_names = (
                    set(self.adapter_lora_param_names) | set(self.emulator_lora_param_names)
            )
            if self.include_head_in_adapter:
                self.round_broadcast_param_names |= set(self.task_head_param_names)

            if role == "client":
                # 客户端严格遵循 FedBiOT：只训练 adapter 路径。
                # emotion_head 若存在，也只能作为 adapter 的一部分参与联邦。
                for name, param in self.named_parameters():
                    if name in self.adapter_lora_param_names:
                        param.requires_grad = True
                    elif _is_task_head_parameter_name(name):
                        param.requires_grad = bool(
                            self.include_head_in_adapter
                            and name in self.task_head_param_names
                        )

                if not self.include_head_in_adapter:
                    self._set_task_heads_requires_grad(False)

            else:
                # server_student 严格遵循 FedBiOT：聚合 adapter 后，仅在服务器端微调 emulator
                for name, param in self.named_parameters():
                    if name in self.emulator_lora_param_names:
                        param.requires_grad = True
                self._set_task_heads_requires_grad(False)
        else:
            if hasattr(self.backbone, "config") and hasattr(self.backbone.config, "use_cache"):
                self.backbone.config.use_cache = False
            for param in self.backbone.parameters():
                param.requires_grad = False
            self._set_task_heads_requires_grad(False)

        self._refresh_task_head_param_names()
        self._log_fedbiot_startup()

    def _refresh_task_head_param_names(self):
        if (
            bool(getattr(self, "pp_task_specific_heads", False))
            and hasattr(self, "task_heads")
            and len(getattr(self, "task_heads", {})) > 0
        ):
            names = {
                name for name, _ in self.named_parameters()
                if str(name).startswith("task_heads.")
            }
            if self.use_fusion_pool_classifier:
                names |= {
                    name for name, _ in self.named_parameters()
                    if str(name).startswith("visual_attn_pool.")
                }
            self.task_head_param_names = names
            return self.task_head_param_names

        self.task_head_param_names = {
            name for name, _ in self.named_parameters()
            if _is_task_head_parameter_name(name)
        }
        return self.task_head_param_names

    def _log_fedbiot_startup(self):
        task_head_count = sum(
            int(param.numel())
            for name, param in self.named_parameters()
            if name in self.task_head_param_names
        )
        trainable_count = sum(int(param.numel()) for param in self.parameters() if param.requires_grad)
        if self.classifier_mode not in ("vision_pool", "fusion_pool"):
            print(f"[FedBiOT] classifier_mode={self.classifier_mode}")
        print(f"[FedBiOT] statefarm_aug={bool(getattr(self.args, 'statefarm_aug', False))}")
        print(f"[FedBiOT] task head params count={task_head_count}")
        print(f"[FedBiOT] trainable params count={trainable_count}")

    def _set_task_heads_requires_grad(self, requires_grad: bool):
        for name, param in self.named_parameters():
            if _is_task_head_parameter_name(name):
                param.requires_grad = bool(requires_grad)

    def _resolve_task_head_name(self, task_head: str = None, task: str = None) -> str:
        if (
            not bool(getattr(self, "pp_task_specific_heads", False))
            or not hasattr(self, "task_heads")
            or len(getattr(self, "task_heads", {})) == 0
        ):
            return "default"

        direct = _normalize_task_token(task_head, "")
        if direct and direct in self.task_heads:
            return direct

        task_key = _normalize_task_token(task, "")
        mapped = _normalize_task_token(
            getattr(self, "task_head_alias_map", {}).get(task_key, ""),
            "",
        )
        if mapped and mapped in self.task_heads:
            return mapped

        if "default" in self.task_heads:
            return "default"
        return next(iter(self.task_heads.keys()))

    def _active_task_head_param_names(self, head_name: str):
        if (
            bool(getattr(self, "pp_task_specific_heads", False))
            and hasattr(self, "task_heads")
            and head_name in self.task_heads
        ):
            prefix = f"task_heads.{head_name}."
            names = {
                name for name, _ in self.named_parameters()
                if str(name).startswith(prefix)
            }
            if self.use_fusion_pool_classifier:
                names |= {
                    name for name, _ in self.named_parameters()
                    if str(name).startswith("visual_attn_pool.")
                }
            return names
        return set(getattr(self, "task_head_param_names", set()))

    def _profile_layer_count(self, profile: str):
        profile_map = _parse_kv_arg(
            getattr(self.args, "pp_task_profile_layers", ""),
            {"default": "all"},
        )
        key = str(profile or "default").strip().lower()
        spec = str(profile_map.get(key, profile_map.get("default", "all")) or "all").strip().lower()
        if spec in ("all", "full", "*"):
            return None
        if spec.startswith("last"):
            spec = spec[4:].strip("_- ")
        try:
            return max(1, min(int(spec), int(self.adapter_layers_num)))
        except Exception:
            return None

    def _active_adapter_lora_names_for_profile(self, profile: str, adapter_layers=None):
        total_layers = max(1, int(getattr(self, "adapter_layers_num", 1)))
        if adapter_layers is not None and len(adapter_layers) > 0:
            active_layers = set(_parse_layer_index_spec(adapter_layers, total_layers))
        else:
            layer_count = self._profile_layer_count(profile)
            if layer_count is None or layer_count >= total_layers:
                active_layers = set(range(total_layers))
            else:
                active_layers = set(range(total_layers - int(layer_count), total_layers))

        selected = {
            name for name in self.adapter_lora_param_names
            if int(self.adapter_lora_layer_index.get(name, -1)) in active_layers
        }
        if not selected:
            selected = set(self.adapter_lora_param_names)
            active_layers = set(range(total_layers))
        return selected, sorted(int(i) for i in active_layers)

    def set_task_adapter_profile(
        self,
        profile: str = "default",
        task: str = "",
        round_id: int = None,
        adapter_layers=None,
        task_head: str = None,
    ) -> bool:
        if self.role != "client":
            return False

        profile = str(profile or "default").strip().lower()
        task = str(task or "").strip().lower()
        if not bool(getattr(self.args, "pp_task_adaptive_adapter", False)):
            active_names = set(self.adapter_lora_param_names)
            active_layers = list(range(max(1, int(getattr(self, "adapter_layers_num", 1)))))
            profile = "default"
            head_name = self._resolve_task_head_name("default", task)
        else:
            active_names, active_layers = self._active_adapter_lora_names_for_profile(
                profile,
                adapter_layers=adapter_layers,
            )
            head_name = self._resolve_task_head_name(task_head, task)
        active_head_names = self._active_task_head_param_names(head_name)

        prev_profile = getattr(self, "active_task_adapter_profile", None)
        prev_layers = list(getattr(self, "active_adapter_layer_indices", []))
        prev_head = getattr(self, "active_task_head", "default")

        for name, param in self.named_parameters():
            if name in self.adapter_lora_param_names:
                param.requires_grad = name in active_names
            elif name in self.emulator_lora_param_names:
                param.requires_grad = False
            elif _is_task_head_parameter_name(name):
                if self.include_head_in_adapter and name in self.task_head_param_names:
                    param.requires_grad = name in active_head_names
                else:
                    param.requires_grad = False

        if not self.include_head_in_adapter:
            self._set_task_heads_requires_grad(False)

        self.active_task_adapter_profile = profile
        self.active_task_name = task
        self.active_adapter_layer_indices = list(active_layers)
        self.active_task_head = head_name
        return bool(
            prev_profile != profile
            or prev_layers != list(active_layers)
            or prev_head != head_name
        )

    def _classifier_head_dtype(self):
        head = self._active_classifier_head_module()
        if head is None:
            return torch.float32
        for param in head.parameters():
            return param.dtype
        return torch.float32

    def _active_classifier_head_module(self):
        if (
            bool(getattr(self, "pp_task_specific_heads", False))
            and hasattr(self, "task_heads")
            and len(getattr(self, "task_heads", {})) > 0
        ):
            head_name = self._resolve_task_head_name(
                getattr(self, "active_task_head", "default"),
                getattr(self, "active_task_name", ""),
            )
            if head_name in self.task_heads:
                return self.task_heads[head_name]

        return self.fusion_head if self.use_fusion_pool_classifier else self.emotion_head

    def _run_classifier_head(self, feats: torch.Tensor):
        head = self._active_classifier_head_module()
        if head is None:
            raise RuntimeError(
                f"{self.classifier_mode} classifier is missing an active task head."
            )
        feats_for_head = feats.to(self._classifier_head_dtype())
        return head(feats_for_head)

    def classify_features(self, feats: torch.Tensor):
        return self._run_classifier_head(feats)

    def _format_prompt(self, prompt_text: str) -> str:
        if self.vlm_backend == "llama":
            return str(prompt_text)

        if hasattr(self.processor, "apply_chat_template"):
            conv = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": str(prompt_text)},
                    ],
                }
            ]
            return self.processor.apply_chat_template(
                conv,
                add_generation_prompt=True,
                tokenize=False,
            )

        if self.vlm_backend in ("llava", "llava_next"):
            return f"USER: <image>\n{prompt_text}\nASSISTANT:"
        return str(prompt_text)

    def _build_inputs(self, images: List[Any], device: torch.device, texts: List[str] = None):
        """
        统一支持 Qwen2.5-VL / LLaVA / LLaVA-Next。
        优先走 processor 的 chat template；如果本地 LLaVA processor 没有该接口，
        则退化为经典的 <image> + text prompt 形式。
        """
        if texts is None:
            prompt_texts = [self.prompt_text for _ in images]
        else:
            prompt_texts = [str(x) for x in list(texts)]
            if len(prompt_texts) != len(images):
                raise ValueError(f"texts length {len(prompt_texts)} does not match images length {len(images)}")

        text = [self._format_prompt(prompt) for prompt in prompt_texts]

        if self.vlm_backend == "llama":
            max_length = int(getattr(self.args, "vlm_max_length", 512))
            inputs = self.processor(
                text,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            moved = {}
            for key, value in inputs.items():
                if torch.is_tensor(value):
                    moved[key] = value.to(device)
                else:
                    moved[key] = value
            return moved

        try:
            inputs = self.processor(
                text=text,
                images=images,
                padding=True,
                return_tensors="pt",
            )
        except TypeError:
            inputs = self.processor(
                text=text,
                images=images,
                return_tensors="pt",
            )

        moved = {}
        for key, value in inputs.items():
            if torch.is_tensor(value):
                moved[key] = value.to(device)
            else:
                moved[key] = value
        return moved

    def _build_vision_inputs(self, images: List[Any], device: torch.device):
        inputs = None

        image_processor = getattr(self.processor, "image_processor", None)
        if image_processor is not None:
            try:
                inputs = image_processor(images=images, return_tensors="pt")
            except Exception:
                inputs = None

        if inputs is None:
            try:
                inputs = self.processor(images=images, return_tensors="pt")
            except Exception:
                inputs = None

        if inputs is None:
            inputs = self._build_inputs(images, device, texts=None)

        moved = {}
        for key, value in inputs.items():
            if torch.is_tensor(value):
                moved[key] = value.to(device)
            else:
                moved[key] = value
        return moved

    def _current_vision_tower(self) -> nn.Module:
        _, vision_tower = _locate_vision_tower(self.backbone)
        if vision_tower is None:
            raise RuntimeError(
                f"vlm_classifier_mode={self.classifier_mode} requires a backbone with a locatable vision_tower/vision_model."
            )
        return vision_tower

    def _extract_vision_pooled_features(self, images: List[Any], device: torch.device):
        inputs = self._build_vision_inputs(images, device)
        if "pixel_values" not in inputs:
            raise RuntimeError("vision_pool classifier could not build pixel_values from the processor.")

        pixel_values = inputs["pixel_values"]
        if pixel_values.dim() < 4:
            raise RuntimeError(f"Expected pixel_values with image dims, got shape={tuple(pixel_values.shape)}")

        batch_size = int(pixel_values.shape[0])
        if pixel_values.dim() == 4:
            flat_pixel_values = pixel_values
            views_per_image = 1
        else:
            flat_pixel_values = pixel_values.reshape(-1, *pixel_values.shape[-3:])
            views_per_image = max(1, int(flat_pixel_values.shape[0] // max(1, batch_size)))

        vision_tower = self._current_vision_tower()
        try:
            vision_param = next(vision_tower.parameters())
            if torch.is_floating_point(flat_pixel_values):
                flat_pixel_values = flat_pixel_values.to(device=vision_param.device, dtype=vision_param.dtype)
            else:
                flat_pixel_values = flat_pixel_values.to(device=vision_param.device)
        except StopIteration:
            pass

        try:
            vision_outputs = vision_tower(
                pixel_values=flat_pixel_values,
                output_hidden_states=False,
                return_dict=True,
            )
        except TypeError:
            try:
                vision_outputs = vision_tower(
                    pixel_values=flat_pixel_values,
                    return_dict=True,
                )
            except TypeError:
                vision_outputs = vision_tower(flat_pixel_values)

        pooled = getattr(vision_outputs, "pooler_output", None)
        if pooled is None:
            last_hidden = getattr(vision_outputs, "last_hidden_state", None)
            if last_hidden is None and isinstance(vision_outputs, (tuple, list)) and len(vision_outputs) > 0:
                last_hidden = vision_outputs[0]
            if last_hidden is None:
                raise RuntimeError("vision_tower output has neither pooler_output nor last_hidden_state.")
            pooled = last_hidden[:, 0, :]

        if views_per_image > 1:
            pooled = pooled.reshape(batch_size, views_per_image, -1).mean(dim=1)

        return pooled

    def _select_tensor_from_visual_output(self, value):
        if torch.is_tensor(value):
            return value
        if isinstance(value, (tuple, list)):
            for item in reversed(value):
                found = self._select_tensor_from_visual_output(item)
                if found is not None:
                    return found
        return None

    def _extract_image_hidden_states_from_outputs(self, outputs):
        visual = getattr(outputs, "image_hidden_states", None)
        if visual is None and isinstance(outputs, dict):
            visual = outputs.get("image_hidden_states", None)
        return self._select_tensor_from_visual_output(visual)

    def _infer_visual_token_counts(self, inputs, total_tokens: int, batch_size: int):
        grid = inputs.get("image_grid_thw", None)
        if grid is None or not torch.is_tensor(grid) or grid.numel() == 0:
            return None
        if grid.dim() == 1:
            grid = grid.reshape(1, -1)
        if grid.size(0) != batch_size or grid.size(-1) < 3:
            return None

        grid_cpu = grid.detach().to("cpu", dtype=torch.long)
        raw_counts = (grid_cpu[:, 0] * grid_cpu[:, 1] * grid_cpu[:, 2]).tolist()
        if sum(raw_counts) == int(total_tokens):
            return [int(x) for x in raw_counts]

        merge_size = 1
        for cfg in (
            getattr(getattr(self.backbone, "config", None), "vision_config", None),
            getattr(self.backbone, "config", None),
        ):
            if cfg is None:
                continue
            value = getattr(cfg, "spatial_merge_size", None)
            if value is not None:
                merge_size = max(1, int(value))
                break

        if merge_size > 1:
            merged_counts = []
            for row in grid_cpu:
                t = int(row[0])
                h = int(row[1])
                w = int(row[2])
                merged_counts.append(t * max(1, h // merge_size) * max(1, w // merge_size))
            if sum(merged_counts) == int(total_tokens):
                return [int(x) for x in merged_counts]

        return None

    def _pad_flat_visual_tokens(self, flat_tokens: torch.Tensor, counts: List[int]):
        batch_size = len(counts)
        max_count = max(1, max(int(x) for x in counts))
        feature_dim = int(flat_tokens.size(-1))
        tokens = flat_tokens.new_zeros((batch_size, max_count, feature_dim))
        mask = torch.zeros((batch_size, max_count), device=flat_tokens.device, dtype=torch.bool)

        cursor = 0
        for idx, count in enumerate(counts):
            count = int(count)
            if count <= 0:
                continue
            tokens[idx, :count] = flat_tokens[cursor: cursor + count]
            mask[idx, :count] = True
            cursor += count

        return tokens, mask

    def _coerce_visual_tokens(self, visual: torch.Tensor, batch_size: int, inputs):
        if visual is None or not torch.is_tensor(visual):
            return None, None

        if visual.dim() == 4:
            if visual.size(0) == batch_size and visual.size(-1) == int(self.vision_feature_dim):
                return visual.reshape(batch_size, -1, visual.size(-1)), None
            if visual.size(0) == batch_size and visual.size(1) == int(self.vision_feature_dim):
                visual = visual.permute(0, 2, 3, 1).contiguous()
                return visual.reshape(batch_size, -1, visual.size(-1)), None

        if visual.dim() == 3:
            if visual.size(0) == batch_size:
                return visual, None
            if visual.size(1) == batch_size:
                return visual.transpose(0, 1).contiguous(), None

        if visual.dim() == 2:
            total_tokens = int(visual.size(0))
            counts = self._infer_visual_token_counts(inputs, total_tokens, batch_size)
            if counts is not None:
                return self._pad_flat_visual_tokens(visual, counts)
            if batch_size > 0 and total_tokens % batch_size == 0:
                return visual.reshape(batch_size, total_tokens // batch_size, visual.size(-1)), None
            if batch_size == 1:
                return visual.unsqueeze(0), None

        return None, None

    def _move_vision_tensor(self, tensor: torch.Tensor, vision_tower: nn.Module):
        try:
            vision_param = next(vision_tower.parameters())
            if torch.is_floating_point(tensor):
                return tensor.to(device=vision_param.device, dtype=vision_param.dtype)
            return tensor.to(device=vision_param.device)
        except StopIteration:
            return tensor

    def _extract_vision_tokens_from_tower(self, inputs, batch_size: int):
        if "pixel_values" not in inputs:
            raise RuntimeError("fusion_pool fallback could not find pixel_values in processor inputs.")

        vision_tower = self._current_vision_tower()
        pixel_values = self._move_vision_tensor(inputs["pixel_values"], vision_tower)
        grid = inputs.get("image_grid_thw", None)
        if torch.is_tensor(grid):
            grid = grid.to(pixel_values.device)

        last_exc = None
        call_attempts = [
            lambda: vision_tower(pixel_values=pixel_values, output_hidden_states=True, return_dict=True),
            lambda: vision_tower(pixel_values=pixel_values, return_dict=True),
            lambda: vision_tower(pixel_values),
        ]
        if grid is not None:
            call_attempts = [
                lambda: vision_tower(pixel_values=pixel_values, image_grid_thw=grid, output_hidden_states=True, return_dict=True),
                lambda: vision_tower(pixel_values=pixel_values, grid_thw=grid, output_hidden_states=True, return_dict=True),
                lambda: vision_tower(hidden_states=pixel_values, grid_thw=grid),
                lambda: vision_tower(pixel_values, grid_thw=grid),
            ] + call_attempts

        with torch.no_grad():
            vision_outputs = None
            for call in call_attempts:
                try:
                    vision_outputs = call()
                    break
                except TypeError as exc:
                    last_exc = exc
                    continue
            if vision_outputs is None:
                raise RuntimeError(f"fusion_pool fallback vision_tower forward failed: {last_exc}")

        visual = getattr(vision_outputs, "last_hidden_state", None)
        if visual is None:
            hidden_states = getattr(vision_outputs, "hidden_states", None)
            visual = self._select_tensor_from_visual_output(hidden_states)
        if visual is None:
            visual = self._select_tensor_from_visual_output(vision_outputs)
        tokens, mask = self._coerce_visual_tokens(visual, batch_size, inputs)
        if tokens is None:
            raise RuntimeError("fusion_pool fallback could not coerce vision_tower outputs to [batch, patches, dim].")
        return tokens, mask

    def _strip_cls_token(self, tokens: torch.Tensor, mask: torch.Tensor = None):
        if self.vlm_backend == "qwen2_5_vl":
            return tokens, mask
        if tokens.size(1) > 1:
            if mask is not None and int(mask.sum(dim=1).min().item()) <= 1:
                return tokens, mask
            tokens = tokens[:, 1:, :]
            if mask is not None:
                mask = mask[:, 1:]
        return tokens, mask

    def _extract_visual_patch_tokens(self, outputs, inputs, batch_size: int):
        visual = self._extract_image_hidden_states_from_outputs(outputs)
        tokens, mask = self._coerce_visual_tokens(visual, batch_size, inputs)

        if tokens is not None and tokens.size(-1) != int(self.vision_feature_dim):
            try:
                tokens, mask = self._extract_vision_tokens_from_tower(inputs, batch_size)
            except Exception:
                raise RuntimeError(
                    "fusion_pool visual feature dim mismatch: "
                    f"got {int(tokens.size(-1))}, expected {int(self.vision_feature_dim)}"
                )

        if tokens is None:
            tokens, mask = self._extract_vision_tokens_from_tower(inputs, batch_size)

        if tokens.size(-1) != int(self.vision_feature_dim):
            raise RuntimeError(
                "fusion_pool visual feature dim mismatch after fallback: "
                f"got {int(tokens.size(-1))}, expected {int(self.vision_feature_dim)}"
            )

        tokens = tokens.detach()
        tokens, mask = self._strip_cls_token(tokens, mask)
        if tokens.size(1) <= 0:
            raise RuntimeError("fusion_pool visual token sequence is empty after CLS stripping.")
        return tokens, mask

    def _visual_multi_pool(self, visual_tokens: torch.Tensor, mask: torch.Tensor = None):
        if self.visual_attn_pool is None:
            raise RuntimeError("fusion_pool classifier is missing visual_attn_pool.")

        dtype = self._classifier_head_dtype()
        visual_tokens = visual_tokens.to(dtype=dtype)
        if mask is not None:
            mask = mask.to(device=visual_tokens.device, dtype=torch.bool)
            empty_rows = mask.sum(dim=1) <= 0
            if bool(empty_rows.any()):
                mask = mask.clone()
                mask[empty_rows, 0] = True

        if mask is None:
            visual_mean = visual_tokens.mean(dim=1)
            visual_max = visual_tokens.max(dim=1).values
            attn_scores = self.visual_attn_pool(visual_tokens).squeeze(-1)
        else:
            valid = mask.unsqueeze(-1).to(dtype=visual_tokens.dtype)
            denom = valid.sum(dim=1).clamp_min(1.0)
            visual_mean = (visual_tokens * valid).sum(dim=1) / denom
            min_value = torch.finfo(visual_tokens.dtype).min
            visual_max = visual_tokens.masked_fill(~mask.unsqueeze(-1), min_value).max(dim=1).values
            attn_scores = self.visual_attn_pool(visual_tokens).squeeze(-1)
            attn_scores = attn_scores.masked_fill(~mask, torch.finfo(attn_scores.dtype).min)

        attn_weights = torch.softmax(attn_scores.float(), dim=1).to(dtype=visual_tokens.dtype)
        visual_attn = (visual_tokens * attn_weights.unsqueeze(-1)).sum(dim=1)
        return visual_mean, visual_max, visual_attn

    def _extract_fusion_features(self, images: List[Any], device: torch.device, texts: List[str] = None):
        inputs = self._build_inputs(images, device, texts=texts)
        outputs = self.backbone(**inputs, output_hidden_states=True, return_dict=True)
        hidden_states = outputs.hidden_states

        final_hidden = hidden_states[-1]
        adapter_feats = self._extract_classifier_feature(final_hidden, inputs["attention_mask"])
        batch_size = int(adapter_feats.size(0))

        visual_tokens, visual_mask = self._extract_visual_patch_tokens(outputs, inputs, batch_size)
        visual_mean, visual_max, visual_attn = self._visual_multi_pool(visual_tokens, visual_mask)

        dtype = self._classifier_head_dtype()
        fusion_feats = torch.cat([
            visual_mean.to(dtype=dtype),
            visual_max.to(dtype=dtype),
            visual_attn.to(dtype=dtype),
            adapter_feats.to(dtype=dtype),
        ], dim=-1)
        return fusion_feats, outputs, inputs

    def _extract_last_token_feature(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor):
        last_idx = attention_mask.sum(dim=1) - 1
        batch_idx = torch.arange(hidden_states.size(0), device=hidden_states.device)
        return hidden_states[batch_idx, last_idx]

    def _extract_mean_pool_feature(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor):
        mask = attention_mask.to(hidden_states.device).unsqueeze(-1).to(hidden_states.dtype)
        summed = (hidden_states * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        return summed / denom

    def _extract_classifier_feature(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor):
        if self.classifier_mode == "mean_pool":
            return self._extract_mean_pool_feature(hidden_states, attention_mask)
        return self._extract_last_token_feature(hidden_states, attention_mask)

    def _resolve_boundary_layer_idx(self, hidden_states_len: int) -> int:
        if self.role == "teacher":
            boundary_layer_idx = int(self.emulator_source_end)
        else:
            boundary_layer_idx = int(len(self.student_layers))
        boundary_layer_idx = max(1, min(boundary_layer_idx, hidden_states_len - 1))
        return boundary_layer_idx

    def _forward_generation_loss(self, texts, target_texts, device: torch.device):
        if texts is None or target_texts is None:
            raise RuntimeError("generation mode requires both texts and target_texts.")

        prompts = [str(x) for x in list(texts)]
        targets = [str(x).strip() for x in list(target_texts)]
        if len(prompts) != len(targets):
            raise RuntimeError(f"texts/target_texts length mismatch: {len(prompts)} vs {len(targets)}")

        eos = getattr(self.processor, "eos_token", None)
        if eos is None:
            eos = ""

        full_texts = [p + t + eos for p, t in zip(prompts, targets)]

        max_len = int(getattr(self.args, "vlm_max_length", 512))
        tok_full = self.processor(
            full_texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        tok_prompt = self.processor(
            prompts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )

        input_ids = tok_full["input_ids"].to(device)
        attention_mask = tok_full["attention_mask"].to(device)

        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        prompt_lens = tok_prompt["attention_mask"].sum(dim=1).to(device)
        for i, plen in enumerate(prompt_lens.tolist()):
            labels[i, :int(plen)] = -100

        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True,
        )
        return outputs.loss

    @torch.no_grad()
    def score_label_candidates(self, texts, candidate_labels):
        """
        Teacher-forced candidate scoring for generation-mode classification.

        For each prompt x and each label y, compute average log P(y | x).
        This avoids unstable autoregressive generation such as repeated tokens.
        """
        device = next(self.parameters()).device

        prompts = [str(x) for x in list(texts)]
        labels = [str(x).strip() for x in list(candidate_labels)]
        if len(prompts) == 0 or len(labels) == 0:
            raise RuntimeError("score_label_candidates requires non-empty prompts and labels.")

        eos = getattr(self.processor, "eos_token", None)
        if eos is None:
            eos = ""

        max_len = int(getattr(self.args, "vlm_max_length", 512))
        score_bs = int(getattr(self.args, "generation_score_batch_size", 64) or 64)
        score_bs = max(1, score_bs)

        pair_prompts = []
        pair_labels = []
        for p in prompts:
            for lab in labels:
                pair_prompts.append(p)
                pair_labels.append(lab)

        old_padding_side = getattr(self.processor, "padding_side", None)
        if hasattr(self.processor, "padding_side"):
            self.processor.padding_side = "right"

        all_scores = []
        for st in range(0, len(pair_prompts), score_bs):
            ps = pair_prompts[st:st + score_bs]
            ys = pair_labels[st:st + score_bs]
            full_texts = [p + y + eos for p, y in zip(ps, ys)]

            tok_full = self.processor(
                full_texts,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            tok_prompt = self.processor(
                ps,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )

            input_ids = tok_full["input_ids"].to(device)
            attention_mask = tok_full["attention_mask"].to(device)

            label_ids = input_ids.clone()
            label_ids[attention_mask == 0] = -100

            prompt_lens = tok_prompt["attention_mask"].sum(dim=1).to(device)
            for i, plen in enumerate(prompt_lens.tolist()):
                label_ids[i, :int(plen)] = -100

            out = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            )
            logits = out.logits[:, :-1, :].contiguous()
            shifted_labels = label_ids[:, 1:].contiguous()
            valid_mask = shifted_labels.ne(-100)

            token_loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                shifted_labels.view(-1),
                ignore_index=-100,
                reduction="none",
            ).view(shifted_labels.size())

            token_logp = -token_loss
            score = (token_logp * valid_mask.float()).sum(dim=1) / valid_mask.float().sum(dim=1).clamp_min(1.0)
            all_scores.append(score.detach())

        if old_padding_side is not None and hasattr(self.processor, "padding_side"):
            self.processor.padding_side = old_padding_side

        flat_scores = torch.cat(all_scores, dim=0)
        return flat_scores.view(len(prompts), len(labels))

    @torch.no_grad()
    def generate_texts(self, texts, max_new_tokens: int = 16):
        device = next(self.parameters()).device
        prompts = [str(x) for x in list(texts)]
        max_len = int(getattr(self.args, "vlm_max_length", 512))

        old_padding_side = getattr(self.processor, "padding_side", None)
        if hasattr(self.processor, "padding_side"):
            self.processor.padding_side = "left"

        inputs = self.processor(
            prompts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )

        if old_padding_side is not None and hasattr(self.processor, "padding_side"):
            self.processor.padding_side = old_padding_side

        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)

        pad_id = getattr(self.processor, "pad_token_id", None)
        eos_id = getattr(self.processor, "eos_token_id", None)
        if pad_id is None:
            pad_id = eos_id

        # Avoid Transformers warning:
        # "Both max_new_tokens and max_length have been set".
        # Decoder-only LLaMA configs often carry generation_config.max_length=4096.
        # Therefore, use explicit max_length = prompt_length + max_new_tokens
        # and do not pass max_new_tokens.
        gen_max_length = int(input_ids.shape[1]) + int(max_new_tokens)

        gen_ids = self.backbone.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=gen_max_length,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )

        outs = []

        # In generate_texts(), tokenizer padding_side is temporarily set to "left".
        # For left-padded decoder-only models, generated tokens start after the full
        # padded input width, not after each sample's non-pad prompt length.
        prompt_width = int(input_ids.shape[1])

        for i in range(gen_ids.shape[0]):
            new_tokens = gen_ids[i, prompt_width:]
            text = self.processor.decode(new_tokens, skip_special_tokens=True)
            outs.append(str(text).strip())
        return outs

    def forward(self, images, labels=None, texts=None, target_texts=None, return_features: bool = False, return_boundary_features: bool = False):
        device = next(self.parameters()).device

        if self.task_mode == "generation":
            return self._forward_generation_loss(texts, target_texts, device)

        if self.use_vision_pool_classifier:
            final_feats = self._extract_vision_pooled_features(images, device)
            logits = self._run_classifier_head(final_feats)

            if return_boundary_features:
                inputs = self._build_inputs(images, device, texts=texts)
                outputs = self.backbone(**inputs, output_hidden_states=True, return_dict=True)
                hidden_states = outputs.hidden_states
                boundary_layer_idx = self._resolve_boundary_layer_idx(len(hidden_states))
                boundary_hidden = hidden_states[boundary_layer_idx]
                boundary_feats = self._extract_classifier_feature(boundary_hidden, inputs["attention_mask"])
                if return_features:
                    return logits, final_feats, boundary_feats
                return logits, boundary_feats

            if return_features:
                return logits, final_feats
            return logits

        if self.use_fusion_pool_classifier:
            final_feats, outputs, inputs = self._extract_fusion_features(images, device, texts=texts)
            logits = self._run_classifier_head(final_feats)
            if logits.dim() != 2 or logits.size(0) != final_feats.size(0) or logits.size(1) != self.num_labels:
                raise RuntimeError(
                    "fusion_pool logits must have shape [batch_size, num_classes], "
                    f"got {tuple(logits.shape)}"
                )

            if return_boundary_features:
                hidden_states = outputs.hidden_states
                boundary_layer_idx = self._resolve_boundary_layer_idx(len(hidden_states))
                boundary_hidden = hidden_states[boundary_layer_idx]
                boundary_feats = self._extract_classifier_feature(boundary_hidden, inputs["attention_mask"])
                if return_features:
                    return logits, final_feats, boundary_feats
                return logits, boundary_feats

            if return_features:
                return logits, final_feats
            return logits

        inputs = self._build_inputs(images, device, texts=texts)
        outputs = self.backbone(**inputs, output_hidden_states=True, return_dict=True)
        hidden_states = outputs.hidden_states

        final_hidden = hidden_states[-1]
        final_feats = self._extract_classifier_feature(final_hidden, inputs["attention_mask"])

        # backbone 在 float16 下通常输出 Half，而 emotion_head 默认是 Float。
        # 这里统一把输入特征转成 emotion_head 的权重 dtype，避免 mat1/mat2 dtype 不一致。
        logits = self._run_classifier_head(final_feats)

        if return_boundary_features:
            boundary_layer_idx = self._resolve_boundary_layer_idx(len(hidden_states))
            boundary_hidden = hidden_states[boundary_layer_idx]
            boundary_feats = self._extract_classifier_feature(boundary_hidden, inputs["attention_mask"])
            if return_features:
                return logits, final_feats, boundary_feats
            return logits, boundary_feats

        if return_features:
            return logits, final_feats
        return logits

    @torch.no_grad()
    def encode_emulator_boundary_features(self, images, texts=None):
        device = next(self.parameters()).device
        inputs = self._build_inputs(images, device, texts=texts)
        outputs = self.backbone(**inputs, output_hidden_states=True, return_dict=True)
        hidden_states = outputs.hidden_states
        boundary_layer_idx = self._resolve_boundary_layer_idx(len(hidden_states))
        boundary_hidden = hidden_states[boundary_layer_idx]
        feats = self._extract_classifier_feature(boundary_hidden, inputs["attention_mask"])
        return feats

    @torch.no_grad()
    def encode_features(self, images, texts=None):
        device = next(self.parameters()).device
        if self.use_vision_pool_classifier:
            return self._extract_vision_pooled_features(images, device)
        if self.use_fusion_pool_classifier:
            feats, _, _ = self._extract_fusion_features(images, device, texts=texts)
            return feats

        inputs = self._build_inputs(images, device, texts=texts)
        outputs = self.backbone(**inputs, output_hidden_states=True, return_dict=True)
        final_hidden = outputs.hidden_states[-1]
        feats = self._extract_classifier_feature(final_hidden, inputs["attention_mask"])
        return feats

    # ========== 下面这些接口，分别服务于“adapter 加密上传”和“FedBiOT 广播 {adapter, emulator}” ==========
    def _export_named_parameters(self, selected_names) -> OrderedDict:
        state = OrderedDict()
        selected_names = set(selected_names or [])

        # 关键：联邦上传 / 聚合 / 广播都依赖“展平后的参数顺序”完全一致。
        # 这里绝不能直接遍历 set；set 在不同进程里的迭代顺序不稳定，
        # 会导致 client/server 把不同名字的参数写到同一位置，训练会迅速发散。
        for name, param in self.named_parameters():
            if len(selected_names) > 0 and name not in selected_names:
                continue
            state[name] = param.detach().cpu().clone()
        return state

    def _load_named_parameters(self, update_state: Dict[str, torch.Tensor], selected_names):
        named_params = dict(self.named_parameters())
        selected_names = set(selected_names or [])

        # update_state 本身已经按 _export_named_parameters 的稳定顺序组织好了；
        # 这里只按名字精确写回，不依赖任何 set 的遍历顺序。
        for name, tensor in update_state.items():
            if name not in named_params:
                continue
            if len(selected_names) > 0 and name not in selected_names:
                continue
            named_params[name].data.copy_(
                tensor.to(named_params[name].device, dtype=named_params[name].dtype)
            )

    def federated_state_dict(self) -> OrderedDict:
        # client -> server：只上传 adapter LoRA；ESHE / FedPHE 的 mask、加密、解密都只作用在这里
        return self._export_named_parameters(self.federated_param_names)

    def load_federated_state_dict(self, update_state: Dict[str, torch.Tensor]):
        # server 聚合后的 adapter 写回 / client 仅更新 adapter 时使用
        self._load_named_parameters(update_state, self.federated_param_names)

    def round_state_dict(self) -> OrderedDict:
        # server -> client：按 FedBiOT 广播 {adapter LoRA, emulator LoRA}
        return self._export_named_parameters(self.round_broadcast_param_names)

    def load_round_state_dict(self, update_state: Dict[str, torch.Tensor]):
        # client 接收服务器广播，统一更新 emulator + adapter
        self._load_named_parameters(update_state, self.round_broadcast_param_names)

    def get_trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def get_optimizer_param_groups(self, base_lr: float, head_lr: float = None):
        if head_lr is None:
            head_lr = base_lr

        head_params = []
        other_params = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue

            if _is_task_head_parameter_name(name):
                head_params.append(param)
            else:
                other_params.append(param)

        param_groups = []
        if len(other_params) > 0:
            param_groups.append({
                "params": other_params,
                "lr": float(base_lr),
            })
        if len(head_params) > 0:
            param_groups.append({
                "params": head_params,
                "lr": float(head_lr),
            })

        return param_groups


def build_qwen_vl_fedbiot_model(args, device, role: str = "client"):
    model = QwenVLFedBiOTEmotionModel(args=args, role=role)
    return model.to(device)


def server_offsite_align(
    teacher_model,
    student_model,
    data_loader,
    device,
    teacher_device=None,
    steps: int = 10,
    lr: float = 1e-4,
    kd_alpha: float = 0.5,
    temperature: float = 2.0,
):
    """
    服务器端对 emulator 做对齐。
    关键修复：
    1) 全流程增加 finite 检查，防止 NaN/Inf 一步写坏 server student；
    2) 一旦发现非有限值，立刻回滚到对齐前快照；
    3) 只有真正对齐成功时，才允许 server 端后续广播 round_full。
    """
    if teacher_model is None or student_model is None or steps <= 0:
        if student_model is not None:
            student_model._last_offsite_align_ok = False
            student_model._last_offsite_align_reason = "disabled_or_missing_model"
        return student_model

    if teacher_device is None:
        teacher_device = device

    def _snapshot_round_state(model):
        if hasattr(model, "round_state_dict"):
            state = model.round_state_dict()
        else:
            state = model.state_dict()
        return OrderedDict((k, v.detach().cpu().clone()) for k, v in state.items())

    def _restore_round_state(model, state):
        if hasattr(model, "load_round_state_dict"):
            model.load_round_state_dict(state)
        else:
            model.load_state_dict(state, strict=False)

    def _round_state_all_finite(model):
        if hasattr(model, "round_state_dict"):
            state = model.round_state_dict()
        else:
            state = model.state_dict()
        for tensor in state.values():
            if not torch.isfinite(tensor.detach()).all():
                return False
        return True

    teacher_model.to(teacher_device)
    student_model.to(device)
    teacher_model.eval()
    student_model.train()

    student_model._last_offsite_align_ok = False
    student_model._last_offsite_align_reason = "not_run"

    safe_round_state = _snapshot_round_state(student_model)

    trainable_params = [
        p for p in student_model.get_trainable_parameters()
        if p.requires_grad
    ]
    if len(trainable_params) == 0:
        student_model._last_offsite_align_reason = "no_trainable_params"
        student_model.eval()
        return student_model

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
    kd_loss_fn = nn.KLDivLoss(reduction="batchmean")
    safe_temperature = max(float(temperature), 1e-6)

    step_cnt = 0
    for batch in data_loader:
        images = batch["images"]
        texts = batch.get("texts", None) if isinstance(batch, dict) else None

        with torch.no_grad():
            teacher_boundary_feats = teacher_model.encode_emulator_boundary_features(images, texts=texts)
            teacher_final_feats = None
            if float(kd_alpha) > 0:
                teacher_final_feats = teacher_model.encode_features(images, texts=texts)

        student_logits, student_final_feats, student_boundary_feats = student_model(
            images,
            texts=texts,
            return_features=True,
            return_boundary_features=True,
        )

        if (
                (not torch.isfinite(teacher_boundary_feats).all())
                or (teacher_final_feats is not None and (not torch.isfinite(teacher_final_feats).all()))
                or (not torch.isfinite(student_boundary_feats).all())
                or (not torch.isfinite(student_final_feats).all())
                or (not torch.isfinite(student_logits).all())
        ):
            _restore_round_state(student_model, safe_round_state)
            student_model._last_offsite_align_ok = False
            student_model._last_offsite_align_reason = "non_finite_forward"
            student_model.eval()
            return student_model

        teacher_boundary_feats_f = teacher_boundary_feats.to(device=device, dtype=torch.float32)
        student_boundary_feats_f = student_boundary_feats.to(device=device, dtype=torch.float32)
        student_logits_f = student_logits.to(device=device, dtype=torch.float32)

        # 修回更接近论文的 lower-level 目标：
        # 1) 只优化 emulator，不再在 server alignment 里引入分类 CE；
        # 2) 第一项比较的是 emulator 边界表示，而不是经过 adapter 之后的 final feature；
        # 3) KL 项先保留为可选项，默认建议 kd_alpha=0.0。
        feat_loss = F.mse_loss(student_boundary_feats_f, teacher_boundary_feats_f)

        kd_loss = torch.zeros((), device=device, dtype=torch.float32)
        if teacher_final_feats is not None:
            teacher_feats_for_head = teacher_final_feats.to(device=device)
            with torch.no_grad():
                if hasattr(student_model, "classify_features"):
                    teacher_logits = student_model.classify_features(teacher_feats_for_head).float()
                else:
                    teacher_logits = student_model.emotion_head(teacher_feats_for_head).float()

            kd_loss = kd_loss_fn(
                F.log_softmax(student_logits_f / safe_temperature, dim=-1),
                F.softmax(teacher_logits / safe_temperature, dim=-1),
            ) * (safe_temperature ** 2)

        loss = feat_loss + float(kd_alpha) * kd_loss

        if not torch.isfinite(loss):
            _restore_round_state(student_model, safe_round_state)
            student_model._last_offsite_align_ok = False
            student_model._last_offsite_align_reason = "non_finite_loss"
            student_model.eval()
            return student_model

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        bad_grad = False
        for param in trainable_params:
            if param.grad is not None and (not torch.isfinite(param.grad).all()):
                bad_grad = True
                break

        if bad_grad:
            _restore_round_state(student_model, safe_round_state)
            student_model._last_offsite_align_ok = False
            student_model._last_offsite_align_reason = "non_finite_grad"
            student_model.eval()
            return student_model

        grad_clip_norm = float(getattr(student_model.args, "vlm_grad_clip_norm", 1.0))
        if grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip_norm)

        optimizer.step()

        bad_param = False
        for param in trainable_params:
            if not torch.isfinite(param.detach()).all():
                bad_param = True
                break

        if bad_param or (not _round_state_all_finite(student_model)):
            _restore_round_state(student_model, safe_round_state)
            student_model._last_offsite_align_ok = False
            student_model._last_offsite_align_reason = "non_finite_param_after_step"
            student_model.eval()
            return student_model

        step_cnt += 1
        if step_cnt >= steps:
            break

    if step_cnt <= 0:
        _restore_round_state(student_model, safe_round_state)
        student_model._last_offsite_align_ok = False
        student_model._last_offsite_align_reason = "no_alignment_batch"
        student_model.eval()
        return student_model

    if not _round_state_all_finite(student_model):
        _restore_round_state(student_model, safe_round_state)
        student_model._last_offsite_align_ok = False
        student_model._last_offsite_align_reason = "non_finite_final_state"
        student_model.eval()
        return student_model

    student_model._last_offsite_align_ok = True
    student_model._last_offsite_align_reason = "ok"
    student_model.eval()
    return student_model

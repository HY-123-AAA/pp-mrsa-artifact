import os  # 先导入 os，优先设置线程环境变量（必须在 numpy/torch 等库导入前尽量早设置）

# ===== 限制多进程下的 CPU 线程数（非常关键） =====
# 你当前是 n_clients=20 的 multiprocessing，每个进程里又会跑：
# - PyTorch（默认会开很多 CPU 线程）
# - NTL/ESHE（可能走 OpenMP）
# 如果不限制，会出现“线程爆炸”，导致 EP_DcdUnpk / 本地训练变得极慢，
# 进而触发服务端 600s 等待超时。
_CPU_THREAD_VARS = [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
]
for _v in _CPU_THREAD_VARS:
    os.environ[_v] = "1"

import argparse  # argparse：解析命令行参数。
import torch  # torch / torch.multiprocessing：训练与多进程通信。
import torch.multiprocessing as mp
from utils.util import logging  # logging：项目自带的简易日志函数。
import random  # 随机与数值。
import numpy as np  # 随机与数值。
import tenseal as ts  # HE 库（CKKS/BFV）。
from fed import run  # 真正启动联邦训练的入口函数。
from encryption.paillier import PaillierCipher  # Paillier 算法封装。


def str2bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("true", "1", "yes", "y", "on"):
        return True
    if s in ("false", "0", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {v}")


# 构建参数解析器。
def arg_parse():
    parser = argparse.ArgumentParser()

    # dataset and parameters 数据/训练参数:数据集、批大小、训练轮数、学习率、是否加权聚合、客户端数、动量。
    parser.add_argument('--dataset', type=str, default='MNIST',
                        help='datasets: MNIST, MNIST_VLM, FashionMNIST, CIFAR10, CIFAR100, DRIVER_EMOTION, MIVS, NUSCENES_QA')
    parser.add_argument('--batch-size', type=int, default=64, metavar='N',
                        help='input batch size for training (default: 64)')
    parser.add_argument('--epochs', type=int, default=50, metavar='N',
                        help='number of epochs to train (default: 10)')
    parser.add_argument('--lr', type=float, default=0.001, metavar='LR',
                        help='learning rate (default: 0.001)')
    parser.add_argument('--weighted', type=str2bool, default=True)
    parser.add_argument('--n_clients', type=int, default=8, metavar='N',
                        help='how many training processes to use (default: 10)')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='momentum (default: 0.9)')

    # ===== DRIVER_EMOTION + Qwen2.5-VL + FedBiOT =====
    parser.add_argument('--emotion_data_root', type=str, default='./data/driver_emotion',
                        help='root dir of DRIVER_EMOTION dataset, must contain train/ and test/')
    parser.add_argument('--json_data_root', type=str, default='',
                        help='root dir for JSON VLM datasets such as MIVS or NUSCENES_QA')
    parser.add_argument('--image_root', type=str, default='',
                        help='root dir for JSON VLM image files; used by NUSCENES_QA')
    parser.add_argument('--json_text_field', type=str, default='input',
                        help='JSON field used as the sample input text')
    parser.add_argument('--json_label_field', type=str, default='output',
                        help='JSON field used as the label text')
    parser.add_argument('--qwen_model_name', type=str, default='Qwen/Qwen2.5-VL-3B-Instruct',
                        help='Qwen2.5-VL checkpoint name')
    parser.add_argument('--qwen_dtype', type=str, default='bfloat16',
                        help='torch dtype name, e.g. float16 or bfloat16')
    parser.add_argument('--qwen_attn_impl', type=str, default='sdpa',
                        help='attention backend for Qwen2.5-VL, e.g. sdpa or flash_attention_2')
    parser.add_argument('--vlm_classifier_mode', type=str, default='last_token',
                        choices=['last_token', 'mean_pool', 'vision_pool', 'fusion_pool'],
                        help='VLM classifier path: last_token keeps the original LM hidden-state head; vision_pool uses pooled CLIP vision features; fusion_pool uses visual multi-pooling plus adapter semantic features')
    parser.add_argument('--vlm_head_type', type=str, default='mlp',
                        choices=['mlp', 'linear'],
                        help='classifier head type for fusion_pool')
    parser.add_argument('--vlm_head_hidden_dim', type=int, default=1024,
                        help='hidden dimension for the fusion_pool MLP head')
    parser.add_argument('--vlm_head_dropout', type=float, default=0.2,
                        help='dropout for the fusion_pool MLP head')
    parser.add_argument('--ce_label_smoothing', type=float, default=0.05,
                        help='label smoothing used by client-side CrossEntropyLoss')
    parser.add_argument('--qwen_lora_r', type=int, default=8,
                        help='LoRA rank on FedBiOT adapter path')
    parser.add_argument('--qwen_lora_alpha', type=int, default=16,
                        help='LoRA alpha on FedBiOT adapter path')
    parser.add_argument('--qwen_lora_dropout', type=float, default=0.05,
                        help='LoRA dropout on FedBiOT adapter path')
    parser.add_argument('--qwen_lora_targets', type=str, default='q_proj,v_proj',
                        help='comma separated target modules for LoRA')
    parser.add_argument('--offsite_emu_l', type=int, default=8,
                        help='legacy argument kept for CLI compatibility; unused in suffix-adapter FedBiOT layout')
    parser.add_argument('--offsite_emu_r', type=int, default=20,
                        help='legacy split point; if offsite_adapter_layers <= 0, adapter layers = total_layers - offsite_emu_r')
    parser.add_argument('--offsite_adapter_layers', type=int, default=-1,
                        help='number of final decoder layers kept as FedBiOT adapter path on client; <=0 means infer from offsite_emu_r')
    parser.add_argument('--offsite_drop_ratio', type=float, default=0.5,
                        help='FedBiOT emulator compression ratio on the front decoder block')
    parser.add_argument('--offsite_align_steps', type=int, default=10,
                        help='server-side emulator alignment steps after each aggregation round')
    parser.add_argument('--offsite_initial_align_steps', type=int, default=100,
                        help='server-side emulator pre-alignment steps before federated training starts')
    parser.add_argument('--offsite_align_lr', type=float, default=1e-4,
                        help='server-side alignment learning rate')
    parser.add_argument('--offsite_align_alpha', type=float, default=0.0,
                        help='weight of KL term in server-side emulator alignment; keep 0.0 first for stable FedBiOT-style recovery')
    parser.add_argument('--offsite_align_temperature', type=float, default=2.0,
                        help='KL temperature in server-side emulator alignment')
    parser.add_argument('--offsite_allow_testset_align', action='store_true', default=False,
                        help='DEBUG ONLY: allow using test loader for server-side alignment')
    parser.add_argument('--emotion_prompt', type=str,
                        default='Classify the driver facial emotion into one of anger, disgust, fear, happy, neutral, sad, surprise.',
                        help='text prompt used by Qwen2.5-VL processor')
    parser.add_argument('--emotion_labels', type=str,
                        default='anger,disgust,fear,happy,neutral,sad,surprise',
                        help='comma separated emotion labels')
    parser.add_argument('--emotion_head_lr', type=float, default=1e-3,
                        help='learning rate for randomly initialized emotion head')
    parser.add_argument('--emotion_test_ratio', type=float, default=0.2,
                        help='per-client test split ratio for DRIVER_EMOTION')
    parser.add_argument('--vlm_force_selection_heterogeneity', type=str2bool, default=True,
                        help='for MNIST_VLM + selection, automatically switch away from iid and recover stronger client heterogeneity')
    parser.add_argument('--vlm_dirichlet_alpha', type=float, default=0.3,
                        help='target dirichlet alpha used for MNIST_VLM selection runs when recovering heterogeneity')
    parser.add_argument('--vlm_prompt_heterogeneity', type=str2bool, default=True,
                        help='whether MNIST_VLM clients use rank-specific prompt wording to diversify local updates')
    parser.add_argument('--vlm_selection_min_sim_len', type=int, default=512,
                        help='minimum sim_len used by MNIST_VLM selection to make sketches more discriminative')

    parser.add_argument('--vlm_local_steps', type=int, default=30,
                        help='max local optimization steps per round for VLM/FedBiOT; <=0 means full local epoch')
    parser.add_argument('--vlm_grad_clip_norm', type=float, default=1.0,
                        help='gradient clipping max-norm for VLM/FedBiOT local update and server offsite alignment; <=0 disables clipping')
    parser.add_argument('--statefarm_aug', type=str2bool, default=False,
                        help='enable train-only State Farm image augmentation for JSON VLM datasets')
    parser.add_argument('--statefarm_hflip_p', type=float, default=0.5,
                        help='horizontal flip probability for State Farm train-only augmentation')
    parser.add_argument('--statefarm_color_jitter', type=float, default=0.2,
                        help='ColorJitter strength for State Farm train-only augmentation')
    parser.add_argument('--statefarm_random_resized_crop', type=str2bool, default=True,
                        help='enable RandomResizedCrop for State Farm train-only augmentation')

    parser.add_argument('--federated_include_head', type=str2bool, default=True,
                        help='whether to treat task classifier heads as part of the FedBiOT adapter path; for VLM tasks this should stay True')
    parser.add_argument('--server_public_ratio', type=float, default=0.05,
                        help='ratio of train split reserved as server public data for FedBiOT emulator alignment')
    parser.add_argument('--server_public_max_samples', type=int, default=2048,
                        help='max number of server public samples used for FedBiOT emulator alignment')

    # data split 数据划分:控制 IID/Non-IID 划分方式与超参（shards、Dirichlet α、非均衡度 sgm）。
    parser.add_argument('--n_shards', type=int, default=5,
                        help='number of shards')
    parser.add_argument('--alpha', type=float, default=1,
                        help='parameter of dirichlet')
    parser.add_argument('--sgm', type=float, default=0.3,
                        help='parameter of unbalance')
    parser.add_argument('--split', type=str, default='noniid',
                        help='split method: iid or non-iid')
    parser.add_argument('--noniid_method', type=str, default='dirichlet',
                        help='noniid method: pathological or dirichlet')

    # modules 模块开关:是否启用加密、是否做客户端选择、稀疏化策略（Top-k / Rand-k）。
    parser.add_argument('--enc', type=str2bool, default=True,
                        help='enc or not')
    parser.add_argument('--isSelection', type=str2bool, default=True,
                        help='Client selection or not')
    parser.add_argument('--isSpars', type=str, default='topk',
                        help='sparsification method: topk or randk or topk')
    # sparsification 稀疏化比例:选择的批/分块比例。
    parser.add_argument('--topk', type=float, default=0.2,
                        help='sparfication fraction')
    parser.add_argument('--topk_warmup_rounds', type=int, default=0,
                        help='how many initial rounds use full-batch upload before topk takes effect; 0 means topk is enabled from round 0')
    parser.add_argument('--pkg_score_method', type=str, default='l2',
                        choices=['l2', 'average', 'random'],
                        help='package-level scoring method inside topk/KGC path: l2, average, or random')
    parser.add_argument('--kgc_pkg_coord', type=str2bool, default=True,
                        help='enable KGC-assisted package-mask coordination for CKKS topk uploads')
    parser.add_argument('--kgc_pkg_min_support', type=int, default=2,
                        help='minimum number of selected clients that must choose a package before KGC marks it globally valid')
    parser.add_argument('--kgc_pkg_mask_timeout_s', type=int, default=300,
                        help='max seconds for a client to wait for KGC global package mask')
    parser.add_argument('--kgc_pkg_client_wait_grace_s', type=float, default=60.0,
                        help='extra client-side wait time after KGC package-mask timeout to avoid timeout/finalize races')
    parser.add_argument('--kgc_pkg_weight_fusion_rho', type=float, default=0.5,
                        help='rho in lambda_t = rho * p_sk + (1-rho) * p_cov for KGC package-level contribution-aware aggregation weight')
    parser.add_argument('--kgc_pkg_weight_smooth_eps', type=float, default=1e-12,
                        help='vartheta smoothing term used in f_t package coverage-score denominator')
    parser.add_argument('--kgc_pkg_weight_smooth_xi', type=float, default=1e-6,
                        help='xi smoothing term used when normalizing p_cov package-level effective coverage weights')
    parser.add_argument('--kgc_pkg_weight_debug', type=str2bool, default=True,
                        help='print KGC/client package-aware aggregation weights for debugging')
    parser.add_argument('--client_no_decrypt', type=str2bool, default=True,
                        help='when using CKKS topk, let server decrypt once and broadcast plaintext so clients do not decrypt')

    # Participation privacy layer. Disabled by default to keep the original
    # ESWA/FedPHE pipeline unchanged unless explicitly enabled.
    parser.add_argument('--pp_privacy', type=str2bool, default=False,
                        help='enable local participation privacy control and server-side metadata logging')
    parser.add_argument('--pp_self_select_p', type=float, default=1.0,
                        help='probability that an eligible selected client uploads after local participation filtering')
    parser.add_argument('--pp_synthetic_event_rate', type=float, default=1.0,
                        help='synthetic sensitive-event rate used when no real cause labels are provided')
    parser.add_argument('--pp_synthetic_task_conditioned', type=str2bool, default=True,
                        help='when synthetic causes are used, make local causes follow the server task tau_t')
    parser.add_argument('--pp_task_schedule', type=str, default='round_robin',
                        choices=['fixed', 'round_robin', 'synthetic'],
                        help='server cockpit task schedule for participation-privacy rounds')
    parser.add_argument('--pp_task_types', type=str,
                        default='voice_context,emotion_shift,safety_event,route_context',
                        help='comma separated cockpit task types used by the task scheduler')
    parser.add_argument('--pp_task_file', type=str, default='',
                        help='optional JSONL/CSV file with round/t, task/tau, and optional adapter profile columns')
    parser.add_argument('--pp_task_profile_map', type=str,
                        default='voice_context:text,route_context:text,emotion_shift:multimodal,safety_event:safety,cabin_control:safety',
                        help='task:adapter_profile mapping used by the server task sidecar')
    parser.add_argument('--pp_task_profile_layers', type=str,
                        default='text:2,multimodal:4,safety:6,default:all',
                        help='adapter_profile:active_adapter_layers mapping; all keeps the full adapter')
    parser.add_argument('--pp_task_layer_map', type=str,
                        default='voice_context:2|3,route_context:1|3,emotion_shift:0|1|2|3,safety_event:0|2|3,cabin_control:0|2|3',
                        help='server-public task:adapter_layer_indices mapping inside the adapter, e.g. voice_context:2|3')
    parser.add_argument('--pp_task_head_map', type=str,
                        default='voice_context:intent,route_context:route,emotion_shift:emotion,safety_event:safety,cabin_control:safety',
                        help='server-public task:output_head mapping')
    parser.add_argument('--pp_task_adaptive_adapter', type=str2bool, default=False,
                        help='enable shared task-conditioned adapter-layer masks on all clients in a round')
    parser.add_argument('--pp_task_specific_heads', type=str2bool, default=True,
                        help='use server-selected task-specific output heads when pp_task_adaptive_adapter is enabled')
    parser.add_argument('--pp_eligibility_mode', type=str, default='task_match',
                        choices=['task_match', 'any_event', 'label_stats', 'always'],
                        help='local rule for e_i,t before client-level self-selection')
    parser.add_argument('--pp_task_strict_eligibility', type=str2bool, default=True,
                        help='for NDSS full-adapter PP, require tau_t-matched local update before upload')
    parser.add_argument('--pp_task_label_map', type=str, default='',
                        help='optional task:label1|label2 mapping for dataset-label based local eligibility')
    parser.add_argument('--pp_label_scan_limit', type=int, default=512,
                        help='max local examples scanned when deriving task labels from a dataset object; <=0 scans all')
    parser.add_argument('--pp_cover_k', type=int, default=2,
                        help='minimum anonymity support for released participation evidence')
    parser.add_argument('--pp_pattern_k', type=int, default=0,
                        help='minimum number of clients sharing any non-empty W-round participation pattern; 0 follows pp_cover_k')
    parser.add_argument('--pp_window', type=int, default=5,
                        help='round window used by the k-cover participation scheduler')
    parser.add_argument('--pp_cover_scope', type=str, default='auto',
                        choices=['auto', 'round', 'window_diff', 'window_algebra'],
                        help='k-cover check scope; auto uses window_algebra for full-adapter PP')
    parser.add_argument('--pp_timing_jitter_s', type=float, default=0.0,
                        help='max deterministic upload jitter in seconds for participation metadata smoothing')
    parser.add_argument('--pp_upload_window_s', type=float, default=0.0,
                        help='optional server-side batching window before PP aggregation; <=0 disables the barrier')
    parser.add_argument('--pp_cause_mode', type=str, default='synthetic',
                        choices=['synthetic', 'from_file', 'off'],
                        help='source of local sensitive participation causes')
    parser.add_argument('--pp_cause_file', type=str, default='',
                        help='optional JSONL/CSV file with cid, round/t, and cause/label columns')
    parser.add_argument('--pp_scheduler_action', type=str, default='suppress',
                        choices=['release', 'delay', 'merge', 'suppress'],
                        help='delay/merge/suppress reuse the last safe broadcast on unsafe k-cover rounds when available')
    parser.add_argument('--pp_release_baseline', type=str, default='ours',
                        choices=['ours', 'multiround_secagg'],
                        help='participation release policy: ours uses window k-cover; multiround_secagg uses the AAAI23 codebook-style baseline')
    parser.add_argument('--pp_mrsa_select_k', type=int, default=4,
                        help='Multi-RoundSecAgg-style baseline: planned clients per codebook row')
    parser.add_argument('--pp_mrsa_bin_size', type=int, default=2,
                        help='Multi-RoundSecAgg-style baseline: bin size T0 used by CodeBookDesign_Bin')
    parser.add_argument('--pp_pre_release_selection', type=str2bool, default=True,
                        help='two-stage PP flow: intent first, then only the largest safe S_t uploads full adapters')
    parser.add_argument('--pp_release_fairness', type=str2bool, default=True,
                        help='when several safe S_t subsets have the same size, prefer clients with fewer released rounds')
    parser.add_argument('--pp_metadata_log', type=str2bool, default=True,
                        help='write server-visible participation metadata JSONL logs')
    parser.add_argument('--pp_private_label_log', type=str2bool, default=True,
                        help='write client-side private cause labels for offline attack evaluation')
    parser.add_argument('--pp_full_adapter_upload', type=str2bool, default=True,
                        help='when pp_privacy is enabled, upload the full adapter update for each participating client instead of package-level topk/KGC coordination')

    # encryption paramsy 加密相关:是否批加密、是否统计密文数、选择算法、量化位数、批加密块大小。
    parser.add_argument('--isBatch', type=str2bool, default=True,
                        help='Batch HE or not')
    parser.add_argument('--cipher_count', type=str2bool, default=True,
                        help='ciphertext size')
    parser.add_argument('--algorithm', type=str, default='ckks',
                        help='HE algorithm: paillier,bfv, ckks')
    parser.add_argument('--quan_bits', type=int, default=16,
                        help='quantification bits')
    parser.add_argument('--enc_batch_size', type=int, default=4096,
                        help='Batch Encryption size')
    # ===== ESHE/EP 数域控制（当 ckks + topk 走 ESHE 路径时生效）=====
    # 这里的关键问题不是“scale 越大越好”，而是要避免 EP 打包时发生模回绕。
    # 当前 EP 使用 q0_bits=16，即 q0=2^16。若把 weighted_slots 乘以过大的 ep_scale，
    # 会在 EP_EcdPack -> EP_DcdUnpk 中产生回绕，表现为：
    #   1) 解密数值看起来不一定爆炸；
    #   2) 但语义已经错了，模型精度会长期停在随机猜测附近（MNIST 约 10%）。
    # 对 MNIST/LeNet 这条链路，先把默认值收回到 128.0，更稳妥。
    parser.add_argument('--ep_scale', type=float, default=128.0,
                        help='ESHE EP scale. Use 128.0 first for MNIST/topk to avoid EP wrap-around.')
    parser.add_argument('--ep_clip', type=float, default=0.0,
                        help='Optional clip bound before EP_EcdPack; <=0 disables clipping')
    parser.add_argument('--ep_debug', type=int, default=0,
                        help='Print EP scaling debug info (0/1)')

    parser.add_argument('--eshe_plain_hard_max_abs', type=float, default=0.5,
                        help='Hard fail threshold for ESHE server-side plaintext abs max')
    parser.add_argument('--eshe_plain_hard_p99_abs', type=float, default=0.2,
                        help='Hard fail threshold for ESHE server-side plaintext abs p99')
    parser.add_argument('--eshe_plain_catastrophic_max_abs', type=float, default=4.0,
                        help='For VLM/LoRA path, treat ESHE plaintext as corrupted only when abs max exceeds this catastrophic bound')
    parser.add_argument('--eshe_plain_isolated_clip_abs', type=float, default=1.5,
                        help='For VLM/LoRA path, clip isolated ESHE plaintext spikes to this abs bound before broadcast')

    # selection 选择用的 LSH 宽度
    parser.add_argument('--sim_len', type=int, default=200,
                        help='lsh matrix width')
    parser.add_argument('--selection_gamma', type=float, default=1.0,
                        help='FedPHE cluster threshold gamma; max selected clusters ~= gamma * num_clients')
    parser.add_argument('--selection_alpha', type=float, default=0.5,
                        help='FedPHE fastest-selection alpha for historical/current receive-order priority')
    parser.add_argument('--selection_min_hash_ratio', type=float, default=1.0,
                        help='minimum hash coverage ratio required before running FedPHE selection; use 1.0 to match the paper (all client sketches)')
    parser.add_argument('--selection_warmup_rounds', type=int, default=0,
                        help='force select all clients for the first N rounds before cluster-based selection')
    parser.add_argument('--selection_min_clients', type=int, default=0,
                        help='if cluster-based selection returns fewer than this many clients, fallback to select all clients')
    parser.add_argument('--selection_weight_beta', type=float, default=1.0,
                        help='beta for sketch-side partial aggregation weight p_sk = softmax(-beta * JS)')
    # selection 等待 hash 的最大时间（秒），避免异常时卡太久
    parser.add_argument('--selection_timeout_s', type=int, default=180,
                        help='max seconds to wait for client hashes in selection stage')
    parser.add_argument('--selection_idle_timeout_s', type=int, default=30,
                        help='stop waiting for selection hashes after this many idle seconds')
    parser.add_argument('--recv_msg_timeout_s', type=int, default=None,
                        help='max seconds for server to wait client model-update upload; None uses dataset-specific default')
    parser.add_argument('--round_time_timeout_s', type=int, default=None,
                        help='max seconds for server to wait client round_time ack; None uses dataset-specific default')
    parser.add_argument('--eval_batch_size', type=int, default=64,
                        help='batch size used only for evaluation')
    parser.add_argument('--eval_interval', type=int, default=1,
                        help='Run full evaluation every N rounds. 1 means evaluate every round. Final round is always evaluated.')

    # device and logdir:设备与路径、随机种:CUDA/MPS 开关；日志与数据目录；随机种；rand-k 采样种。
    parser.add_argument('--cuda', action='store_true', default=True,
                        help='enables CUDA training')
    parser.add_argument('--mps', action='store_true', default=True,
                        help='enables macOS GPU training')
    parser.add_argument('--gpu_ids', type=str, default='',
                        help='comma separated visible GPU ids, e.g. 0,1,2,3; empty means auto detect all visible GPUs')
    parser.add_argument("--log_dir", type=str,
                        default="log", help="directory of logs")
    parser.add_argument("--data_dir", type=str,
                        default="data_dir/", help="directory of logs")
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--randk_seed', type=int, default=12, help='random k packages seed')

    parser.add_argument('--vlm_task_mode', type=str, default='classification',
                        choices=['classification', 'generation', 'multilabel'],
                        help='VLM/LLM task mode: classification uses a task head; generation uses causal LM loss.')
    parser.add_argument('--generation_max_new_tokens', type=int, default=16,
                        help='Max new tokens for generation-mode evaluation.')

    parser.add_argument('--generation_eval_max_samples', type=int, default=0,
                        help='If >0, evaluate only this many samples in generation mode for fast smoke tests.')

    parser.add_argument('--generation_debug_print', type=int, default=0,
                        help='Print first N generation predictions during generation-mode evaluation.')

    parser.add_argument('--generation_score_batch_size', type=int, default=64,
                        help='Internal batch size for teacher-forced candidate label scoring.')

    return parser.parse_args()


# 固定随机性:统一设置 Python/Torch/Numpy 的种子；固定 cuDNN 行为以保证可复现；指定 GPU 0。
def seed_everything(seed, is_cuda, gpu_ids='0'):
    """
    Seed function for randomization

    Args:
        seed (`int`):
            The seed in the parameters.
        is_cuda (`bool`):
            Whether to enable CUDA training.
    Returns:
        None
    """
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # initialize the gpu device ids
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_ids)
    if is_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# 日志文件初始化:若存在旧日志则删除，保证每次运行从空日志开始。
def init_logger(log_dir, dataset):
    """
    Remove the historical log file

    Args:
        log_dir (`arg_parse` ):
            The directory to save log files.
    Returns:
        None
    """
    log_file = os.path.join(log_dir, dataset + '.log')
    if os.path.exists(log_file):
        os.remove(log_file)


# 初始化 CKKS 上下文并保存:创建 CKKS context（8192、模链 60-40-40-60、缩放 2^40），生成 Galois keys（用于旋转/打包）；
# 包含私钥地序列化到 data_dir/context_params。
def ckks_init(data_dir):
    """
    Initialize and write context in CKKS encryption mode.

    Args:
        data_dir (`str`):
            Directory for data to store.

    Returns:
        None.
    """
    ckks_ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192, coeff_mod_bit_sizes=[60, 40, 40, 60])
    ckks_ctx.global_scale = 2 ** 40
    ckks_ctx.generate_galois_keys()
    params = ckks_ctx.serialize(save_secret_key=True)
    ckks_file = os.path.join(data_dir + 'context_params')
    with open(ckks_file, "wb") as f:
        f.write(params)


# 初始化 BFV 上下文并保存
def bfv_init(data_dir):
    """
    Initialize and write context in BFV encryption mode.

    Args:
        data_dir (`str`):
            Directory for data to store.

    Returns:
        None.
    """
    bfv_ctx = ts.context(ts.SCHEME_TYPE.BFV, poly_modulus_degree=8192, plain_modulus=1032193)
    params = bfv_ctx.serialize(save_secret_key=True)
    ckks_file = os.path.join(data_dir + 'bfv_ctx')
    with open(ckks_file, "wb") as f:
        f.write(params)


# 初始化 Paillier
def paillier_init():
    """
    Initialize context in paillier encryption mode.

    Args:
        None.

    Returns:
        enc_tools (`dict`):
            cls_paillier (`context`):
                PaillierCipher context.
            mod (`int`):
                mod size.
            num_bits_per_batch (`int`):
                bit length for one package.
    """
    enc_tools = {}
    cls_paillier = PaillierCipher()
    cls_paillier.generate_key(n_length=2048)
    mod = pow(cls_paillier.get_n(), 2)

    enc_tools['cls_paillier'] = cls_paillier
    enc_tools['mod'] = mod
    enc_tools['num_bits_per_batch'] = (cls_paillier.get_n() ** 2).bit_length()
    return enc_tools


# 多进程 IPC（进程间通信）资源:打印/队列互斥锁；终止标记；同步事件（客户端/服务器）；双向管道（发/收），队列用于发送聚合结果、准确率、哈希、下一轮选中客户端等。
def IPC_init(n_clients, n_gpu_locks=1):
    """
    IPC communication between processes.

    Args:
        n_clients (`int` ):
            The num of clients to participate.
    Returns:
        `dict`: The locks, pipes, queues, flag, event in multiprocessing communication.
                lock_print, queue_lock (`Lock`):
                    Process lock for print and logging.
                flag (`Value`):
                    Record whether the iteration is terminated.
                e, e_server (`Event`):
                    Synchronization with clients.
                pipes, send_pipes (`Pipe`):
                    (Encrypted) gradients send to the server.
                queues, acc_queue, hash_queue, clients_queues (`Queue`):
                    Server send (encrypted) aggregated gradients to clients,
                    clients send local accuracy to the server,
                    clients send hash value to the server,
                    server send clients selected in the next epoch.
    """
    lock_print = mp.Lock()
    queue_lock = mp.Lock()
    # 多卡并行：每张 GPU 各自维护一把锁，同一时刻每张卡只跑一个 client。
    # 这样 4 张卡就能并行 4 个 client，而不是所有 client 都串行挤在 0 号卡。
    gpu_locks = [mp.Lock() for _ in range(max(1, int(n_gpu_locks)))]
    gpu_lock = gpu_locks[0]

    flag = mp.Value('b', False)

    e = mp.Event()
    e_server = mp.Event()

    pipes = [mp.Pipe() for _ in range(n_clients)]
    send_pipes = [mp.Pipe() for _ in range(n_clients)]

    queues = [mp.Queue(1) for _ in range(n_clients)]
    acc_queue = mp.Queue(n_clients)
    # 关键：hash_queue 不能设成有界，否则 client put() 可能阻塞，server 永远收不齐 hash -> 卡死
    hash_queue = mp.Queue()
    clients_queues = mp.Queue(n_clients)

    # 新增，新版本 KDC 通信必需
    # server -> KDC
    kdc_server_q = mp.Queue()
    # KDC -> server
    kdc_server_resp_q = mp.Queue()
    # clients -> KDC, used by KGC-assisted package-mask coordination
    kdc_mask_q = mp.Queue()
    # KDC -> each client, 用 dict 满足 kdc.py 里的 .get(cid)
    kdc_cli_queues = {i: mp.Queue() for i in range(n_clients)}

    kwargs_IPC = {
        'lock': lock_print,
        'e': e,
        'client_pipes': pipes,
        'queues': queues,
        'flag': flag,
        'e_server': e_server,
        'acc_queue': acc_queue,
        'hash_queue': hash_queue,
        'queue_lock': queue_lock,
        'gpu_lock': gpu_lock,
        'gpu_locks': gpu_locks,
        'clients_queues': clients_queues,
        'send_pipes': send_pipes,

        # 新增这三项
        'kdc_server_q': kdc_server_q,
        'kdc_server_resp_q': kdc_server_resp_q,
        'kdc_mask_q': kdc_mask_q,
        'kdc_cli_queues': kdc_cli_queues,
    }
    return kwargs_IPC


# 设备选择:优先 CUDA，其次 macOS 的 MPS，最后 CPU。
def device_init(is_cuda, is_mps):
    """
    Determine which device to train on.

    Args:
        is_cuda (`bool`):
            Whether to enable CUDA training.
        is_mps (`bool`):
            Whether to enable mps training.
    Returns:
        None
    """
    use_cuda = is_cuda and torch.cuda.is_available()
    use_mps = is_mps and torch.backends.mps.is_available()
    if use_cuda:
        device = torch.device("cuda")
    elif use_mps:
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    return device


def main():
    """
    Main function.

    """
    # 设置多进程启动方式为 spawn（跨平台、与 GPU/加密库更安全）。
    mp.set_start_method('spawn', force=True)
    # 解析命令行参数。
    args = arg_parse()

    pp_forced_full_adapter = False
    pp_forced_no_eswa_selection = False
    if bool(getattr(args, "pp_privacy", False)) and bool(getattr(args, "pp_full_adapter_upload", True)):
        pp_forced_full_adapter = str(getattr(args, "isSpars", "")).lower() != "full" or bool(
            getattr(args, "kgc_pkg_coord", False)
        )
        pp_forced_no_eswa_selection = bool(getattr(args, "isSelection", False))
        args.isSpars = "full"
        args.kgc_pkg_coord = False
        args.topk = 1.0
        args.isSelection = False

    # 再次确保 PyTorch 在每个进程里不会默认开很多线程（多进程 + 多线程会把机器拖死）
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    # 固定随机源；清理日志；确定设备；准备进程通信资源。
    user_gpu_ids_raw = str(getattr(args, 'gpu_ids', '')).strip()
    env_gpu_ids_raw = str(os.environ.get("CUDA_VISIBLE_DEVICES", "")).strip()

    if user_gpu_ids_raw != '':
        visible_gpu_ids = [g.strip() for g in user_gpu_ids_raw.split(',') if g.strip() != '']
    elif env_gpu_ids_raw != '':
        visible_gpu_ids = [g.strip() for g in env_gpu_ids_raw.split(',') if g.strip() != '']
    else:
        visible_gpu_ids = []
        if args.cuda:
            try:
                gpu_lines = [ln.strip() for ln in os.popen("nvidia-smi --list-gpus 2>/dev/null").read().splitlines() if
                             ln.strip() != ""]
                if len(gpu_lines) > 0:
                    visible_gpu_ids = [str(i) for i in range(len(gpu_lines))]
            except Exception:
                visible_gpu_ids = []

    if len(visible_gpu_ids) == 0:
        visible_gpu_ids = ['0']

    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    # 先设置 CUDA_VISIBLE_DEVICES，让后续 device_count() 看到的是“过滤后的本地槽位”
    seed_everything(args.seed, args.cuda, ','.join(visible_gpu_ids))

    # 不再盲信命令行里的 --gpu_ids，而是以当前进程实际可见的 CUDA 槽位数为准。
    actual_cuda_slots = 0
    if args.cuda:
        try:
            if torch.cuda.is_available():
                actual_cuda_slots = int(torch.cuda.device_count())
        except Exception:
            actual_cuda_slots = 0

    # 统一用“CUDA_VISIBLE_DEVICES 之后的本地槽位”做设备分工：
    # - 实际可见 >= 2 张卡：server=0, teacher=1
    # - 实际可见只有 1 张卡：server=0, teacher=0
    # - client 只在剩余卡上轮转；若没有剩余卡，则回退到现有可用卡
    if actual_cuda_slots > 0:
        args.server_gpu_id = 0
        args.teacher_gpu_id = 1 if actual_cuda_slots > 1 else 0

        if actual_cuda_slots >= 3:
            client_gpu_slots = list(range(2, actual_cuda_slots))
        else:
            client_gpu_slots = list(range(actual_cuda_slots))
            if len(client_gpu_slots) == 0:
                client_gpu_slots = [0]
    else:
        # CUDA 不可用或当前进程实际没有可见 GPU 时，给出保底值
        args.server_gpu_id = 0
        args.teacher_gpu_id = 0
        client_gpu_slots = [0]

    args.client_gpu_ids = ','.join(str(x) for x in client_gpu_slots)
    args.actual_cuda_slots = actual_cuda_slots

    init_logger(args.log_dir, args.dataset)
    if pp_forced_full_adapter:
        logging(
            "[main][PP] pp_full_adapter_upload=True: force isSpars=full, "
            "kgc_pkg_coord=False, topk=1.0 for client-level participation privacy.",
            args,
        )
    if pp_forced_no_eswa_selection:
        logging(
            "[main][PP] pp_full_adapter_upload=True: disable ESWA MinHash client selection; "
            "all clients receive each public cockpit task and local eligibility/self-selection decides upload.",
            args,
        )

    device = device_init(args.cuda, args.mps)

    kwargs_IPC = IPC_init(args.n_clients, n_gpu_locks=len(client_gpu_slots))

    # 若启用加密：按算法初始化所需上下文/密钥（CKKS、Paillier、BFV）。
    # Paillier 返回的工具挂到 IPC 字典（让服务器/客户端都能用）。
    if args.enc:
        if args.algorithm == 'ckks':
            ckks_init(args.data_dir)
        elif args.algorithm == 'paillier':
            enc_tools = paillier_init()
            kwargs_IPC.update({'enc_tools': enc_tools, })
        elif args.algorithm == 'bfv':
            bfv_init(args.data_dir)
        else:
            raise ValueError("invalid algorithm!")

    logging(
        "GPU role mapping: visible_gpus={}, server_gpu_id={}, teacher_gpu_id={}, client_gpu_ids={}".format(
            visible_gpu_ids,
            getattr(args, 'server_gpu_id', 0),
            getattr(args, 'teacher_gpu_id', 0),
            getattr(args, 'client_gpu_ids', '0'),
        ),
        args,
    )

    # 打印一次性配置信息到日志：设备、学习率、客户端数、轮数、是否加密/批加密/稀疏化/选择、Top-k 比例、批加密大小等。
    logging("Basic information: device {}, learning rate {}, num clients {}, epochs {},noniid_method {},\
            isEnc {},isBatch {},sparsification {}, client selection {},topk {}, enc_batch_size {}".format(
        device, args.lr, args.n_clients, args.epochs, args.noniid_method, args.enc, args.isBatch, args.isSpars,
        args.isSelection, args.topk, args.enc_batch_size), args)
    # 交给 fed.run 启动联邦训练：会创建服务器/客户端进程，进行本地训练、加密上传、同态聚合、下发等。
    run(args, kwargs_IPC, device)


if __name__ == '__main__':
    main()

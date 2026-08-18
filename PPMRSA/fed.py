import os
import json
import torch
import torch.multiprocessing as mp
import numpy as np

import utils.min_hash as lsh
from utils.util import logging, init_prop, model_init
from client_new import client_process, params_tolist
from server_new import server_process
from kdc import kdc_process
from utils.dataset import load_dataset, load_exist, _build_split_meta, _split_meta_path
from models.qwen2_5_vl_fedbiot import emotion_collate_fn

try:
    from privacy.pp_events import write_task_sidecar
except Exception:
    write_task_sidecar = None


VLM_DATASETS = {'DRIVER_EMOTION', 'MNIST_VLM', 'MIVS', 'NUSCENES_QA'}


def _apply_mnist_vlm_selection_cfg(args):
    force_refresh_split = False

    if args.dataset != 'MNIST_VLM':
        return force_refresh_split

    default_emotion_prompt = 'Classify the driver facial emotion into one of anger, disgust, fear, happy, neutral, sad, surprise.'
    if getattr(args, 'emotion_prompt', default_emotion_prompt) == default_emotion_prompt:
        args.emotion_prompt = 'Classify the handwritten digit into one of 0, 1, 2, 3, 4, 5, 6, 7, 8, 9.'

    if getattr(args, 'isSelection', False):
        target_sim_len = int(getattr(args, 'vlm_selection_min_sim_len', 512))
        if int(getattr(args, 'sim_len', target_sim_len)) < target_sim_len:
            args.sim_len = target_sim_len

        if int(getattr(args, 'selection_idle_timeout_s', 30)) < 30:
            args.selection_idle_timeout_s = 30

        # 关键修复：
        # MNIST_VLM + selection 在前几轮非常容易因为 sketch 还不稳定而过早塌缩到极少客户端。
        # 若用户没有显式设置，则给一个稳定默认值。
        if int(getattr(args, 'selection_warmup_rounds', 0)) <= 0:
            args.selection_warmup_rounds = 2

        if int(getattr(args, 'selection_min_clients', 0)) <= 0:
            args.selection_min_clients = max(4, int(np.ceil(float(args.n_clients) * 0.5)))

    if getattr(args, 'isSelection', False) and getattr(args, 'vlm_force_selection_heterogeneity', True):
        if args.split != 'noniid':
            args.split = 'noniid'
            force_refresh_split = True

        if getattr(args, 'noniid_method', 'dirichlet') != 'dirichlet':
            args.noniid_method = 'dirichlet'
            force_refresh_split = True

        target_alpha = float(getattr(args, 'vlm_dirichlet_alpha', 0.3))
        if float(getattr(args, 'alpha', target_alpha)) > target_alpha:
            args.alpha = target_alpha
            force_refresh_split = True

    return force_refresh_split


def run(args, kwargs_IPC, device):
    force_refresh_split = _apply_mnist_vlm_selection_cfg(args)

    train_file = os.path.join(args.data_dir, args.dataset + '_train')
    test_file = os.path.join(args.data_dir, args.dataset + '_test')
    split_meta_file = _split_meta_path(args)

    if force_refresh_split:
        for cache_file in (train_file, test_file, split_meta_file):
            try:
                os.remove(cache_file)
            except FileNotFoundError:
                pass

    need_regenerate = False
    expected_split_meta = _build_split_meta(args)

    if not os.path.exists(train_file) or not os.path.exists(test_file):
        need_regenerate = True
    else:
        cached_split_meta = None
        if os.path.exists(split_meta_file):
            try:
                with open(split_meta_file, "r", encoding="utf-8") as f:
                    cached_split_meta = json.load(f)
            except Exception:
                cached_split_meta = None

        if cached_split_meta != expected_split_meta:
            print(
                f"[run] cached split meta mismatch. Regenerating split files...\n"
                f"  cached={cached_split_meta}\n"
                f"  expect={expected_split_meta}"
            )
            for cache_file in (train_file, test_file, split_meta_file):
                try:
                    os.remove(cache_file)
                except FileNotFoundError:
                    pass
            need_regenerate = True
        else:
            client_train_datasets, client_test_datasets, data_info, server_test_sets = load_exist(args)
            if len(client_train_datasets) != args.n_clients or len(client_test_datasets) != args.n_clients:
                print(
                    f"[run] cached split mismatch: "
                    f"len(train)={len(client_train_datasets)}, len(test)={len(client_test_datasets)}, "
                    f"args.n_clients={args.n_clients}. Regenerating split files..."
                )
                for cache_file in (train_file, test_file, split_meta_file):
                    try:
                        os.remove(cache_file)
                    except FileNotFoundError:
                        pass
                need_regenerate = True
            else:
                print("Load last files!")

    if need_regenerate:
        client_train_datasets, client_test_datasets, data_info, server_test_sets = load_dataset(args)
        print("Generate new files!")

    # 关键：分类类别数直接从真实数据集里拿，而不是手写死
    args.num_labels = int(data_info["num_classes"])
    args.emotion_labels = ",".join([str(x) for x in data_info["classes"]])

    server_public_sets = None
    if args.dataset in VLM_DATASETS and int(getattr(args, "offsite_align_steps", 0)) > 0:
        public_ratio = float(getattr(args, "server_public_ratio", 0.0) or 0.0)
        if public_ratio > 0:
            concat_train = torch.utils.data.ConcatDataset(client_train_datasets)
            public_num = int(round(len(concat_train) * public_ratio))

            public_cap = int(getattr(args, "server_public_max_samples", 0) or 0)
            if public_cap > 0:
                public_num = min(public_num, public_cap)

            public_num = max(1, min(len(concat_train), public_num))
            rng = np.random.default_rng(int(args.seed))
            public_indices = sorted(
                rng.choice(len(concat_train), size=public_num, replace=False).tolist()
            )
            server_public_sets = torch.utils.data.Subset(concat_train, public_indices)
            logging(
                f"[run] built server public set with {len(server_public_sets)} samples "
                f"(ratio={public_ratio:.4f}, cap={public_cap}) for offsite alignment.",
                args
            )

    train_weights, test_weights = init_prop(client_train_datasets, client_test_datasets, args.n_clients)

    logging("training weights: {}".format(train_weights), args)
    logging("testing weights:{}".format(test_weights), args)
    for idx in range(args.n_clients):
        logging(
            'client{}, train samples {},test samples {}'.format(
                idx,
                len(client_train_datasets[idx]),
                len(client_test_datasets[idx])
            ),
            args
        )
    logging("data split finished!", args)

    kwargs = {
        'batch_size': args.batch_size,
        'shuffle': True,
        'drop_last': True
    }

    # VLM 数据集不能走默认 tensor stack，需要自定义 collate_fn；
    # 同时不能再 drop_last=True，否则小客户端很容易整轮 0 batch。
    if args.dataset in VLM_DATASETS:
        kwargs['collate_fn'] = emotion_collate_fn
        kwargs['drop_last'] = False

    if args.cuda and torch.cuda.is_available():
        kwargs.update({
            'num_workers': 0,
            'pin_memory': True,
        })

    # 这里只需要拿一份“客户端 student 模型”出来做参数维度统计
    # 对 VLM / FedBiOT，不要把这份临时统计模型放到 GPU；
    # 否则主进程会白占一整份 VLM 显存，和 server/client 进程叠加后极易 OOM。
    stat_device = torch.device("cpu") if args.dataset in VLM_DATASETS else device
    model = model_init(args.dataset, stat_device, args=args, role='client')
    params_list, params_num, layer_shape = params_tolist(model)
    total_sum = sum(params_num.values())
    del model
    if args.dataset in VLM_DATASETS and torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.enc and args.algorithm == 'paillier':
        enc_tools = kwargs_IPC['enc_tools']
        enc_tools.update({'total_params': total_sum})
        kwargs_IPC.update({'enc_tools': enc_tools})

    batch_num = int(np.ceil(total_sum / args.enc_batch_size))
    if args.enc and args.isBatch:
        logging("Batch num:{}".format(batch_num), args)

    if args.isSelection:
        random_R = lsh.gen_random_R(input_len=total_sum, sim_len=args.sim_len)
        kwargs_IPC.update({'random_R': random_R})

    import pickle
    import time

    os.makedirs(args.data_dir, exist_ok=True)
    selected_file = os.path.join(args.data_dir, args.dataset + 'selected')
    if os.path.exists(selected_file):
        os.remove(selected_file)
        logging(f"[main] removed old selected file", args)

    client_selected = list(range(args.n_clients))
    init_weights = list(train_weights)
    with open(selected_file, "wb") as f:
        pickle.dump([client_selected, init_weights], f)
    logging(
        f"[main] initialized selected file: {len(client_selected)} clients with weights "
        f"{[round(w, 4) for w in init_weights[:5]]}...",
        args
    )
    if write_task_sidecar is not None and (
        bool(getattr(args, "pp_privacy", False))
        or bool(getattr(args, "pp_task_adaptive_adapter", False))
    ):
        try:
            task_desc = write_task_sidecar(args, 1)
            logging(
                f"[main][PP][task] initialized round=1 "
                f"task={task_desc.get('task')} profile={task_desc.get('profile')} "
                f"layers={task_desc.get('adapter_layers')} head={task_desc.get('task_head')}",
                args,
            )
        except Exception as task_e:
            logging(f"[main][PP][task][warn] failed to initialize task sidecar: {repr(task_e)}", args)

    p_kdc = mp.Process(target=kdc_process, args=(args, kwargs_IPC))
    p_kdc.start()
    time.sleep(0.2)

    processes = [p_kdc]

    for rank in range(args.n_clients + 1):
        if rank == 0:
            p = mp.Process(
                target=server_process,
                args=(
                    args,
                    kwargs_IPC,
                    total_sum,
                    batch_num,
                    train_weights,
                    test_weights,
                    server_test_sets,
                    server_public_sets,
                    kwargs
                )
            )
        else:
            # 注意：这里不再把大模型对象直接传给子进程，避免 Qwen 进程间复制/序列化问题
            p = mp.Process(
                target=client_process,
                args=(
                    rank - 1,
                    args,
                    None,
                    device,
                    client_train_datasets[rank - 1],
                    client_test_datasets[rank - 1],
                    kwargs,
                    kwargs_IPC,
                    train_weights
                )
            )
        p.start()
        processes.append(p)

    # 不再直接无脑 join。
    # 若某个子进程异常退出（exitcode != 0），则主动广播 shutdown，避免其它进程继续阻塞导致主进程“卡死”。
    abnormal_proc = None
    alive_processes = list(processes)

    while len(alive_processes) > 0:
        next_alive = []

        for p in alive_processes:
            p.join(timeout=1.0)

            if p.exitcode is None:
                next_alive.append(p)
                continue

            if p.exitcode != 0 and abnormal_proc is None:
                abnormal_proc = p

        if abnormal_proc is not None:
            logging(
                f"[main][fatal] child process pid={abnormal_proc.pid} exited abnormally with exitcode={abnormal_proc.exitcode}. "
                f"broadcast shutdown to avoid hanging joins.",
                args
            )

            try:
                kwargs_IPC['flag'].value = True
            except Exception:
                pass

            try:
                kwargs_IPC['e'].set()
            except Exception:
                pass

            try:
                kwargs_IPC['e_server'].set()
            except Exception:
                pass

            try:
                kdc_server_q = kwargs_IPC.get('kdc_server_q')
                if kdc_server_q is not None:
                    kdc_server_q.put({"op": "shutdown"})
            except Exception:
                pass

            for p in next_alive:
                try:
                    p.terminate()
                except Exception:
                    pass

            for p in next_alive:
                try:
                    p.join(timeout=5.0)
                except Exception:
                    pass

            break

        alive_processes = next_alive

    logging('Final End', args)

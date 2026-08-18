from torchvision import datasets, transforms
from torchvision.transforms import ToTensor
from torch.utils.data import Dataset
from PIL import Image, ImageOps
import numpy as np
from utils.subset import CustomSubset
from utils.partition import CIFAR10Partitioner, MNISTPartitioner, FMNISTPartitioner, CIFAR100Partitioner, BasicPartitioner
import pickle
import os
import csv
import random
import json

'''
load and split dataset for clients
'''

DEFAULT_DRIVER_EMOTION_CLASSES = [
    'anger', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise'
]

JSON_VLM_DATASETS = ('MIVS', 'NUSCENES_QA')


def _split_meta_path(args):
    return os.path.join(args.data_dir, args.dataset + '_split_meta.json')


def _build_split_meta(args):
    meta = {
        "dataset": str(args.dataset),
        "n_clients": int(args.n_clients),
        "split": str(args.split),
        "seed": int(args.seed),
    }

    if str(args.dataset) in ("MNIST", "MNIST_VLM", "FashionMNIST", "CIFAR10", "CIFAR100") + JSON_VLM_DATASETS:
        if str(args.split) == "noniid":
            meta["noniid_method"] = str(getattr(args, "noniid_method", ""))
            if meta["noniid_method"] == "dirichlet":
                meta["alpha"] = float(getattr(args, "alpha", 0.0))
                meta["sgm"] = float(getattr(args, "sgm", 0.0))
            elif meta["noniid_method"] == "pathological":
                meta["n_shards"] = int(getattr(args, "n_shards", 0))

    if str(args.dataset) == "DRIVER_EMOTION":
        meta["emotion_test_ratio"] = float(getattr(args, "emotion_test_ratio", 0.2))
        meta["emotion_metadata_csv"] = str(getattr(args, "emotion_metadata_csv", "") or "")
        meta["emotion_data_root"] = str(getattr(args, "emotion_data_root", "") or "")

    if str(args.dataset) in JSON_VLM_DATASETS:
        meta["json_data_root"] = str(getattr(args, "json_data_root", "") or "")
        meta["image_root"] = str(getattr(args, "image_root", "") or "")
        meta["json_text_field"] = str(getattr(args, "json_text_field", "input") or "input")
        meta["json_label_field"] = str(getattr(args, "json_label_field", "output") or "output")
        meta["statefarm_aug"] = bool(getattr(args, "statefarm_aug", False))
        meta["statefarm_hflip_p"] = float(getattr(args, "statefarm_hflip_p", 0.5))
        meta["statefarm_color_jitter"] = float(getattr(args, "statefarm_color_jitter", 0.2))
        meta["statefarm_random_resized_crop"] = bool(getattr(args, "statefarm_random_resized_crop", True))

    return meta


def _save_split_meta(args):
    os.makedirs(args.data_dir, exist_ok=True)
    meta_file = _split_meta_path(args)
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(_build_split_meta(args), f, ensure_ascii=False, sort_keys=True, indent=2)

class MNISTVLMWrapper(Dataset):
    def __init__(self, base_set):
        self.base_set = base_set
        self.classes = [str(i) for i in range(10)]
        self.targets = [int(x) for x in base_set.targets]
        self.data = base_set.data
        self.input_size = 28
        self.num_channels = 3

    def __len__(self):
        return len(self.base_set)

    def __getitem__(self, index):
        image, label = self.base_set[index]
        if isinstance(image, Image.Image):
            pil_image = image.convert('RGB')
        else:
            if hasattr(image, 'detach'):
                image = image.detach().cpu().numpy()
            image = np.asarray(image)
            if image.ndim == 3 and image.shape[0] == 1:
                image = image[0]
            if image.dtype != np.uint8:
                image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
            pil_image = Image.fromarray(image, mode='L').convert('RGB')
        return pil_image, int(label)


class DynamicLabelPartitioner(BasicPartitioner):
    def __init__(self, targets, num_clients, num_classes,
                 partition='iid', dir_alpha=None, major_classes_num=1,
                 verbose=True, seed=None):
        self.num_classes = max(1, int(num_classes))
        super().__init__(
            targets=targets,
            num_clients=num_clients,
            partition=partition,
            dir_alpha=dir_alpha,
            major_classes_num=major_classes_num,
            verbose=verbose,
            seed=seed,
        )


class JsonVLMDataset(Dataset):
    def __init__(self, records, dataset_name, classes, class_to_idx,
                 text_field='input', label_field='output', image_root='', args=None, is_train=False):
        self.records = list(records)
        self.dataset_name = str(dataset_name)
        self.classes = list(classes)
        self.class_to_idx = dict(class_to_idx)
        self.text_field = str(text_field or 'input')
        self.label_field = str(label_field or 'output')
        self.image_root = str(image_root or '')
        self.input_size = 224
        self.num_channels = 3
        self.args = args
        self.task_mode = str(getattr(args, 'vlm_task_mode', 'classification') or 'classification').strip().lower()
        self.is_train = bool(is_train)
        self.statefarm_aug = bool(self.is_train and getattr(args, 'statefarm_aug', False))
        self.statefarm_hflip_p = max(0.0, min(1.0, float(getattr(args, 'statefarm_hflip_p', 0.5))))
        self._statefarm_crop = None
        self._statefarm_color_jitter = None
        self._statefarm_rotation = None
        if self.statefarm_aug:
            if bool(getattr(args, 'statefarm_random_resized_crop', True)):
                self._statefarm_crop = transforms.RandomResizedCrop(
                    self.input_size,
                    scale=(0.75, 1.0),
                )
            jitter = max(0.0, float(getattr(args, 'statefarm_color_jitter', 0.2)))
            if jitter > 0:
                self._statefarm_color_jitter = transforms.ColorJitter(
                    brightness=jitter,
                    contrast=jitter,
                    saturation=jitter,
                    hue=min(0.1, jitter * 0.5),
                )
            self._statefarm_rotation = transforms.RandomRotation(degrees=5)
        self.data = np.zeros((1, self.input_size, self.input_size, 3), dtype=np.uint8)
        if self.dataset_name == 'MIVS' and self.label_field == 'category' and self.task_mode == 'multilabel':
            self.targets = [
                self.class_to_idx[self._mivs_primary_label_from_category(self._label_from_record(row))]
                for row in self.records
            ]
        else:
            self.targets = [
                self.class_to_idx[self._label_from_record(row)]
                for row in self.records
            ]

    def __len__(self):
        return len(self.records)

    def _mivs_multi_labels_from_category(self, category):
        category = str(category or '').strip()
        y = [0.0] * 6

        # index mapping:
        # 0: 车载控制
        # 1: 车载控制_multi
        # 2: 地图
        # 3: 音乐
        # 4: 天气
        # 5: 打电话
        if '车载控制_multi' in category:
            y[1] = 1.0
        elif '车载控制' in category:
            y[0] = 1.0

        if '地图' in category:
            y[2] = 1.0
        if '音乐' in category:
            y[3] = 1.0
        if '天气' in category:
            y[4] = 1.0
        if '打电话' in category:
            y[5] = 1.0

        return y

    def _mivs_primary_label_from_category(self, category):
        y = self._mivs_multi_labels_from_category(category)
        for idx, v in enumerate(y):
            if float(v) > 0:
                return self.classes[idx]
        return self.classes[0]

    def _label_from_record(self, row):
        return str(row.get(self.label_field, '')).strip()

    def _input_from_record(self, row):
        raw_input = str(row.get(self.text_field, '') or '')
        if self.dataset_name == 'NUSCENES_QA':
            raw_input = raw_input.lstrip()
            if raw_input.startswith('<image>'):
                raw_input = raw_input[len('<image>'):]
                raw_input = raw_input.lstrip('\r\n')
        return raw_input

    def _text_from_record(self, row):
        instruction = str(row.get('instruction', '') or '').strip()
        input_text = self._input_from_record(row).strip()

        # MIVS category classification uses the user command itself as the discriminative input.
        # Do not prepend the constant instruction, otherwise hidden-state pooling is dominated by
        # nearly identical prompt tokens across all samples.
        if self.dataset_name == 'MIVS' and self.label_field == 'category' and self.text_field == 'input':
            return input_text

        if instruction and input_text:
            return instruction + '\n' + input_text
        return instruction or input_text

    def _generation_code_from_label(self, label_text):
        if self.dataset_name == 'MIVS' and self.label_field == 'category':
            idx = int(self.class_to_idx[str(label_text)])
            if idx < 0 or idx >= 26:
                raise ValueError(f'MIVS code-label mode supports at most 26 classes, got idx={idx}')
            return chr(ord('A') + idx)
        return str(label_text)

    def _generation_prompt_from_record(self, row):
        user_cmd = str(row.get('input', '') or '').strip()
        if not user_cmd:
            user_cmd = self._input_from_record(row).strip()

        if self.dataset_name == 'MIVS' and self.label_field == 'category':
            codes = [chr(ord('A') + i) for i in range(len(self.classes))]
            mapping = '；'.join([f"{c}={lab}" for c, lab in zip(codes, self.classes)])
            return (
                "请根据车载用户指令判断其所属类别，只输出类别编号。\n"
                f"类别编号：{mapping}\n"
                f"用户指令：{user_cmd}\n"
                "答案："
            )

        instruction = str(row.get('instruction', '') or '').strip()
        if instruction:
            return instruction + "\n用户指令：" + user_cmd + "\n答案："
        return "用户指令：" + user_cmd + "\n答案："

    def _image_from_record(self, row):
        """
        Build image from one JSON record.

        Correct rule:
        - If the sample provides an image path, load the real image from image_root.
        - If the sample has no image path, fall back to a white image for text-only datasets such as MIVS.

        This avoids the previous behavior where dataset_name == 'MIVS' always returned a white image,
        even when the JSON record actually came from NuScenes-QA and contained a valid image field.
        """
        rel_path = str(
            row.get("image", "")
            or row.get("image_path", "")
            or row.get("img", "")
            or row.get("file_name", "")
            or ""
        ).strip()

        if rel_path:
            if os.path.isabs(rel_path):
                image_path = rel_path
            else:
                image_root = str(getattr(self, "image_root", "") or "").strip()
                image_path = os.path.join(image_root, rel_path)

            if not os.path.isfile(image_path):
                raise FileNotFoundError(
                    f"JSON VLM image not found: {image_path}. "
                    f"image_root={getattr(self, 'image_root', None)}, rel_path={rel_path}"
                )

            return Image.open(image_path).convert("RGB")

        return Image.new("RGB", (self.input_size, self.input_size), (255, 255, 255))

    def _swap_statefarm_hflip_label(self, label_text):
        swaps = {
            'texting_right': 'texting_left',
            'texting_left': 'texting_right',
            'talking_phone_right': 'talking_phone_left',
            'talking_phone_left': 'talking_phone_right',
        }
        label_text = str(label_text)
        swapped = swaps.get(label_text, None)
        if swapped is not None and swapped in self.class_to_idx:
            return swapped

        lower_label = label_text.lower()
        swapped = swaps.get(lower_label, None)
        if swapped is not None and swapped in self.class_to_idx:
            return swapped

        return label_text

    def _apply_train_augmentation(self, image, label_text):
        if not self.statefarm_aug:
            return image, label_text

        if self._statefarm_crop is not None:
            image = self._statefarm_crop(image)
        if self._statefarm_color_jitter is not None:
            image = self._statefarm_color_jitter(image)
        if self._statefarm_rotation is not None:
            image = self._statefarm_rotation(image)

        if random.random() < self.statefarm_hflip_p:
            image = ImageOps.mirror(image)
            label_text = self._swap_statefarm_hflip_label(label_text)

        return image, label_text

    def __getitem__(self, index):
        row = self.records[index]
        label_text = self._label_from_record(row)
        image, label_text = self._apply_train_augmentation(self._image_from_record(row), label_text)

        if self.task_mode == 'multilabel' and self.dataset_name == 'MIVS' and self.label_field == 'category':
            primary_label = self._mivs_primary_label_from_category(label_text)
            return {
                'image': image,
                'label': int(self.class_to_idx[primary_label]),
                'multi_labels': self._mivs_multi_labels_from_category(label_text),
                'texts': self._text_from_record(row),
                'label_text': label_text,
                'id': row.get('id', str(index)),
            }

        if self.task_mode == 'generation':
            return {
                'image': image,
                'label': int(self.class_to_idx[label_text]),
                'texts': self._generation_prompt_from_record(row),
                'target_texts': self._generation_code_from_label(label_text),
                'label_text': label_text,
                'id': row.get('id', str(index)),
            }

        return {
            'image': image,
            'label': int(self.class_to_idx[label_text]),
            'texts': self._text_from_record(row),
            'label_text': label_text,
            'id': row.get('id', str(index)),
        }


class PPBEmoMiddleFrameDataset(Dataset):
    def __init__(self, rows, classes=None, frame_mode='middle'):
        self.rows = list(rows)
        self.frame_mode = frame_mode

        present = []
        for row in self.rows:
            label = str(row['label_text']).strip().lower()
            if label not in present:
                present.append(label)

        if classes is None:
            classes = [c for c in DEFAULT_DRIVER_EMOTION_CLASSES if c in present]
            for c in present:
                if c not in classes:
                    classes.append(c)

        self.classes = list(classes)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.targets = [self.class_to_idx[str(row['label_text']).strip().lower()] for row in self.rows]

        sample_img = self._load_image_by_row(self.rows[0]) if len(self.rows) > 0 else None
        self.input_size = sample_img.size[0] if sample_img is not None else 224
        self.num_channels = 3

    def _list_frame_files(self, frame_dir):
        if not os.path.isdir(frame_dir):
            raise FileNotFoundError(f'frame_dir not found: {frame_dir}')

        files = [
            os.path.join(frame_dir, name)
            for name in sorted(os.listdir(frame_dir))
            if name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))
        ]

        if len(files) == 0:
            raise FileNotFoundError(f'no frame images found under: {frame_dir}')

        return files

    def _pick_frame_path(self, frame_dir):
        files = self._list_frame_files(frame_dir)

        if self.frame_mode == 'first':
            idx = 0
        elif self.frame_mode == 'last':
            idx = len(files) - 1
        else:
            idx = len(files) // 2

        return files[idx]

    def _load_image_by_row(self, row):
        frame_path = self._pick_frame_path(row['frame_dir'])
        return Image.open(frame_path).convert('RGB')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = self._load_image_by_row(row)
        label = self.class_to_idx[str(row['label_text']).strip().lower()]
        return image, label


def _parse_driver_emotion_classes(args, rows):
    raw = getattr(args, 'emotion_labels', None)

    if raw is None:
        configured = list(DEFAULT_DRIVER_EMOTION_CLASSES)
    else:
        configured = [x.strip().lower() for x in str(raw).split(',') if x.strip()]
        if len(configured) == 0:
            configured = list(DEFAULT_DRIVER_EMOTION_CLASSES)

    present = []
    for row in rows:
        label = str(row['label_text']).strip().lower()
        if label not in present:
            present.append(label)

    classes = [c for c in configured if c in present]
    for c in present:
        if c not in classes:
            classes.append(c)

    return classes


def _load_driver_emotion_rows(args):
    metadata_csv = getattr(args, 'emotion_metadata_csv', None)
    if metadata_csv is None or str(metadata_csv).strip() == '':
        metadata_csv = os.path.join(args.emotion_data_root, 'metadata.csv')

    if not os.path.isfile(metadata_csv):
        raise FileNotFoundError(
            f'DRIVER_EMOTION metadata.csv not found: {metadata_csv}\n'
            f'For PPB-Emo processed data, pass --emotion_metadata_csv or put metadata.csv under --emotion_data_root.'
        )

    with open(metadata_csv, 'r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = reader.fieldnames or []

    required = ['sample_id', 'participant_id', 'label_text', 'frame_dir']
    missing = [c for c in required if c not in fields]
    if missing:
        raise ValueError(
            f'DRIVER_EMOTION metadata is missing columns: {missing}. Existing columns: {fields}'
        )

    valid_rows = []
    for row in rows:
        frame_dir = row['frame_dir']
        label_text = str(row['label_text']).strip().lower()
        participant_id = str(row['participant_id']).strip()

        if participant_id == '' or label_text == '' or not os.path.isdir(frame_dir):
            continue

        new_row = dict(row)
        new_row['label_text'] = label_text
        new_row['participant_id'] = participant_id
        valid_rows.append(new_row)

    if len(valid_rows) == 0:
        raise ValueError(f'No valid PPB-Emo rows found in metadata: {metadata_csv}')

    return valid_rows, metadata_csv


def _stratified_split_indices(rows, indices, test_ratio=0.2, seed=1):
    rng = random.Random(seed)
    by_label = {}

    for idx in indices:
        label = rows[idx]['label_text']
        by_label.setdefault(label, []).append(idx)

    train_idx, test_idx = [], []

    for label, label_indices in by_label.items():
        label_indices = list(label_indices)
        rng.shuffle(label_indices)

        if len(label_indices) == 1:
            train_idx.extend(label_indices)
            continue

        test_num = max(1, int(round(len(label_indices) * float(test_ratio))))
        test_num = min(test_num, len(label_indices) - 1)

        test_idx.extend(label_indices[:test_num])
        train_idx.extend(label_indices[test_num:])

    train_idx = sorted(train_idx)
    test_idx = sorted(test_idx)
    return train_idx, test_idx


def _build_driver_emotion_client_indices(rows, args):
    participant_to_indices = {}
    for idx, row in enumerate(rows):
        participant_to_indices.setdefault(row['participant_id'], []).append(idx)

    participants = sorted(participant_to_indices.keys())

    if args.n_clients > len(participants):
        raise ValueError(
            f'n_clients={args.n_clients} is larger than available participants={len(participants)} in PPB-Emo.'
        )

    rng = random.Random(args.seed)
    rng.shuffle(participants)

    client_participants = [[] for _ in range(args.n_clients)]
    for i, pid in enumerate(participants):
        client_participants[i % args.n_clients].append(pid)

    client_train_idx = []
    client_test_idx = []
    test_ratio = float(getattr(args, 'emotion_test_ratio', 0.2))

    for client_id, part_list in enumerate(client_participants):
        indices = []
        for pid in part_list:
            indices.extend(participant_to_indices[pid])

        indices = sorted(indices)
        train_idx, test_idx = _stratified_split_indices(
            rows,
            indices,
            test_ratio=test_ratio,
            seed=args.seed + client_id
        )

        if len(train_idx) == 0 and len(test_idx) > 0:
            train_idx.append(test_idx.pop())

        if len(test_idx) == 0 and len(train_idx) > 1:
            test_idx.append(train_idx.pop())

        client_train_idx.append(sorted(train_idx))
        client_test_idx.append(sorted(test_idx))

    return client_train_idx, client_test_idx


def _build_driver_emotion_dataset_info(dataset):
    return {
        'classes': list(dataset.classes),
        'num_classes': len(dataset.classes),
        'input_size': int(dataset.input_size),
        'num_channels': int(dataset.num_channels),
    }


def _load_json_records(json_file):
    if not os.path.isfile(json_file):
        raise FileNotFoundError(f'JSON dataset file not found: {json_file}')

    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if isinstance(data, dict):
        for key in ('data', 'items', 'samples', 'annotations'):
            if isinstance(data.get(key), list):
                data = data[key]
                break

    if not isinstance(data, list):
        raise ValueError(f'JSON dataset file must contain a list of samples: {json_file}')

    records = [x for x in data if isinstance(x, dict)]
    if len(records) == 0:
        raise ValueError(f'JSON dataset file contains no valid dict samples: {json_file}')
    return records


def _json_vlm_split_records(args):
    dataset_name = str(args.dataset)
    json_root = str(getattr(args, 'json_data_root', '') or '').strip()
    if json_root == '':
        raise ValueError(f'{dataset_name} requires --json_data_root')

    if dataset_name == 'MIVS':
        split_files = {
            'train': 'train.json',
            'valid': 'valid.json',
            'test': 'test.json',
        }
    elif dataset_name == 'NUSCENES_QA':
        split_files = {
            'train': 'train.json',
            'test': 'val.json',
        }
    else:
        raise ValueError(f'Unsupported JSON VLM dataset: {dataset_name}')

    return {
        split: _load_json_records(os.path.join(json_root, name))
        for split, name in split_files.items()
    }


def _json_vlm_label_vocab(split_records, args):
    label_field = str(getattr(args, 'json_label_field', 'output') or 'output')

    if (
        str(getattr(args, 'dataset', '')).strip().upper() == 'MIVS'
        and str(getattr(args, 'vlm_task_mode', 'classification')).strip().lower() == 'multilabel'
        and label_field == 'category'
    ):
        classes = ['车载控制', '车载控制_multi', '地图', '音乐', '天气', '打电话']
        return classes, {label: idx for idx, label in enumerate(classes)}

    classes = []
    for records in split_records.values():
        for row in records:
            label = str(row.get(label_field, '')).strip()
            if label == '':
                raise ValueError(f'JSON sample is missing non-empty label field: {label_field}')
            if label not in classes:
                classes.append(label)
    return classes, {label: idx for idx, label in enumerate(classes)}


def _build_json_vlm_sets(args):
    split_records = _json_vlm_split_records(args)
    classes, class_to_idx = _json_vlm_label_vocab(split_records, args)
    dataset_name = str(args.dataset)
    text_field = str(getattr(args, 'json_text_field', 'input') or 'input')
    label_field = str(getattr(args, 'json_label_field', 'output') or 'output')
    image_root = str(getattr(args, 'image_root', '') or '')

    train_set = JsonVLMDataset(
        split_records['train'],
        dataset_name=dataset_name,
        classes=classes,
        class_to_idx=class_to_idx,
        text_field=text_field,
        label_field=label_field,
        image_root=image_root,
        args=args,
        is_train=True,
    )

    test_records = split_records.get('test') or split_records.get('valid')
    if test_records is None:
        raise ValueError(f'{dataset_name} requires test/valid records for evaluation')

    test_set = JsonVLMDataset(
        test_records,
        dataset_name=dataset_name,
        classes=classes,
        class_to_idx=class_to_idx,
        text_field=text_field,
        label_field=label_field,
        image_root=image_root,
        args=args,
        is_train=False,
    )

    dataset_info = {
        'classes': list(classes),
        'num_classes': len(classes),
        'input_size': 224,
        'num_channels': 3,
    }
    return train_set, test_set, dataset_info


def _json_vlm_partition_indices(targets, args, num_classes, force_iid=False, seed_offset=0):
    if len(targets) == 0:
        return [[] for _ in range(int(args.n_clients))]

    if force_iid or args.split == 'iid' or int(num_classes) <= 1:
        partition = 'iid'
        major_classes_num = 1
        dir_alpha = None
    elif args.split == 'noniid':
        if args.noniid_method == 'pathological':
            partition = 'noniid-#label'
            major_classes_num = max(1, min(int(getattr(args, 'n_shards', 1)), int(num_classes) - 1))
            dir_alpha = None
        elif args.noniid_method == 'dirichlet':
            partition = 'unbalance'
            major_classes_num = 1
            dir_alpha = float(args.alpha)
        else:
            raise ValueError('Please input the correct noniid method, it must be one of:pathological, dirichlet')
    else:
        raise ValueError('Please input the correct split method, it must be one of:iid, noniid')

    part = DynamicLabelPartitioner(
        targets,
        int(args.n_clients),
        int(num_classes),
        partition=partition,
        dir_alpha=dir_alpha,
        major_classes_num=major_classes_num,
        verbose=False,
        seed=int(args.seed) + int(seed_offset),
    )
    return [list(part.client_dict.get(i, [])) for i in range(int(args.n_clients))]



def _json_vlm_balanced_dirichlet_indices(targets, args, num_classes, seed_offset=0):
    """
    Balanced-size Dirichlet label-skew split for JSON VLM datasets.

    This keeps the total number of samples per client approximately equal,
    while preserving Non-IID class distributions across clients.
    """
    import numpy as np

    targets = np.asarray(targets)
    n_clients = int(args.n_clients)
    alpha = float(getattr(args, "alpha", 1.0))
    alpha = max(alpha, 1e-6)

    rng = np.random.default_rng(int(getattr(args, "seed", 42)) + int(seed_offset))

    n_total = len(targets)
    quotas = np.full(n_clients, n_total // n_clients, dtype=int)
    quotas[: n_total % n_clients] += 1
    rng.shuffle(quotas)

    remaining = quotas.copy()
    client_indices = [[] for _ in range(n_clients)]

    class_ids = list(range(int(num_classes)))
    rng.shuffle(class_ids)

    for cls in class_ids:
        idxs = np.where(targets == cls)[0]
        rng.shuffle(idxs)

        props = rng.dirichlet(np.ones(n_clients) * alpha)

        for idx in idxs:
            available = np.where(remaining > 0)[0]
            if len(available) == 0:
                available = np.arange(n_clients)

            probs = props[available].astype(float)
            if probs.sum() <= 0:
                probs = np.ones(len(available), dtype=float) / len(available)
            else:
                probs = probs / probs.sum()

            cid = int(rng.choice(available, p=probs))
            client_indices[cid].append(int(idx))
            remaining[cid] -= 1

    for cid in range(n_clients):
        rng.shuffle(client_indices[cid])

    return client_indices

def _build_json_vlm_client_indices(train_set, test_set, args):
    use_balanced_dirichlet = (
        str(getattr(args, "split", "")).lower() == "noniid"
        and str(getattr(args, "noniid_method", "")).lower() == "dirichlet"
    )

    if use_balanced_dirichlet:
        train_idx = _json_vlm_balanced_dirichlet_indices(
            np.array(train_set.targets),
            args,
            len(train_set.classes),
            seed_offset=0,
        )
        print("[JSON-VLM] using balanced-size Dirichlet label-skew split")
    else:
        train_idx = _json_vlm_partition_indices(
            np.array(train_set.targets),
            args,
            len(train_set.classes),
            seed_offset=0,
        )

    # Evaluation split remains balanced/IID so global test accuracy is comparable.
    test_idx = _json_vlm_partition_indices(
        np.array(test_set.targets),
        args,
        len(test_set.classes),
        seed_offset=997,
        force_iid=True,
    )

    return train_idx, test_idx


def load_dataset(args):
    if args.dataset in JSON_VLM_DATASETS:
        train_set, test_set, dataset_info = _build_json_vlm_sets(args)
        client_train_idx, client_test_idx = _build_json_vlm_client_indices(train_set, test_set, args)

        client_train_sets = [CustomSubset(train_set, idx) for idx in client_train_idx]
        client_test_sets = [CustomSubset(test_set, idx) for idx in client_test_idx]

        train_file = os.path.join(args.data_dir, args.dataset + '_train')
        test_file = os.path.join(args.data_dir, args.dataset + '_test')
        with open(train_file, 'wb') as f:
            f.write(pickle.dumps(client_train_idx))
        with open(test_file, 'wb') as f:
            f.write(pickle.dumps(client_test_idx))
        _save_split_meta(args)

        server_test_idxs = []
        for i in range(len(client_test_idx)):
            server_test_idxs += client_test_sets[i]
        server_test_sets = server_test_idxs
        return client_train_sets, client_test_sets, dataset_info, server_test_sets

    if args.dataset == 'DRIVER_EMOTION':
        rows, metadata_csv = _load_driver_emotion_rows(args)
        classes = _parse_driver_emotion_classes(args, rows)

        full_set = PPBEmoMiddleFrameDataset(
            rows=rows,
            classes=classes,
            frame_mode=getattr(args, 'emotion_frame_mode', 'middle')
        )

        dataset_info = _build_driver_emotion_dataset_info(full_set)
        client_train_idx, client_test_idx = _build_driver_emotion_client_indices(rows, args)

        client_train_sets = [CustomSubset(full_set, idx) for idx in client_train_idx]
        client_test_sets = [CustomSubset(full_set, idx) for idx in client_test_idx]

        train_file = os.path.join(args.data_dir, args.dataset + '_train')
        test_file = os.path.join(args.data_dir, args.dataset + '_test')

        with open(train_file, 'wb') as f:
            f.write(pickle.dumps(client_train_idx))
        with open(test_file, 'wb') as f:
            f.write(pickle.dumps(client_test_idx))
        _save_split_meta(args)

        server_test_idxs = []
        for i in range(len(client_test_idx)):
            server_test_idxs += client_test_sets[i]
        server_test_sets = server_test_idxs

        return client_train_sets, client_test_sets, dataset_info, server_test_sets

    # dataset load
    if args.dataset == 'MNIST_VLM':
        base_train = datasets.MNIST(root='./data', download=True, train=True)
        base_test = datasets.MNIST(root='./data', download=True, train=False)
        train_set = MNISTVLMWrapper(base_train)
        test_set = MNISTVLMWrapper(base_test)
    elif args.dataset == 'MNIST':
        transform = transforms.Compose([ToTensor()])
        train_set = datasets.MNIST(root='./data', download=True, transform=transform, train=True)
        test_set = datasets.MNIST(root='./data', download=True, transform=transform, train=False)
    elif args.dataset == 'FashionMNIST':
        transform = transforms.Compose([ToTensor()])
        train_set = datasets.FashionMNIST(root='./data', download=True, transform=transform, train=True)
        test_set = datasets.FashionMNIST(root='./data', download=True, transform=transform, train=False)
    elif args.dataset == 'CIFAR10':
        transform = transforms.Compose([ToTensor()])
        train_set = datasets.CIFAR10(root='./data', download=True, transform=transform, train=True)
        test_set = datasets.CIFAR10(root='./data', download=True, transform=transform, train=False)
    elif args.dataset == "CIFAR100":
        transform = transforms.Compose([ToTensor()])
        train_set = datasets.CIFAR100(root="./data", download=True, transform=transform, train=True)
        test_set = datasets.CIFAR100(root="./data", download=True, transform=transform, train=False)
    else:
        raise ValueError("Please input the correct dataset name, it must be one of:"
                         "MNIST, MNIST_VLM, FashionMNST, CIFAR10, CIFAR100, DRIVER_EMOTION")

    # data info
    dataset_info = {}
    dataset_info["classes"] = train_set.classes
    dataset_info["num_classes"] = len(train_set.classes)
    dataset_info["input_size"] = train_set.data[0].shape[0]

    if len(train_set.data[0].shape) == 2:
        dataset_info["num_channels"] = 1
    else:
        dataset_info["num_channels"] = train_set.data[0].shape[-1]

    client_train_idx, client_test_idx = [], []

    # labels for train/test dataset
    train_labels = np.array(train_set.targets)
    test_labels = np.array(test_set.targets)

    # data split method
    if args.split == 'noniid':
        if args.noniid_method == 'pathological':
            if args.dataset in ("MNIST", "MNIST_VLM"):
                train_part = MNISTPartitioner(train_labels,
                                              args.n_clients,
                                              partition="noniid-#label",
                                              major_classes_num=args.n_shards,
                                              seed=args.seed)
                test_part = MNISTPartitioner(test_labels,
                                             args.n_clients,
                                             partition="iid",
                                             seed=args.seed)
            elif args.dataset == "FashionMNIST":
                train_part = FMNISTPartitioner(train_labels,
                                               args.n_clients,
                                               partition="noniid-#label",
                                               major_classes_num=args.n_shards,
                                               seed=args.seed)
                test_part = FMNISTPartitioner(test_labels,
                                              args.n_clients,
                                              partition="iid",
                                              seed=args.seed)
            elif args.dataset == 'CIFAR10':
                train_part = CIFAR10Partitioner(train_labels,
                                                args.n_clients,
                                                balance=None,
                                                partition="shards",
                                                num_shards=args.n_shards,
                                                seed=args.seed)
                test_part = CIFAR10Partitioner(test_labels,
                                               args.n_clients,
                                               balance=True,
                                               partition="iid",
                                               seed=args.seed)
            elif args.dataset == 'CIFAR100':
                train_part = CIFAR100Partitioner(train_labels,
                                                 args.n_clients,
                                                 balance=None,
                                                 partition="shards",
                                                 num_shards=args.n_shards,
                                                 seed=args.seed)
                test_part = CIFAR100Partitioner(test_labels,
                                                args.n_clients,
                                                balance=True,
                                                partition="iid",
                                                seed=args.seed)
            else:
                raise ValueError("Please input the correct dataset name, it must be one of:"
                                 "MNIST, MNIST_VLM, FashionMNIST, CIFAR10, CIFAR100")

        elif args.noniid_method == 'dirichlet':
            if args.dataset in ("MNIST", "MNIST_VLM"):
                train_part = MNISTPartitioner(train_labels,
                                              args.n_clients,
                                              partition="unbalance",
                                              dir_alpha=args.alpha,
                                              seed=args.seed)
                test_part = MNISTPartitioner(test_labels,
                                             args.n_clients,
                                             partition="iid",
                                             seed=args.seed)
            elif args.dataset == "FashionMNIST":
                train_part = FMNISTPartitioner(train_labels,
                                               args.n_clients,
                                               partition="unbalance",
                                               dir_alpha=args.alpha,
                                               seed=args.seed)
                test_part = FMNISTPartitioner(test_labels,
                                              args.n_clients,
                                              partition="iid",
                                              seed=args.seed)
            elif args.dataset == 'CIFAR10':
                train_part = CIFAR10Partitioner(train_labels,
                                                args.n_clients,
                                                balance=False,
                                                partition="dirichlet",
                                                unbalance_sgm=args.sgm,
                                                dir_alpha=args.alpha,
                                                seed=args.seed)
                test_part = CIFAR10Partitioner(test_labels,
                                               args.n_clients,
                                               balance=True,
                                               partition="iid",
                                               unbalance_sgm=args.sgm,
                                               seed=args.seed)
            elif args.dataset == 'CIFAR100':
                train_part = CIFAR100Partitioner(train_labels,
                                                 args.n_clients,
                                                 balance=False,
                                                 unbalance_sgm=args.sgm,
                                                 partition="dirichlet",
                                                 dir_alpha=args.alpha,
                                                 seed=args.seed)
                test_part = CIFAR100Partitioner(test_labels,
                                                args.n_clients,
                                                balance=True,
                                                partition="iid",
                                                seed=args.seed)
            else:
                raise ValueError("Please input the correct dataset name, it must be one of:"
                                 "MNIST, MNIST_VLM, FashionMNIST, CIFAR10")
        else:
            raise ValueError("Please input the correct noniid method, it must be one of:"
                             "pathological, dirichlet")

    elif args.split == 'iid':
        if args.dataset in ("MNIST", "MNIST_VLM"):
            train_part = MNISTPartitioner(train_labels,
                                          args.n_clients,
                                          partition="iid",
                                          seed=args.seed)
            test_part = MNISTPartitioner(test_labels,
                                         args.n_clients,
                                         partition="iid",
                                         seed=args.seed)
        elif args.dataset == "FashionMNIST":
            train_part = FMNISTPartitioner(train_labels,
                                           args.n_clients,
                                           partition="iid",
                                           seed=args.seed)
            test_part = FMNISTPartitioner(test_labels,
                                          args.n_clients,
                                          partition="iid",
                                          seed=args.seed)
        elif args.dataset == 'CIFAR10':
            train_part = CIFAR10Partitioner(train_labels,
                                            args.n_clients,
                                            balance=True,
                                            partition="iid",
                                            seed=args.seed)
            test_part = CIFAR10Partitioner(test_labels,
                                           args.n_clients,
                                           balance=True,
                                           partition="iid",
                                           seed=args.seed)
        elif args.dataset == 'CIFAR100':
            train_part = CIFAR100Partitioner(train_labels,
                                             args.n_clients,
                                             balance=True,
                                             partition="iid",
                                             seed=args.seed)
            test_part = CIFAR100Partitioner(test_labels,
                                            args.n_clients,
                                            balance=True,
                                            partition="iid",
                                            seed=args.seed)
        else:
            raise ValueError("Please input the correct dataset name, it must be one of:"
                             "MNIST, MNIST_VLM, FashionMNIST, CIFAR10, CIFAR100")
    else:
        raise ValueError("Please input the correct split method, it must be one of:"
                         "iid, noniid")

    # index to value
    for value in train_part.client_dict.values():
        client_train_idx.append(value)
    for value in test_part.client_dict.values():
        client_test_idx.append(value)

    # subset of the original train/test dataset for each client
    client_train_sets = [CustomSubset(train_set, idx) for idx in client_train_idx]
    client_test_sets = [CustomSubset(test_set, idx) for idx in client_test_idx]

    # save the load_data results
    train_file = os.path.join(args.data_dir, args.dataset + '_train')
    test_file = os.path.join(args.data_dir, args.dataset + '_test')
    with open(train_file, "wb") as f:
        train_bytes = pickle.dumps(client_train_idx)
        f.write(train_bytes)
    with open(test_file, "wb") as f:
        test_bytes = pickle.dumps(client_test_idx)
        f.write(test_bytes)
    _save_split_meta(args)

    # server dataset for fedavg
    server_test_idxs = []
    for i in range(len(client_test_idx)):
        server_test_idxs += client_test_sets[i]
    server_test_sets = server_test_idxs
    return client_train_sets, client_test_sets, dataset_info, server_test_sets


def load_exist(args):
    '''
    load existing dataset for clients
    '''
    if args.dataset in JSON_VLM_DATASETS:
        train_set, test_set, dataset_info = _build_json_vlm_sets(args)

        train_file = os.path.join(args.data_dir, args.dataset + '_train')
        test_file = os.path.join(args.data_dir, args.dataset + '_test')

        with open(train_file, 'rb') as f:
            client_train_idx = pickle.loads(f.read())
        with open(test_file, 'rb') as f:
            client_test_idx = pickle.loads(f.read())

        client_train_sets = [CustomSubset(train_set, idx) for idx in client_train_idx]
        client_test_sets = [CustomSubset(test_set, idx) for idx in client_test_idx]

        server_test_idxs = []
        for i in range(len(client_test_idx)):
            server_test_idxs += client_test_sets[i]
        server_test_sets = server_test_idxs

        return client_train_sets, client_test_sets, dataset_info, server_test_sets

    if args.dataset == 'DRIVER_EMOTION':
        rows, metadata_csv = _load_driver_emotion_rows(args)
        classes = _parse_driver_emotion_classes(args, rows)

        full_set = PPBEmoMiddleFrameDataset(
            rows=rows,
            classes=classes,
            frame_mode=getattr(args, 'emotion_frame_mode', 'middle')
        )

        dataset_info = _build_driver_emotion_dataset_info(full_set)

        train_file = os.path.join(args.data_dir, args.dataset + '_train')
        test_file = os.path.join(args.data_dir, args.dataset + '_test')

        with open(train_file, 'rb') as f:
            client_train_idx = pickle.loads(f.read())
        with open(test_file, 'rb') as f:
            client_test_idx = pickle.loads(f.read())

        client_train_sets = [CustomSubset(full_set, idx) for idx in client_train_idx]
        client_test_sets = [CustomSubset(full_set, idx) for idx in client_test_idx]

        server_test_idxs = []
        for i in range(len(client_test_idx)):
            server_test_idxs += client_test_sets[i]
        server_test_sets = server_test_idxs

        return client_train_sets, client_test_sets, dataset_info, server_test_sets

    if args.dataset == 'MNIST_VLM':
        base_train = datasets.MNIST(root="./data", download=True, train=True)
        base_test = datasets.MNIST(root="./data", download=True, train=False)
        train_set = MNISTVLMWrapper(base_train)
        test_set = MNISTVLMWrapper(base_test)
    elif args.dataset == 'MNIST':
        transform = transforms.Compose([ToTensor()])
        train_set = datasets.MNIST(root="./data", download=True, transform=transform, train=True)
        test_set = datasets.MNIST(root="./data", download=True, transform=transform, train=False)
    elif args.dataset == 'FashionMNIST':
        transform = transforms.Compose([ToTensor()])
        train_set = datasets.FashionMNIST(root="./data", download=True, transform=transform, train=True)
        test_set = datasets.FashionMNIST(root="./data", download=True, transform=transform, train=False)
    elif args.dataset == 'CIFAR10':
        transform = transforms.Compose([ToTensor()])
        train_set = datasets.CIFAR10(root="./data", download=True, transform=transform, train=True)
        test_set = datasets.CIFAR10(root="./data", download=True, transform=transform, train=False)
    elif args.dataset == "CIFAR100":
        transform = transforms.Compose([ToTensor()])
        train_set = datasets.CIFAR100(root="./data", download=True, transform=transform, train=True)
        test_set = datasets.CIFAR100(root="./data", download=True, transform=transform, train=False)
    else:
        raise ValueError("Please input the correct dataset name, it must be one of:"
                         "MNIST, MNIST_VLM, FashionMNST, CIFAR10, DRIVER_EMOTION")

    # data info
    dataset_info = {}
    dataset_info["classes"] = train_set.classes
    dataset_info["num_classes"] = len(train_set.classes)
    dataset_info["input_size"] = train_set.data[0].shape[0]

    if len(train_set.data[0].shape) == 2:
        dataset_info["num_channels"] = 1
    else:
        dataset_info["num_channels"] = train_set.data[0].shape[-1]

    # read dataset
    train_file = os.path.join(args.data_dir, args.dataset + '_train')
    test_file = os.path.join(args.data_dir, args.dataset + '_test')
    with open(train_file, "rb") as f:
        train_bytes = f.read()
        client_train_idx = pickle.loads(train_bytes)
    with open(test_file, "rb") as f:
        test_bytes = f.read()
        client_test_idx = pickle.loads(test_bytes)

    # subset of the original train/test dataset for each client
    client_train_sets = [CustomSubset(train_set, idx) for idx in client_train_idx]
    client_test_sets = [CustomSubset(test_set, idx) for idx in client_test_idx]

    # server dataset for fedavg
    server_test_idxs = []
    for i in range(len(client_test_idx)):
        server_test_idxs += client_test_sets[i]
    server_test_sets = server_test_idxs

    return client_train_sets, client_test_sets, dataset_info, server_test_sets

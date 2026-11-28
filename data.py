"""FoodLens 数据管道：494 类归一化、防重复图跨集泄漏切分、WordPiece 词表、EXIF 纠偏与右填充打包。"""

import hashlib
import io
import json
import math
import os
import random
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from config import Config

SPLIT_NAMES = ("train", "val", "test")

INTERPOLATIONS = {
    "nearest": InterpolationMode.NEAREST,
    "bilinear": InterpolationMode.BILINEAR,
    "bicubic": InterpolationMode.BICUBIC,
    "lanczos": InterpolationMode.LANCZOS,
}


def normalize_category(cat):
    """去首尾空白并转小写，用于统一菜品类别名称。"""
    return cat.strip().lower()


class CaptionRecords:
    def __init__(self, raw_cats, captions, images=None):
        self.raw_cats = list(raw_cats)
        self.captions = list(captions)
        self.cats = [normalize_category(cat) for cat in self.raw_cats]
        if len(self.raw_cats) != len(self.captions):
            raise ValueError("cats and captions must have the same length")
        if images is not None and len(images) != len(self.captions):
            raise ValueError("images must align one-to-one with captions")
        self.images = images

    def __len__(self):
        return len(self.captions)

    @property
    def classes(self):
        return sorted(set(self.cats))

    def with_images(self, images):
        return CaptionRecords(self.raw_cats, self.captions, images)

    @classmethod
    def from_annotation_json(cls, path, images=None):
        with open(path, "r", encoding="utf-8") as handle:
            rows = json.load(handle)
        return cls([row["cat"] for row in rows], [row["caption"] for row in rows], images)

    @classmethod
    def from_hf(cls, split, config=None, cache_dir=None):
        import datasets

        config = config or Config()
        dataset = datasets.load_dataset(config.hf_dataset_name, split=split, cache_dir=cache_dir)
        dataset = dataset.cast_column(config.hf_image_key, datasets.Image(decode=False))
        return cls(
            list(dataset[config.hf_cat_key]),
            list(dataset[config.hf_caption_key]),
            HFImageColumn(dataset, config.hf_image_key),
        )


class HFImageColumn:
    def __init__(self, dataset, image_key):
        self.dataset = dataset
        self.image_key = image_key

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[int(index)][self.image_key]


def find_annotation_mismatches(records, reference):
    if len(records) != len(reference):
        raise ValueError(f"record count differs: {len(records)} vs {len(reference)}")
    return [
        index
        for index in range(len(records))
        if records.raw_cats[index] != reference.raw_cats[index]
        or records.captions[index] != reference.captions[index]
    ]


def describe_image_source(source):
    if isinstance(source, Image.Image):
        return "<memory-image>"
    if isinstance(source, dict):
        return str(source.get("path") or "<memory-bytes>")
    if isinstance(source, (bytes, bytearray)):
        return "<memory-bytes>"
    return os.fspath(source)


def _read_image_bytes(source):
    if isinstance(source, dict):
        if source.get("bytes") is not None:
            return bytes(source["bytes"])
        source = source["path"]
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    with open(os.fspath(source), "rb") as handle:
        return handle.read()


def load_image(source):
    """解码图片并执行 EXIF 旋转纠偏与强制 RGB 三通道转换（兼容灰度/RGBA/CMYK/调色板图）。"""
    if isinstance(source, Image.Image):
        image = source
    else:
        image = Image.open(io.BytesIO(_read_image_bytes(source)))
    image.load()
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def image_content_hash(source):
    digest = hashlib.sha256()
    if isinstance(source, Image.Image):
        digest.update(f"{source.mode}:{source.size[0]}x{source.size[1]}:".encode("utf-8"))
        digest.update(source.tobytes())
    else:
        digest.update(_read_image_bytes(source))
    return digest.hexdigest()


def log_bad_image(log_path, index, source, error):
    if log_path is None:
        return
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    message = " ".join(str(error).split())
    line = f"{index}\t{describe_image_source(source)}\t{type(error).__name__}: {message}\n"
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(line)


def scan_images(records, bad_images_log_path=None):
    if records.images is None:
        raise ValueError("records carry no images to scan")
    hashes = []
    bad_indices = []
    for index in range(len(records)):
        source = records.images[index]
        try:
            digest = image_content_hash(source)
            load_image(source)
        except Exception as error:
            log_bad_image(bad_images_log_path, index, source, error)
            hashes.append(None)
            bad_indices.append(index)
            continue
        hashes.append(digest)
    return hashes, bad_indices


def val_count_for_class(count, val_ratio):
    if count < 2:
        raise ValueError("a class needs at least 2 records to keep 1 train and 1 val")
    return min(max(1, int(math.floor(count * val_ratio + 0.5))), count - 1)


def find_test_leaked_indices(train_hashes, test_hashes):
    test_set = {digest for digest in test_hashes if digest is not None}
    return [index for index, digest in enumerate(train_hashes) if digest is not None and digest in test_set]


def split_records(
    cats,
    val_ratio=0.1,
    split_seed=2026,
    image_hashes=None,
    bad_indices=(),
    test_leaked_indices=(),
):
    bad = sorted({int(index) for index in bad_indices})
    leaked = sorted({int(index) for index in test_leaked_indices})
    excluded_set = set(bad) | set(leaked)
    groups = {}
    if image_hashes is not None:
        if len(image_hashes) != len(cats):
            raise ValueError("image_hashes must align one-to-one with cats")
        for index, digest in enumerate(image_hashes):
            if digest is not None and index not in excluded_set:
                groups.setdefault(digest, []).append(index)
    duplicates = sorted(
        ({"sha256": digest, "indices": members} for digest, members in groups.items() if len(members) > 1),
        key=lambda group: group["indices"],
    )
    pinned = {index for group in duplicates for index in group["indices"]}
    by_class = {}
    for index, cat in enumerate(cats):
        if index not in excluded_set:
            by_class.setdefault(cat, []).append(index)
    rng = random.Random(split_seed)
    train_indices = []
    val_indices = []
    shortfall = {}
    for cat in sorted(by_class):
        members = by_class[cat]
        target = val_count_for_class(len(members), val_ratio)
        candidates = [index for index in members if index not in pinned]
        rng.shuffle(candidates)
        chosen = set(candidates[:target])
        if not chosen:
            raise ValueError(f"class {cat!r} has no duplicate-free record left for validation")
        if len(chosen) < target:
            shortfall[cat] = target - len(chosen)
        val_indices.extend(index for index in members if index in chosen)
        train_indices.extend(index for index in members if index not in chosen)
    return {
        "split_seed": split_seed,
        "val_ratio": val_ratio,
        "num_records": len(cats),
        "num_classes": len(by_class),
        "train_indices": sorted(train_indices),
        "val_indices": sorted(val_indices),
        "bad_indices": bad,
        "test_leaked_indices": leaked,
        "dedup": {
            "algorithm": "sha256",
            "checked": image_hashes is not None,
            "policy": "duplicate_groups_pinned_to_train",
            "test_leak_policy": "exclude_from_train_and_val_keep_official_test",
            "num_test_leaked": len(leaked),
            "num_duplicate_groups": len(duplicates),
            "num_duplicate_records": len(pinned),
            "duplicate_groups": duplicates,
            "val_shortfall": shortfall,
        },
    }


def validate_split(split, expected_num_records=None):
    for key in ("split_seed", "num_classes", "num_records", "train_indices", "val_indices", "dedup"):
        if key not in split:
            raise ValueError(f"split is missing field {key!r}")
    train = set(split["train_indices"])
    val = set(split["val_indices"])
    if train & val:
        raise ValueError("train and val indices overlap")
    if len(train) != len(split["train_indices"]) or len(val) != len(split["val_indices"]):
        raise ValueError("split indices contain repeats")
    leaked = set(split.get("test_leaked_indices", ()))
    if leaked & (train | val):
        raise ValueError("test-leaked indices appear in train or val")
    if expected_num_records is not None and split["num_records"] != expected_num_records:
        raise ValueError(f"split was made for {split['num_records']} records, got {expected_num_records}")
    for group in split["dedup"].get("duplicate_groups", []):
        members = set(group["indices"])
        if members & train and members & val:
            raise ValueError("a duplicate image group crosses train and val")
    return split


def save_split(split, path):
    validate_split(split)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(split, handle, ensure_ascii=False, sort_keys=True)
    return path


def load_split(path, expected_num_records=None):
    with open(path, "r", encoding="utf-8") as handle:
        split = json.load(handle)
    return validate_split(split, expected_num_records)


def load_or_create_split(records, config=None, image_hashes=None, bad_indices=(), test_leaked_indices=()):
    config = config or Config()
    if Path(config.split_path).exists():
        return load_split(config.split_path, len(records))
    split = split_records(
        records.cats,
        config.val_ratio,
        config.split_seed,
        image_hashes,
        bad_indices,
        test_leaked_indices,
    )
    save_split(split, config.split_path)
    return split


def clean_caption(text, word_pattern="[a-z0-9]+"):
    return " ".join(re.findall(word_pattern, text.lower()))


class CaptionTokenizer:
    def __init__(self, tokenizer, config=None):
        config = config or Config()
        self.tokenizer = tokenizer
        self.pad_id = config.pad_id
        self.unk_id = config.unk_id
        self.bos_id = config.bos_id
        self.eos_id = config.eos_id
        expected = dict(zip(config.special_tokens, (self.pad_id, self.unk_id, self.bos_id, self.eos_id)))
        for token, token_id in expected.items():
            if tokenizer.token_to_id(token) != token_id:
                raise ValueError(f"special token {token} must have id {token_id}")

    @classmethod
    def train(cls, captions, config=None):
        config = config or Config()
        prefix = config.continuing_subword_prefix
        tokenizer = Tokenizer(models.WordPiece(unk_token=config.unk_token, continuing_subword_prefix=prefix))
        tokenizer.normalizer = normalizers.Lowercase()
        tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex(config.word_pattern), behavior="removed", invert=True)
        tokenizer.decoder = decoders.WordPiece(prefix=prefix, cleanup=False)
        trainer = trainers.WordPieceTrainer(
            vocab_size=config.vocab_size,
            min_frequency=config.min_frequency,
            special_tokens=list(config.special_tokens),
            continuing_subword_prefix=prefix,
            show_progress=False,
        )
        tokenizer.train_from_iterator(list(captions), trainer=trainer)
        return cls(tokenizer, config)

    @classmethod
    def load(cls, path, config=None):
        return cls(Tokenizer.from_file(os.fspath(path)), config)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(os.fspath(path))
        return path

    @property
    def vocab_size(self):
        return self.tokenizer.get_vocab_size()

    def get_vocab(self):
        return self.tokenizer.get_vocab()

    def tokenize(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).tokens

    def _wrap(self, ids, add_bos, add_eos):
        return ([self.bos_id] if add_bos else []) + list(ids) + ([self.eos_id] if add_eos else [])

    def encode(self, text, add_bos=False, add_eos=False):
        return self._wrap(self.tokenizer.encode(text, add_special_tokens=False).ids, add_bos, add_eos)

    def encode_batch(self, texts, add_bos=False, add_eos=False):
        encodings = self.tokenizer.encode_batch(list(texts), add_special_tokens=False)
        return [self._wrap(encoding.ids, add_bos, add_eos) for encoding in encodings]

    def decode(self, ids, skip_special_tokens=True):
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return self.tokenizer.decode([int(token_id) for token_id in ids], skip_special_tokens=skip_special_tokens)

    def token_lengths(self, texts):
        return [len(ids) for ids in self.encode_batch(texts)]


def train_tokenizer(records, train_indices, config=None):
    return CaptionTokenizer.train([records.captions[index] for index in train_indices], config)


def load_or_train_tokenizer(records, train_indices, config=None):
    config = config or Config()
    if Path(config.tokenizer_path).exists():
        return CaptionTokenizer.load(config.tokenizer_path, config)
    tokenizer = train_tokenizer(records, train_indices, config)
    tokenizer.save(config.tokenizer_path)
    return tokenizer


def filter_long_captions(captions, indices, tokenizer, max_tokens=43):
    indices = list(indices)
    lengths = tokenizer.token_lengths([captions[index] for index in indices])
    kept = [index for index, length in zip(indices, lengths) if length <= max_tokens]
    dropped = [index for index, length in zip(indices, lengths) if length > max_tokens]
    return kept, dropped


def resolve_data_config(config=None, data_config=None):
    config = config or Config()
    resolved = dict(config.data_config)
    for key in ("interpolation", "mean", "std"):
        if data_config is not None and data_config.get(key) is not None:
            resolved[key] = data_config[key]
    resolved["mean"] = tuple(float(value) for value in resolved["mean"])
    resolved["std"] = tuple(float(value) for value in resolved["std"])
    if resolved["interpolation"] not in INTERPOLATIONS:
        raise ValueError(f"unsupported interpolation {resolved['interpolation']!r}")
    return resolved


def build_transform(train, config=None, data_config=None):
    config = config or Config()
    resolved = resolve_data_config(config, data_config)
    size = (config.image_size, config.image_size)
    interpolation = INTERPOLATIONS[resolved["interpolation"]]
    tail = [transforms.ToTensor(), transforms.Normalize(resolved["mean"], resolved["std"])]
    if train:
        head = [
            transforms.RandomResizedCrop(
                size,
                scale=config.train_crop_scale,
                ratio=config.train_crop_ratio,
                interpolation=interpolation,
                antialias=config.antialias,
            ),
            transforms.RandomHorizontalFlip(p=config.hflip_prob),
        ]
    else:
        head = [transforms.Resize(size, interpolation=interpolation, antialias=config.antialias)]
    return transforms.Compose(head + tail)


class FoodCaptionDataset(Dataset):
    def __init__(self, records, tokenizer, split, indices=None, config=None, data_config=None, transform=None):
        if split not in SPLIT_NAMES:
            raise ValueError(f"split must be one of {SPLIT_NAMES}")
        self.config = config or Config()
        self.records = records
        self.tokenizer = tokenizer
        self.split = split
        indices = list(range(len(records))) if indices is None else [int(index) for index in indices]
        self.dropped_indices = []
        if split == "train":
            indices, self.dropped_indices = filter_long_captions(
                records.captions, indices, tokenizer, self.config.max_caption_tokens
            )
        self.indices = indices
        self.token_ids = tokenizer.encode_batch(
            [records.captions[index] for index in indices], add_bos=True, add_eos=True
        )
        self.transform = transform or build_transform(split == "train", self.config, data_config)
        self.bad_images_log_path = self.config.bad_images_log_path

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = self.indices[position]
        if self.records.images is None:
            raise ValueError("records carry no images")
        source = self.records.images[index]
        try:
            image = load_image(source)
        except Exception as error:
            log_bad_image(self.bad_images_log_path, index, source, error)
            return None
        return {
            "image": self.transform(image),
            "token_ids": torch.tensor(self.token_ids[position], dtype=torch.long),
            "index": index,
            "cat": self.records.cats[index],
            "caption": self.records.captions[index],
        }


class CaptionCollator:
    """按批内最长序列执行右填充（pad_id=0），并同步生成布尔有效位置掩码。"""

    def __init__(self, pad_id=0):
        self.pad_id = pad_id

    def __call__(self, samples):
        samples = [sample for sample in samples if sample is not None]
        if not samples:
            return None
        lengths = torch.tensor([sample["token_ids"].numel() for sample in samples], dtype=torch.long)
        token_ids = torch.full((len(samples), int(lengths.max())), self.pad_id, dtype=torch.long)
        for row, sample in enumerate(samples):
            token_ids[row, : lengths[row]] = sample["token_ids"]
        attention_mask = torch.arange(token_ids.size(1)).unsqueeze(0) < lengths.unsqueeze(1)
        return {
            "images": torch.stack([sample["image"] for sample in samples]),
            "token_ids": token_ids,
            "attention_mask": attention_mask,
            "lengths": lengths,
            "indices": torch.tensor([sample["index"] for sample in samples], dtype=torch.long),
            "cats": [sample["cat"] for sample in samples],
            "captions": [sample["caption"] for sample in samples],
        }


def seed_everything(seed=2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def make_generator(seed=2026):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def capture_rng_state(generator=None):
    name, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), int(position), int(has_gauss), float(cached_gaussian)),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if generator is not None:
        state["generator"] = generator.get_state()
    return state


def restore_rng_state(state, generator=None):
    python_state = state["python"]
    random.setstate((python_state[0], tuple(python_state[1]), python_state[2]))
    name, keys, position, has_gauss, cached_gaussian = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), position, has_gauss, cached_gaussian))
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    if generator is not None:
        if "generator" not in state:
            raise ValueError("state holds no generator snapshot")
        generator.set_state(state["generator"])


def build_dataloader(
    dataset,
    config=None,
    batch_size=None,
    seed=None,
    generator=None,
    num_workers=0,
    pin_memory=False,
    persistent_workers=None,
    prefetch_factor=None,
):
    config = config or dataset.config
    train = dataset.split == "train"
    if generator is None:
        generator = make_generator(config.seed if seed is None else seed)
    kwargs = {}
    if num_workers > 0:
        kwargs["persistent_workers"] = True if persistent_workers is None else bool(persistent_workers)
        if prefetch_factor is not None:
            kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(
        dataset,
        batch_size=config.batch_size if batch_size is None else batch_size,
        shuffle=train,
        drop_last=config.train_drop_last if train else False,
        collate_fn=CaptionCollator(config.pad_id),
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        generator=generator,
        pin_memory=pin_memory,
        **kwargs,
    )

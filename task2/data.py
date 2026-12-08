import hashlib
import json
import math
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image

from task2.config import Task2Config

TOP_NUMERIC_KEYS = (
    "total_weight_g",
    "total_calories_kcal",
    "protein_g",
    "fat_g",
    "carbohydrate_g",
)
TOP_JSON_KEYS = ("items",) + TOP_NUMERIC_KEYS
SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>")
PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
OUTLIER_TRAIN_IDS = ("dish_1560974769",)
CROSS_SPLIT_HIGH_SIM_PAIRS = (
    {"split_a": "train", "dish_a": "dish_1558110245", "split_b": "test", "dish_b": "dish_1558110297", "kind": "same_label"},
    {"split_a": "train", "dish_a": "dish_1558641211", "split_b": "test", "dish_b": "dish_1558641200", "kind": "same_label"},
    {"split_a": "train", "dish_a": "dish_1558717886", "split_b": "test", "dish_b": "dish_1558717604", "kind": "same_label"},
    {"split_a": "train", "dish_a": "dish_1559844611", "split_b": "test", "dish_b": "dish_1559844458", "kind": "same_label"},
    {"split_a": "train", "dish_a": "dish_1559844506", "split_b": "test", "dish_b": "dish_1559844490", "kind": "label_conflict"},
    {"split_a": "val", "dish_a": "dish_1564160161", "split_b": "test", "dish_b": "dish_1564160043", "kind": "near_same_label"},
)
HIGH_SIM_IDS_BY_SPLIT = {
    "val": ["dish_1564160161"],
    "test": [
        "dish_1558110297",
        "dish_1558641200",
        "dish_1558717604",
        "dish_1559844458",
        "dish_1559844490",
        "dish_1564160043",
    ],
}


def round1_nonneg(value):
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        val = 0.0
    rounded = round(val, 1)
    return 0.0 if rounded == 0.0 else rounded


def canonicalize_target_dict(target, sort_items=True, dedup_items=False):
    raw_items = target.get("items", [])
    cleaned = []
    seen = set()
    for item in raw_items:
        name = str(item["name"]).strip()
        if not name:
            continue
        if dedup_items:
            if name in seen:
                continue
            seen.add(name)
        cleaned.append({"name": name, "weight_g": round1_nonneg(item["weight_g"])})
    if sort_items:
        cleaned.sort(key=lambda entry: (-entry["weight_g"], entry["name"]))
    out = {"items": cleaned}
    for key in TOP_NUMERIC_KEYS:
        out[key] = round1_nonneg(target[key])
    return out


def serialize_canonical_json(target, sort_items=False, dedup_items=False):
    obj = canonicalize_target_dict(target, sort_items=sort_items, dedup_items=dedup_items)
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def atomic_write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)
    return path


def file_sha256(path, chunk_size=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl_records(data_root, split):
    root = Path(data_root)
    ann_path = root / "annotations" / f"{split}.jsonl"
    if not ann_path.exists():
        raise FileNotFoundError(f"annotation file not found: {ann_path}")
    records = []
    with open(ann_path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("split") != split:
                raise ValueError(f"split mismatch at {ann_path}:{line_no}: {rec.get('split')!r}")
            records.append(rec)
    return records


def detect_border_band(pil_img, min_frac=0.05, black_thresh=5, white_thresh=250, uniform_frac=0.95):
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    h, w, _ = arr.shape
    is_black = arr.max(axis=2) <= black_thresh
    is_white = arr.min(axis=2) >= white_thresh

    def max_edge_run(mask_2d):
        row_ok = mask_2d.mean(axis=1) >= uniform_frac
        col_ok = mask_2d.mean(axis=0) >= uniform_frac

        def leading_run(vec):
            count = 0
            for flag in vec:
                if flag:
                    count += 1
                else:
                    break
            return count

        top = leading_run(row_ok)
        bottom = leading_run(row_ok[::-1])
        left = leading_run(col_ok)
        right = leading_run(col_ok[::-1])
        return max(top / h, bottom / h, left / w, right / w)

    return max(max_edge_run(is_black), max_edge_run(is_white)) >= min_frac


def compute_numeric_stats(records):
    matrix = np.array(
        [[float(rec["target"][k]) for k in TOP_NUMERIC_KEYS] for rec in records],
        dtype=np.float64,
    )
    means = matrix.mean(axis=0)
    stds = matrix.std(axis=0, ddof=0)
    return (
        {k: float(means[i]) for i, k in enumerate(TOP_NUMERIC_KEYS)},
        {k: float(stds[i]) for i, k in enumerate(TOP_NUMERIC_KEYS)},
    )


def build_split_task2(
    data_root,
    output_path="artifacts/split_task2.json",
    excluded_train_ids=OUTLIER_TRAIN_IDS,
    verify_images=True,
):
    root = Path(data_root)
    excluded_set = set(excluded_train_ids)
    split_records = {}
    ann_hashes = {}
    seen_ids = set()

    for split in ("train", "val", "test"):
        ann_path = root / "annotations" / f"{split}.jsonl"
        ann_hashes[split] = file_sha256(ann_path)
        recs = load_jsonl_records(root, split)
        for rec in recs:
            dish_id = rec["dish_id"]
            if dish_id in seen_ids:
                raise ValueError(f"duplicate dish_id across splits: {dish_id}")
            seen_ids.add(dish_id)
            img_path = root / rec["image"]
            if not img_path.exists():
                raise FileNotFoundError(f"missing image: {img_path}")
        split_records[split] = recs

    train_vocab_names = sorted(
        {item["name"].strip() for rec in split_records["train"] for item in rec["target"]["items"]}
    )
    train_vocab_set = set(train_vocab_names)
    active_train = [rec for rec in split_records["train"] if rec["dish_id"] not in excluded_set]
    train_mean_5, train_std_5 = compute_numeric_stats(active_train)
    train_all_mean_5, train_all_std_5 = compute_numeric_stats(split_records["train"])

    slices = {}
    splits_payload = {}
    for split, recs in split_records.items():
        splits_payload[split] = [rec["dish_id"] for rec in recs]
        fish_ids = []
        oov_ids = []
        low_cov_ids = []
        buckets = {"1-3": [], "4-6": [], "7+": []}
        border_ids = []
        for rec in recs:
            did = rec["dish_id"]
            names = [item["name"].strip() for item in rec["target"]["items"]]
            if "fish" in names:
                fish_ids.append(did)
            if any(n not in train_vocab_set for n in names):
                oov_ids.append(did)
            cov = float(rec.get("metadata", {}).get("visible_item_mass_coverage", 1.0))
            if cov < 0.20:
                low_cov_ids.append(did)
            n_items = len(names)
            if n_items <= 3:
                buckets["1-3"].append(did)
            elif n_items <= 6:
                buckets["4-6"].append(did)
            else:
                buckets["7+"].append(did)
            if verify_images:
                with Image.open(root / rec["image"]) as img:
                    img.load()
                    if detect_border_band(img):
                        border_ids.append(did)
        slices[split] = {
            "fish_ids": fish_ids,
            "oov_ids": oov_ids,
            "low_coverage_lt_20pct_ids": low_cov_ids,
            "item_count_buckets": buckets,
            "border_band_ids": border_ids,
            "high_sim_ids": list(HIGH_SIM_IDS_BY_SPLIT.get(split, [])),
        }

    payload = {
        "schema_version": "foodlens-task2-split-v1",
        "source_schema_version": "nutrition5k-student-v1",
        "annotation_sha256": ann_hashes,
        "counts": {
            "train_total": len(split_records["train"]),
            "train_active": len(active_train),
            "val": len(split_records["val"]),
            "test": len(split_records["test"]),
        },
        "train_excluded_outliers": sorted(excluded_set),
        "train_mean_5": train_mean_5,
        "train_std_5": train_std_5,
        "train_all_mean_5": train_all_mean_5,
        "train_all_std_5": train_all_std_5,
        "cross_split_high_sim_pairs": list(CROSS_SPLIT_HIGH_SIM_PAIRS),
        "splits": splits_payload,
        "slices": slices,
    }
    atomic_write_json(output_path, payload)
    return payload


def load_split_task2(path, data_root=None, verify_hashes=True):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if verify_hashes and data_root is not None:
        root = Path(data_root)
        for split, expected_hash in payload.get("annotation_sha256", {}).items():
            ann_path = root / "annotations" / f"{split}.jsonl"
            if ann_path.exists():
                actual = file_sha256(ann_path)
                if actual != expected_hash:
                    raise ValueError(
                        f"annotation hash mismatch for {split}: expected {expected_hash}, got {actual}"
                    )
    return payload


class IngredientVocab:
    def __init__(self, tokens):
        self.tokens = list(tokens)
        if tuple(self.tokens[:4]) != SPECIAL_TOKENS:
            raise ValueError(f"first 4 tokens must be {SPECIAL_TOKENS}, got {self.tokens[:4]}")
        self.token_to_id = {tok: idx for idx, tok in enumerate(self.tokens)}

    @property
    def size(self):
        return len(self.tokens)

    def __len__(self):
        return len(self.tokens)

    @classmethod
    def build_from_records(cls, train_records):
        unique_names = sorted(
            {item["name"].strip() for rec in train_records for item in rec["target"]["items"]}
        )
        return cls(list(SPECIAL_TOKENS) + unique_names)

    def encode_name(self, name):
        return self.token_to_id.get(str(name).strip(), UNK_ID)

    def decode_id(self, token_id):
        idx = int(token_id)
        if idx < 0 or idx >= len(self.tokens):
            return "<unk>"
        return self.tokens[idx]

    def encode_items(self, items, max_items=16):
        ordered = sorted(
            items,
            key=lambda entry: (-float(entry["weight_g"]), str(entry["name"]).strip()),
        )[:max_items]
        ids = [BOS_ID]
        weights = []
        for entry in ordered:
            ids.append(self.encode_name(entry["name"]))
            weights.append(max(0.0, float(entry["weight_g"])))
        ids.append(EOS_ID)
        return ids, weights

    def decode_item_ids(self, ids):
        names = []
        for token_id in ids:
            idx = int(token_id)
            if idx == EOS_ID:
                break
            if idx in (PAD_ID, UNK_ID, BOS_ID):
                continue
            names.append(self.decode_id(idx))
        return names

    def save(self, path):
        payload = {
            "schema_version": "foodlens-task2-vocab-v1",
            "vocab_size": len(self.tokens),
            "special_tokens": list(SPECIAL_TOKENS),
            "tokens": self.tokens,
        }
        atomic_write_json(path, payload)
        return Path(path)

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload["tokens"])


class Seq2SeqJsonTokenizer:
    SPACE_MARK = "▁"

    def __init__(self, tokenizer_obj):
        self.tokenizer = tokenizer_obj

    @property
    def size(self):
        return self.tokenizer.get_vocab_size()

    def __len__(self):
        return self.size

    @classmethod
    def train_from_records(cls, train_records, vocab_size=512):
        from tokenizers import Regex, Tokenizer, models, pre_tokenizers, trainers

        tok = Tokenizer(models.WordPiece(unk_token="<unk>"))
        tok.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Metaspace(replacement=cls.SPACE_MARK, prepend_scheme="never"),
                pre_tokenizers.Split(pattern=Regex(r'[\{\}\[\]:,"]'), behavior="isolated"),
            ]
        )
        trainer = trainers.WordPieceTrainer(
            vocab_size=vocab_size,
            special_tokens=list(SPECIAL_TOKENS),
            continuing_subword_prefix="##",
            min_frequency=1,
        )
        texts = [rec["target_text"] for rec in train_records]
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(tok)

    def encode(self, text, max_len=224):
        ids = self.tokenizer.encode(text).ids
        body = ids[: max_len - 2]
        return [BOS_ID] + body + [EOS_ID]

    def decode(self, ids):
        pieces = []
        for token_id in ids:
            idx = int(token_id)
            if idx == EOS_ID:
                break
            if idx in (PAD_ID, BOS_ID):
                continue
            tok = self.tokenizer.id_to_token(idx)
            if tok is None or tok in SPECIAL_TOKENS:
                continue
            pieces.append(tok[2:] if tok.startswith("##") else tok)
        return "".join(pieces).replace(self.SPACE_MARK, " ")

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(str(path))
        return path

    @classmethod
    def load(cls, path):
        from tokenizers import Tokenizer

        return cls(Tokenizer.from_file(str(path)))


def compute_letterbox_box(width, height, target_size=384):
    scale = min(target_size / float(width), target_size / float(height))
    new_w = int(round(width * scale))
    new_h = int(round(height * scale))
    pad_left = (target_size - new_w) // 2
    pad_top = (target_size - new_h) // 2
    return new_w, new_h, pad_left, pad_top


def letterbox_rgb(pil_img, target_size=384, pad_value=128):
    rgb = pil_img.convert("RGB")
    w, h = rgb.size
    new_w, new_h, pad_left, pad_top = compute_letterbox_box(w, h, target_size)
    resized = rgb.resize((new_w, new_h), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (target_size, target_size), (pad_value, pad_value, pad_value))
    canvas.paste(resized, (pad_left, pad_top))
    return canvas


def letterbox_aux_tensor(aux_tensor, target_size=384, pad_value=0.0, mode="bilinear"):
    import torch
    import torch.nn.functional as F

    if aux_tensor.ndim != 3:
        raise ValueError(f"expected [C, H, W] aux tensor, got {tuple(aux_tensor.shape)}")
    c, h, w = aux_tensor.shape
    new_w, new_h, pad_left, pad_top = compute_letterbox_box(w, h, target_size)
    if (h, w) != (new_h, new_w):
        if mode == "nearest":
            resized = F.interpolate(aux_tensor.unsqueeze(0).float(), size=(new_h, new_w), mode="nearest").squeeze(0)
        else:
            resized = F.interpolate(
                aux_tensor.unsqueeze(0).float(), size=(new_h, new_w), mode=mode, align_corners=False
            ).squeeze(0)
    else:
        resized = aux_tensor.float()
    canvas = torch.full((c, target_size, target_size), float(pad_value), dtype=torch.float32)
    canvas[:, pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized
    return canvas


def _apply_color_jitter_pil(pil_img, brightness, contrast, saturation, hue, rng):
    from PIL import ImageEnhance

    img = pil_img
    ops = [0, 1, 2, 3]
    rng.shuffle(ops)
    for op in ops:
        if op == 0 and brightness > 0:
            factor = rng.uniform(max(0.0, 1.0 - brightness), 1.0 + brightness)
            img = ImageEnhance.Brightness(img).enhance(factor)
        elif op == 1 and contrast > 0:
            factor = rng.uniform(max(0.0, 1.0 - contrast), 1.0 + contrast)
            img = ImageEnhance.Contrast(img).enhance(factor)
        elif op == 2 and saturation > 0:
            factor = rng.uniform(max(0.0, 1.0 - saturation), 1.0 + saturation)
            img = ImageEnhance.Color(img).enhance(factor)
        elif op == 3 and hue > 0:
            delta = rng.uniform(-hue, hue)
            hsv = np.asarray(img.convert("HSV"), dtype=np.uint8).copy()
            hsv[..., 0] = (hsv[..., 0].astype(np.int16) + int(round(delta * 255))) % 256
            img = Image.fromarray(hsv, mode="HSV").convert("RGB")
    return img


class SynchronizedTransform:
    def __init__(self, config, is_train=False):
        self.image_size = config.image_size
        self.pad_rgb = config.letterbox_pad_rgb
        self.pad_aux = config.letterbox_pad_aux
        self.mean = np.array(config.image_mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(config.image_std, dtype=np.float32).reshape(3, 1, 1)
        self.is_train = bool(is_train)
        self.hflip_prob = float(config.hflip_prob)
        self.vflip_prob = float(config.vflip_prob)
        self.color_jitter = tuple(config.color_jitter)

    def __call__(self, pil_img, aux_tensor=None, rng=None):
        import torch

        rand = rng if rng is not None else random
        rgb_lb = letterbox_rgb(pil_img, self.image_size, self.pad_rgb)
        aux_lb = None
        if aux_tensor is not None:
            aux_lb = letterbox_aux_tensor(aux_tensor, self.image_size, self.pad_aux, mode="bilinear")

        if self.is_train:
            if rand.random() < self.hflip_prob:
                rgb_lb = rgb_lb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                if aux_lb is not None:
                    aux_lb = torch.flip(aux_lb, dims=[2])
            if rand.random() < self.vflip_prob:
                rgb_lb = rgb_lb.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                if aux_lb is not None:
                    aux_lb = torch.flip(aux_lb, dims=[1])
            b, c, s, h = self.color_jitter
            if any(x > 0 for x in (b, c, s, h)):
                rgb_lb = _apply_color_jitter_pil(rgb_lb, b, c, s, h, rand)

        arr = np.asarray(rgb_lb, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))
        arr = (arr - self.mean) / self.std
        img_tensor = torch.from_numpy(np.ascontiguousarray(arr))
        return img_tensor, aux_lb


class GeoFeatureStore:
    def __init__(self, feature_dir, use_sam=False, use_da2=False):
        self.feature_dir = Path(feature_dir)
        self.use_sam = bool(use_sam)
        self.use_da2 = bool(use_da2)
        global_path = self.feature_dir / "global_geo.json"
        if not global_path.exists():
            raise FileNotFoundError(f"global_geo.json not found in {self.feature_dir}")
        self.global_geo = json.loads(global_path.read_text(encoding="utf-8"))

    def load_item(self, dish_id):
        import torch

        parts = []
        if self.use_sam:
            sam_path = self.feature_dir / "sam" / f"{dish_id}.npy"
            sam_arr = np.load(sam_path).astype(np.float32) / 255.0
            parts.append(torch.from_numpy(sam_arr))
        if self.use_da2:
            da2_path = self.feature_dir / "da2" / f"{dish_id}.npy"
            da2_arr = np.load(da2_path).astype(np.float32)
            parts.append(torch.from_numpy(da2_arr))
        aux_tensor = torch.cat(parts, dim=0) if parts else None
        raw_vec = list(self.global_geo[dish_id])
        if self.use_sam and not self.use_da2:
            vec = raw_vec[:5] + [0.0] * 5
        elif self.use_da2 and not self.use_sam:
            vec = [0.0] * 5 + raw_vec[5:8] + [0.0, 0.0]
        else:
            vec = raw_vec[:10]
        return aux_tensor, torch.tensor(vec, dtype=torch.float32)


class NutritionTask2Dataset:
    def __init__(
        self,
        records,
        data_root,
        config,
        vocab=None,
        seq2seq_tokenizer=None,
        is_train=False,
        geo_store=None,
    ):
        self.records = list(records)
        self.data_root = Path(data_root)
        self.config = config
        self.vocab = vocab
        self.seq2seq_tokenizer = seq2seq_tokenizer
        self.is_train = bool(is_train)
        self.geo_store = geo_store
        self.transform = SynchronizedTransform(config, is_train=is_train)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import torch

        rec = self.records[index]
        dish_id = rec["dish_id"]
        img_path = self.data_root / rec["image"]
        with Image.open(img_path) as img:
            pil_img = img.convert("RGB")

        aux_raw = None
        global_geo = None
        if self.geo_store is not None:
            aux_raw, global_geo = self.geo_store.load_item(dish_id)

        image_tensor, aux_tensor = self.transform(pil_img, aux_raw)
        global_targets = torch.tensor(
            [float(rec["target"][k]) for k in TOP_NUMERIC_KEYS],
            dtype=torch.float32,
        )

        if self.config.arch == "seq2seq":
            if self.seq2seq_tokenizer is None:
                raise ValueError("seq2seq_tokenizer is required when arch='seq2seq'")
            token_ids = self.seq2seq_tokenizer.encode(rec["target_text"], max_len=self.config.seq2seq_max_len)
            item_weights = []
        else:
            if self.vocab is None:
                raise ValueError("vocab is required when arch='b2'")
            token_ids, item_weights = self.vocab.encode_items(rec["target"]["items"], max_items=self.config.max_items)

        return {
            "dish_id": dish_id,
            "image": image_tensor,
            "aux_map": aux_tensor,
            "global_geo": global_geo,
            "token_ids": torch.tensor(token_ids, dtype=torch.long),
            "item_weights": torch.tensor(item_weights, dtype=torch.float32),
            "global_targets": global_targets,
            "target_text": rec["target_text"],
            "target": rec["target"],
        }


def collate_task2_batch(batch):
    import torch

    bsz = len(batch)
    images = torch.stack([b["image"] for b in batch], dim=0)
    aux_map = None
    if batch[0]["aux_map"] is not None:
        aux_map = torch.stack([b["aux_map"] for b in batch], dim=0)
    global_geo = None
    if batch[0]["global_geo"] is not None:
        global_geo = torch.stack([b["global_geo"] for b in batch], dim=0)

    max_len = max(int(b["token_ids"].numel()) for b in batch)
    token_ids = torch.full((bsz, max_len), PAD_ID, dtype=torch.long)
    dec_in_len = max_len - 1
    item_weight_targets = torch.zeros((bsz, dec_in_len), dtype=torch.float32)
    item_weight_mask = torch.zeros((bsz, dec_in_len), dtype=torch.bool)

    for i, b in enumerate(batch):
        ids = b["token_ids"]
        length = int(ids.numel())
        token_ids[i, :length] = ids
        weights = b["item_weights"]
        k = int(weights.numel())
        if k > 0:
            item_weight_targets[i, 1 : 1 + k] = weights
            item_weight_mask[i, 1 : 1 + k] = True

    global_targets = torch.stack([b["global_targets"] for b in batch], dim=0)
    return {
        "dish_ids": [b["dish_id"] for b in batch],
        "images": images,
        "aux_map": aux_map,
        "global_geo": global_geo,
        "token_ids": token_ids,
        "item_weight_targets": item_weight_targets,
        "item_weight_mask": item_weight_mask,
        "global_targets": global_targets,
        "target_texts": [b["target_text"] for b in batch],
        "targets": [b["target"] for b in batch],
    }


def seed_everything_task2(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def build_task2_datasets(config, split_payload=None, vocab=None, seq2seq_tokenizer=None, include_test=False):
    root = Path(config.data_root)
    if split_payload is None:
        split_path = config.resolve_path(config.split_path)
        split_payload = load_split_task2(split_path, data_root=root, verify_hashes=True)

    train_records = load_jsonl_records(root, "train")
    if config.exclude_outliers:
        excluded = set(split_payload.get("train_excluded_outliers", config.excluded_train_ids))
        train_records = [rec for rec in train_records if rec["dish_id"] not in excluded]
    val_records = load_jsonl_records(root, "val")
    test_records = load_jsonl_records(root, "test") if include_test else None

    geo_store = None
    if config.use_fusion():
        if not config.geo_feature_dir:
            raise ValueError("geo_feature_dir must be set when use_sam or use_da2 is enabled")
        geo_store = GeoFeatureStore(config.geo_feature_dir, use_sam=config.use_sam, use_da2=config.use_da2)

    train_ds = NutritionTask2Dataset(
        train_records,
        root,
        config,
        vocab=vocab,
        seq2seq_tokenizer=seq2seq_tokenizer,
        is_train=True,
        geo_store=geo_store,
    )
    val_ds = NutritionTask2Dataset(
        val_records,
        root,
        config,
        vocab=vocab,
        seq2seq_tokenizer=seq2seq_tokenizer,
        is_train=False,
        geo_store=geo_store,
    )
    test_ds = None
    if include_test and test_records is not None:
        test_ds = NutritionTask2Dataset(
            test_records,
            root,
            config,
            vocab=vocab,
            seq2seq_tokenizer=seq2seq_tokenizer,
            is_train=False,
            geo_store=geo_store,
        )
    return train_ds, val_ds, test_ds


def build_task2_dataloader(dataset, config, is_train=False):
    import torch
    from torch.utils.data import DataLoader

    generator = torch.Generator()
    generator.manual_seed(config.seed)
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=is_train,
        drop_last=is_train,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory and torch.cuda.is_available(),
        collate_fn=collate_task2_batch,
        generator=generator if is_train else None,
        persistent_workers=config.num_workers > 0,
    )

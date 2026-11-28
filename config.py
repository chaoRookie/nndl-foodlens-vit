"""FoodLens 任务一全局配置中心：统一管理数据路径、ViT/Decoder 结构参数、训练超参与解码约束。"""

import argparse
import os
from dataclasses import dataclass, field, fields
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def _default_data_root():
    override = os.environ.get("FOODLENS_DATA_ROOT")
    if override:
        return Path(override)
    return PROJECT_ROOT.parent / "资料" / "food500cap"


def _default_artifacts_dir():
    override = os.environ.get("FOODLENS_ARTIFACTS_DIR")
    if override:
        return Path(override)
    return PROJECT_ROOT / "artifacts"


def _default_output_dir():
    override = os.environ.get("FOODLENS_OUTPUT_DIR")
    if override:
        return Path(override)
    return PROJECT_ROOT / "runs" / "baseline"


def _positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


OPTIMIZER_NAMES = ("adamw", "adam")
PATH_FIELDS = (
    "data_root",
    "artifacts_dir",
    "train_annotation_path",
    "test_annotation_path",
    "split_path",
    "tokenizer_path",
    "bad_images_log_path",
    "output_dir",
)


@dataclass
class Config:
    # 数据集、词表与输出目录路径（默认支持环境变量覆盖，便于跨机复现）
    data_root: Path = field(default_factory=_default_data_root)
    artifacts_dir: Path = field(default_factory=_default_artifacts_dir)
    train_annotation_path: Path = None
    test_annotation_path: Path = None
    split_path: Path = None
    tokenizer_path: Path = None
    bad_images_log_path: Path = None
    hf_dataset_name: str = "advancedcv/Food500Cap"
    hf_image_key: str = "image"
    hf_cat_key: str = "cat"
    hf_caption_key: str = "caption"

    # 分层切分与 WordPiece 词表（仅用训练集构建，防止验证/测试泄漏）
    num_classes: int = 494
    val_ratio: float = 0.1
    split_seed: int = 2026

    vocab_size: int = 1750
    min_frequency: int = 2
    continuing_subword_prefix: str = "##"
    word_pattern: str = "[a-z0-9]+"
    pad_token: str = "<pad>"
    unk_token: str = "<unk>"
    bos_token: str = "<bos>"
    eos_token: str = "<eos>"
    pad_id: int = 0
    unk_id: int = 1
    bos_id: int = 2
    eos_id: int = 3
    max_caption_tokens: int = 43

    # 图像预处理（与 timm ViT-B/16@384 预训练统计完全对齐）
    image_size: int = 384
    interpolation: str = "bicubic"
    antialias: bool = True
    mean: tuple = (0.5, 0.5, 0.5)
    std: tuple = (0.5, 0.5, 0.5)
    train_crop_scale: tuple = (0.8, 1.0)
    train_crop_ratio: tuple = (3 / 4, 4 / 3)
    hflip_prob: float = 0.5
    batch_size: int = 32
    train_drop_last: bool = True
    seed: int = 2026

    # 手写 ViT-B/16 编码器结构（384/16=24 -> 576 个空间图像块，默认去掉 CLS token）
    patch_size: int = 16
    embed_dim: int = 768
    enc_num_layers: int = 12
    enc_num_heads: int = 12
    enc_mlp_ratio: float = 4.0
    enc_layer_norm_eps: float = 1e-6
    keep_cls_token: bool = False
    enc_embed_drop: float = 0.0
    enc_attn_drop: float = 0.0
    enc_proj_drop: float = 0.0
    enc_drop_path: float = 0.0
    enc_model_name: str = "vit_base_patch16_384"

    # 手写 4 层 Pre-Norm Transformer 解码器与权重共享输出头
    dec_num_layers: int = 4
    dec_num_heads: int = 12
    dec_ffn_dim: int = 3072
    dec_pre_norm: bool = True
    dec_dropout: float = 0.1
    dec_layer_norm_eps: float = 1e-5
    tie_weights: bool = True
    out_bias: bool = False

    # 束搜索解码参数（候选按累计对数概率裁剪，结束时按 length^alpha 归一化，禁止生成特殊控制符）
    decode_strategy: str = "beam"
    beam_size: int = 3
    length_penalty_alpha: float = 0.6
    min_len: int = 5
    max_len: int = 50
    no_repeat_ngram_size: int = 0

    # 训练与优化超参（干净 Label Smoothing + AdamW 分组权重衰减 + 阶梯半衰）
    label_smoothing: float = 0.1
    optimizer: str = "adamw"
    weight_decay: float = 0.01
    adam_betas: tuple = (0.9, 0.999)
    adam_eps: float = 1e-8
    enc_lr: float = 3e-5
    dec_lr: float = 3e-5
    epochs: int = 9
    warmup_ratio: float = 0.05
    lr_decay_epochs: tuple = (8, 9)
    lr_decay_factor: float = 0.5
    use_bf16: bool = False
    grad_clip: float = 1.0
    grad_accum_steps: int = 1
    micro_batch_size: int = None
    save_all_epochs: bool = True
    output_dir: Path = None
    probe_val_position: int = 0

    def __post_init__(self):
        self.data_root = Path(self.data_root)
        self.artifacts_dir = Path(self.artifacts_dir)
        for name, default in self._derived_paths().items():
            value = getattr(self, name)
            setattr(self, name, default if value is None else Path(value))
        self.mean = tuple(float(v) for v in self.mean)
        self.std = tuple(float(v) for v in self.std)
        self.train_crop_scale = tuple(float(v) for v in self.train_crop_scale)
        self.train_crop_ratio = tuple(float(v) for v in self.train_crop_ratio)
        self.optimizer = str(self.optimizer).lower()
        if self.optimizer not in OPTIMIZER_NAMES:
            raise ValueError(f"optimizer must be one of {OPTIMIZER_NAMES}, got {self.optimizer!r}")
        self.adam_betas = tuple(float(v) for v in self.adam_betas)
        if len(self.adam_betas) != 2:
            raise ValueError("adam_betas must hold exactly two values")
        self.lr_decay_epochs = tuple(sorted(int(v) for v in self.lr_decay_epochs))
        self.output_dir = _default_output_dir() if self.output_dir is None else Path(self.output_dir)
        self.grad_clip = None if self.grad_clip is None else float(self.grad_clip)
        _positive_int("batch_size", self.batch_size)
        _positive_int("epochs", self.epochs)
        _positive_int("grad_accum_steps", self.grad_accum_steps)
        if self.micro_batch_size is None:
            if self.batch_size % self.grad_accum_steps:
                raise ValueError(
                    f"batch_size {self.batch_size} is not divisible by grad_accum_steps {self.grad_accum_steps}"
                )
        else:
            _positive_int("micro_batch_size", self.micro_batch_size)
            if self.micro_batch_size * self.grad_accum_steps != self.batch_size:
                raise ValueError(
                    f"micro_batch_size {self.micro_batch_size} x grad_accum_steps {self.grad_accum_steps} "
                    f"must equal batch_size {self.batch_size}"
                )

    def _derived_paths(self):
        return {
            "train_annotation_path": self.data_root / "train_captions.json",
            "test_annotation_path": self.data_root / "test_captions.json",
            "split_path": self.artifacts_dir / "split.json",
            "tokenizer_path": self.artifacts_dir / "tokenizer.json",
            "bad_images_log_path": self.artifacts_dir / "bad_images.log",
        }

    @property
    def special_tokens(self):
        return (self.pad_token, self.unk_token, self.bos_token, self.eos_token)

    @property
    def data_config(self):
        return {
            "input_size": (3, self.image_size, self.image_size),
            "interpolation": self.interpolation,
            "mean": self.mean,
            "std": self.std,
            "antialias": self.antialias,
        }

    @property
    def resolved_micro_batch_size(self):
        if self.micro_batch_size is None:
            return self.batch_size // self.grad_accum_steps
        return self.micro_batch_size

    @property
    def probe_enabled(self):
        return self.probe_val_position is not None and self.probe_val_position >= 0

    def to_dict(self):
        values = {}
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, Path):
                value = str(value)
            elif isinstance(value, tuple):
                value = list(value)
            values[item.name] = value
        return values

    @classmethod
    def from_dict(cls, values, base=None, keep_paths=False):
        base = cls() if base is None else base
        known = {item.name for item in fields(cls)}
        changes = {
            name: value
            for name, value in values.items()
            if name in known and (keep_paths or name not in PATH_FIELDS)
        }
        return base.override(**changes)

    def override(self, **changes):
        known = {f.name for f in fields(self)}
        unknown = sorted(set(changes) - known)
        if unknown:
            raise KeyError(f"unknown config fields: {unknown}")
        current = {f.name: getattr(self, f.name) for f in fields(self)}
        for name, default in self._derived_paths().items():
            if name not in changes and current[name] == default:
                current[name] = None
        current.update(changes)
        return Config(**current)


CLI_OFF_WORDS = ("none", "off")
CLI_OFF = object()


def _float_or_off(text):
    return CLI_OFF if text.strip().lower() in CLI_OFF_WORDS else float(text)


def _int_or_off(text):
    return CLI_OFF if text.strip().lower() in CLI_OFF_WORDS else int(text)


CLI_FIELDS = {
    "seed": int,
    "split_seed": int,
    "batch_size": int,
    "data_root": Path,
    "artifacts_dir": Path,
    "train_annotation_path": Path,
    "test_annotation_path": Path,
    "split_path": Path,
    "tokenizer_path": Path,
    "bad_images_log_path": Path,
    "label_smoothing": float,
    "optimizer": str,
    "weight_decay": float,
    "adam_eps": float,
    "enc_lr": float,
    "dec_lr": float,
    "epochs": int,
    "warmup_ratio": float,
    "lr_decay_factor": float,
    "grad_clip": _float_or_off,
    "grad_accum_steps": int,
    "micro_batch_size": int,
    "output_dir": Path,
    "probe_val_position": _int_or_off,
}
CLI_SEQUENCE_FIELDS = {
    "adam_betas": (float, 2),
    "lr_decay_epochs": (int, "*"),
}
CLI_SWITCH_FIELDS = ("use_bf16", "save_all_epochs")


def add_config_arguments(parser):
    for name, kind in CLI_FIELDS.items():
        parser.add_argument("--" + name.replace("_", "-"), dest=name, type=kind, default=None)
    for name, (kind, count) in CLI_SEQUENCE_FIELDS.items():
        parser.add_argument("--" + name.replace("_", "-"), dest=name, type=kind, nargs=count, default=None)
    for name in CLI_SWITCH_FIELDS:
        parser.add_argument(
            "--" + name.replace("_", "-"), dest=name, action=argparse.BooleanOptionalAction, default=None
        )
    return parser


def config_from_args(args, base=None):
    base = Config() if base is None else base
    changes = {}
    for name in (*CLI_FIELDS, *CLI_SEQUENCE_FIELDS, *CLI_SWITCH_FIELDS):
        value = getattr(args, name, None)
        if value is not None:
            changes[name] = None if value is CLI_OFF else value
    return base.override(**changes) if changes else base


def parse_config(argv=None, base=None):
    parser = add_config_arguments(argparse.ArgumentParser())
    args, _ = parser.parse_known_args(argv)
    return config_from_args(args, base)

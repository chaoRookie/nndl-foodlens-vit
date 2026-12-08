import os
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Task2Config:
    data_root: str = os.environ.get(
        "FOODLENS_TASK2_DATA_ROOT",
        "/Users/zumac/神网课设/资料/神网课设作业资料",
    )
    split_path: str = "artifacts/split_task2.json"
    vocab_path: str = "artifacts/vocab_task2.json"
    seq2seq_vocab_path: str = "artifacts/vocab_task2_seq2seq.json"
    geo_feature_dir: str = ""
    output_dir: str = "runs/task2_a0"

    image_size: int = 384
    letterbox_pad_rgb: int = 128
    letterbox_pad_aux: float = 0.0
    image_mean: tuple = (0.5, 0.5, 0.5)
    image_std: tuple = (0.5, 0.5, 0.5)
    hflip_prob: float = 0.5
    vflip_prob: float = 0.2
    color_jitter: tuple = (0.15, 0.15, 0.15, 0.02)

    exclude_outliers: bool = True
    excluded_train_ids: tuple = ("dish_1560974769",)
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True
    seed: int = 42

    max_items: int = 16
    min_items: int = 1
    seq2seq_vocab_size: int = 512
    seq2seq_max_len: int = 224

    arch: str = "b2"
    vit_model_name: str = "vit_base_patch16_384.augreg_in21k_ft_in1k"
    vit_pretrained: bool = True
    task1_checkpoint: str = ""
    patch_size: int = 16
    embed_dim: int = 768
    enc_num_layers: int = 12
    enc_num_heads: int = 12
    enc_mlp_ratio: float = 4.0
    enc_layer_norm_eps: float = 1e-6
    enc_embed_drop: float = 0.1
    enc_attn_drop: float = 0.0
    enc_proj_drop: float = 0.1
    enc_drop_path: float = 0.0

    dec_num_layers: int = 4
    dec_num_heads: int = 12
    dec_ffn_dim: int = 3072
    dec_dropout: float = 0.1
    dec_pre_norm: bool = True
    dec_layer_norm_eps: float = 1e-5
    dec_tie_weights: bool = True
    dec_out_bias: bool = False
    dec_pos_base: float = 10000.0
    dec_embed_init_std: float = 0.02

    use_sam: bool = False
    use_da2: bool = False
    sam_channels: int = 4
    da2_channels: int = 3
    global_geo_dim: int = 10
    item_head_hidden: int = 256
    global_head_hidden: int = 512
    head_dropout: float = 0.1

    huber_beta: float = 0.25
    label_smoothing: float = 0.05
    lambda_name: float = 1.0
    lambda_item: float = 1.0
    lambda_global: float = 2.0

    enc_lr: float = 3e-5
    dec_lr: float = 3e-4
    weight_decay: float = 0.01
    adam_betas: tuple = (0.9, 0.999)
    adam_eps: float = 1e-8
    warmup_ratio: float = 0.1
    min_lr: float = 1e-6
    epochs: int = 30
    early_stop_patience: int = 8
    grad_clip_norm: float = 1.0
    amp_dtype: str = "bf16"
    eval_text_metrics_during_train: bool = False

    def aux_channels(self):
        total = 0
        if self.use_sam:
            total += self.sam_channels
        if self.use_da2:
            total += self.da2_channels
        return total

    def use_fusion(self):
        return bool(self.use_sam or self.use_da2)

    def to_dict(self):
        raw = asdict(self)
        for key, value in list(raw.items()):
            if isinstance(value, tuple):
                raw[key] = list(value)
        return raw

    @classmethod
    def from_dict(cls, payload):
        valid_fields = cls.__dataclass_fields__
        kwargs = {}
        tuple_fields = {
            "image_mean",
            "image_std",
            "color_jitter",
            "excluded_train_ids",
            "adam_betas",
        }
        for key, value in payload.items():
            if key not in valid_fields:
                continue
            if key in tuple_fields and isinstance(value, list):
                kwargs[key] = tuple(value)
            else:
                kwargs[key] = value
        return cls(**kwargs)

    def resolve_path(self, rel_or_abs, repo_root=None):
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p
        root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent.parent
        return root / p

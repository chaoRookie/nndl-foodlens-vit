"""手写 ViT-B/16 图像编码器（零黑盒封装），负责把 384x384 食物照片编码为 576x768 视觉记忆。"""

import hashlib
import math
import os
from pathlib import Path
from urllib.parse import urlparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config

TIMM_DROPPED_KEYS = ("head.weight", "head.bias")


class PatchEmbedding(nn.Module):
    """用步长等于核大小的卷积把 [B, 3, 384, 384] 无重叠切成 [B, 576, 768] 图像块序列。"""

    def __init__(self, img_size=384, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        if img_size % patch_size:
            raise ValueError("img_size must be divisible by patch_size")
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, images):
        if tuple(images.shape[-2:]) != (self.img_size, self.img_size):
            raise ValueError(f"expected {self.img_size}x{self.img_size} images, got {tuple(images.shape[-2:])}")
        return self.proj(images).flatten(2).transpose(1, 2)


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        mask = x.new_empty((x.shape[0],) + (1,) * (x.dim() - 1)).bernoulli_(keep_prob)
        if keep_prob > 0.0:
            mask = mask / keep_prob
        return x * mask


class MultiHeadSelfAttention(nn.Module):
    """多头自注意力（默认 768 维拆为 12 个 64 维子空间），每头独立计算注意力权重再拼接融合。"""

    def __init__(self, embed_dim=768, num_heads=12, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def split_heads(self, x):
        batch, tokens, _ = x.shape
        return x.view(batch, tokens, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x):
        batch, tokens, dim = x.shape
        q = self.split_heads(self.q_proj(x))
        k = self.split_heads(self.k_proj(x))
        v = self.split_heads(self.v_proj(x))
        # 除以 sqrt(head_dim) 降低点积幅度，缓解 softmax 饱和倾向
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        weights = self.attn_drop(torch.softmax(scores, dim=-1))
        mixed = torch.matmul(weights, v).transpose(1, 2).reshape(batch, tokens, dim)
        return self.proj_drop(self.out_proj(mixed))


class FeedForward(nn.Module):
    def __init__(self, embed_dim=768, hidden_dim=3072, drop=0.0):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class EncoderLayer(nn.Module):
    def __init__(
        self,
        embed_dim=768,
        num_heads=12,
        mlp_ratio=4.0,
        layer_norm_eps=1e-6,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, attn_drop, proj_drop)
        self.drop_path1 = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.ffn = FeedForward(embed_dim, int(embed_dim * mlp_ratio), proj_drop)
        self.drop_path2 = DropPath(drop_path)

    def forward(self, x):
        x = x + self.drop_path1(self.attn(self.norm1(x)))
        x = x + self.drop_path2(self.ffn(self.norm2(x)))
        return x


class ViTEncoder(nn.Module):
    def __init__(
        self,
        img_size=384,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        num_layers=12,
        num_heads=12,
        mlp_ratio=4.0,
        layer_norm_eps=1e-6,
        embed_drop=0.0,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        keep_cls_token=False,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.keep_cls_token = keep_cls_token
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.patch_embed.num_patches, embed_dim))
        self.embed_drop = nn.Dropout(embed_drop)
        rates = [drop_path * index / max(num_layers - 1, 1) for index in range(num_layers)]
        self.layers = nn.ModuleList(
            [
                EncoderLayer(embed_dim, num_heads, mlp_ratio, layer_norm_eps, attn_drop, proj_drop, rate)
                for rate in rates
            ]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.cls_token, std=1e-6)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    @property
    def grid_size(self):
        return self.patch_embed.grid_size

    def forward(self, images, keep_cls_token=None):
        patches = self.patch_embed(images)
        cls = self.cls_token.expand(patches.shape[0], -1, -1)
        # 拼接 [CLS] 与 576 块并加 2D 位置编码；12 层编码后默认裁掉 [CLS]，只留 576 块空间特征给解码器
        x = self.embed_drop(torch.cat([cls, patches], dim=1) + self.pos_embed)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        keep = self.keep_cls_token if keep_cls_token is None else keep_cls_token
        return x if keep else x[:, 1:, :]


def build_encoder(config=None):
    config = config or Config()
    return ViTEncoder(
        img_size=config.image_size,
        patch_size=config.patch_size,
        embed_dim=config.embed_dim,
        num_layers=config.enc_num_layers,
        num_heads=config.enc_num_heads,
        mlp_ratio=config.enc_mlp_ratio,
        layer_norm_eps=config.enc_layer_norm_eps,
        embed_drop=config.enc_embed_drop,
        attn_drop=config.enc_attn_drop,
        proj_drop=config.enc_proj_drop,
        drop_path=config.enc_drop_path,
        keep_cls_token=config.keep_cls_token,
    )


def interpolate_pos_embed(pos_embed, target_grid_size, antialias=True):
    if isinstance(target_grid_size, int):
        target = (target_grid_size, target_grid_size)
    else:
        target = (int(target_grid_size[0]), int(target_grid_size[1]))
    cls_pos, grid_pos = pos_embed[:, :1], pos_embed[:, 1:]
    source = int(round(math.sqrt(grid_pos.shape[1])))
    if source * source != grid_pos.shape[1]:
        raise ValueError(f"source position grid is not square: {grid_pos.shape[1]} tokens")
    if (source, source) == target:
        return pos_embed
    dim = pos_embed.shape[-1]
    grid = grid_pos.reshape(1, source, source, dim).permute(0, 3, 1, 2).float()
    grid = F.interpolate(grid, size=target, mode="bicubic", align_corners=False, antialias=antialias)
    grid = grid.permute(0, 2, 3, 1).reshape(1, target[0] * target[1], dim).to(pos_embed.dtype)
    return torch.cat([cls_pos, grid], dim=1)


def timm_key_mapping(num_layers=12):
    mapping = {
        "cls_token": ("cls_token",),
        "pos_embed": ("pos_embed",),
        "patch_embed.proj.weight": ("patch_embed.proj.weight",),
        "patch_embed.proj.bias": ("patch_embed.proj.bias",),
        "norm.weight": ("norm.weight",),
        "norm.bias": ("norm.bias",),
    }
    for index in range(num_layers):
        source, target = f"blocks.{index}", f"layers.{index}"
        for kind in ("weight", "bias"):
            mapping[f"{source}.norm1.{kind}"] = (f"{target}.norm1.{kind}",)
            mapping[f"{source}.attn.qkv.{kind}"] = (
                f"{target}.attn.q_proj.{kind}",
                f"{target}.attn.k_proj.{kind}",
                f"{target}.attn.v_proj.{kind}",
            )
            mapping[f"{source}.attn.proj.{kind}"] = (f"{target}.attn.out_proj.{kind}",)
            mapping[f"{source}.norm2.{kind}"] = (f"{target}.norm2.{kind}",)
            mapping[f"{source}.mlp.fc1.{kind}"] = (f"{target}.ffn.fc1.{kind}",)
            mapping[f"{source}.mlp.fc2.{kind}"] = (f"{target}.ffn.fc2.{kind}",)
    return mapping


def convert_timm_state_dict(source_state, encoder):
    """将 timm 预训练 ViT 权重按名称映射并拆分融合 qkv 矩阵，对齐手写编码器。"""
    mapping = timm_key_mapping(encoder.num_layers)
    target_grid = encoder.grid_size
    converted = {}
    dropped = []
    unmapped = []
    report = {"source_grid_size": None, "target_grid_size": target_grid, "pos_embed_interpolated": False}
    for key, tensor in source_state.items():
        if key in TIMM_DROPPED_KEYS:
            dropped.append(key)
            continue
        if key not in mapping:
            unmapped.append(key)
            continue
        targets = mapping[key]
        tensor = tensor.detach()
        if key == "pos_embed":
            source_grid = int(round(math.sqrt(tensor.shape[1] - 1)))
            report["source_grid_size"] = source_grid
            resized = interpolate_pos_embed(tensor, target_grid)
            report["pos_embed_interpolated"] = resized is not tensor
            tensor = resized
        if len(targets) == 1:
            converted[targets[0]] = tensor.clone()
        else:
            for name, part in zip(targets, tensor.chunk(len(targets), dim=0)):
                converted[name] = part.clone()
    report["dropped_keys"] = dropped
    report["unmapped_source_keys"] = unmapped
    return converted, report


def file_sha256(path, chunk_size=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_cached_weight_file(pretrained_cfg):
    hub_id = pretrained_cfg.get("hf_hub_id")
    if hub_id:
        from huggingface_hub import try_to_load_from_cache

        for name in (pretrained_cfg.get("hf_hub_filename"), "model.safetensors", "pytorch_model.bin"):
            if not name:
                continue
            cached = try_to_load_from_cache(hub_id, name)
            if isinstance(cached, str) and os.path.isfile(cached):
                return Path(cached)
    url = pretrained_cfg.get("url")
    if url:
        candidate = Path(torch.hub.get_dir()) / "checkpoints" / os.path.basename(urlparse(url).path)
        if candidate.is_file():
            return candidate
    return None


def load_timm_vit_weights(encoder, model_name="vit_base_patch16_384", pretrained=True):
    import timm

    source = timm.create_model(model_name, pretrained=pretrained)
    pretrained_cfg = dict(getattr(source, "pretrained_cfg", None) or {})
    source_state = source.state_dict()
    converted, report = convert_timm_state_dict(source_state, encoder)
    result = encoder.load_state_dict(converted, strict=False)
    missing_keys = list(result.missing_keys)
    unexpected_keys = list(result.unexpected_keys) + list(report["unmapped_source_keys"])
    if missing_keys or unexpected_keys:
        raise RuntimeError(f"timm weight mapping mismatch: missing={missing_keys} unexpected={unexpected_keys}")
    weight_file = find_cached_weight_file(pretrained_cfg) if pretrained else None
    if pretrained and weight_file is None:
        raise RuntimeError(f"cannot locate the cached weight file of {model_name}")
    return {
        "timm_version": timm.__version__,
        "model_name": model_name,
        "pretrained": bool(pretrained),
        "pretrained_tag": pretrained_cfg.get("tag"),
        "hf_hub_id": pretrained_cfg.get("hf_hub_id"),
        "url": pretrained_cfg.get("url"),
        "weight_file": None if weight_file is None else str(weight_file),
        "weight_sha256": None if weight_file is None else file_sha256(weight_file),
        "weight_bytes": None if weight_file is None else weight_file.stat().st_size,
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "dropped_keys": list(report["dropped_keys"]),
        "num_source_tensors": len(source_state),
        "num_loaded_tensors": len(converted),
        "source_grid_size": report["source_grid_size"],
        "target_grid_size": report["target_grid_size"],
        "pos_embed_interpolated": report["pos_embed_interpolated"],
    }

import torch
import torch.nn as nn


class SpatialGeoFusion(nn.Module):
    def __init__(
        self,
        in_channels,
        embed_dim=768,
        global_geo_dim=10,
        global_feat_dim=1536,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.embed_dim = int(embed_dim)
        self.global_geo_dim = int(global_geo_dim)
        self.global_feat_dim = int(global_feat_dim)

        self.spatial_encoder = nn.Sequential(
            nn.Conv2d(self.in_channels, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 96),
            nn.GELU(),
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 192),
            nn.GELU(),
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 384),
            nn.GELU(),
            nn.Conv2d(384, self.embed_dim, kernel_size=3, stride=2, padding=1, bias=True),
        )
        self.spatial_norm = nn.LayerNorm(self.embed_dim)
        self.spatial_gate = nn.Parameter(torch.zeros(1, 1, self.embed_dim))

        self.global_encoder = nn.Sequential(
            nn.LayerNorm(self.global_geo_dim),
            nn.Linear(self.global_geo_dim, 128),
            nn.GELU(),
            nn.Linear(128, self.global_feat_dim),
        )
        self.global_gate = nn.Parameter(torch.zeros(1, self.global_feat_dim))

    def fuse_spatial(self, memory, aux_map):
        if aux_map is None:
            return memory
        feat = self.spatial_encoder(aux_map)
        tokens = feat.flatten(2).transpose(1, 2)
        if tokens.shape[1] != memory.shape[1]:
            raise ValueError(
                f"aux spatial token count {tokens.shape[1]} != memory token count {memory.shape[1]}"
            )
        tokens = self.spatial_norm(tokens)
        return memory + torch.tanh(self.spatial_gate) * tokens

    def fuse_global(self, global_feat, global_geo):
        if global_geo is None:
            return global_feat
        delta = self.global_encoder(global_geo)
        return global_feat + torch.tanh(self.global_gate) * delta

    def gate_stats(self):
        with torch.no_grad():
            s_val = float(torch.tanh(self.spatial_gate).abs().mean().item())
            g_val = float(torch.tanh(self.global_gate).abs().mean().item())
        return {
            "spatial_gate_abs_mean": s_val,
            "global_gate_abs_mean": g_val,
        }

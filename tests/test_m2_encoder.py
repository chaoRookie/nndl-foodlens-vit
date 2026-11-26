import ast
import copy
import hashlib
import sys
import tokenize
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO_ROOT))

import encoder as encoder_module
from config import Config
from data import build_transform
from encoder import (
    DropPath,
    ViTEncoder,
    build_encoder,
    convert_timm_state_dict,
    file_sha256,
    interpolate_pos_embed,
    load_timm_vit_weights,
    timm_key_mapping,
)

M2_FILES = [REPO_ROOT / "encoder.py", Path(__file__).resolve()]
BLACK_BOX_NAMES = {
    "MultiheadAttention", "TransformerEncoder", "TransformerEncoderLayer", "Transformer",
    "scaled_dot_product_attention", "multi_head_attention_forward",
}


def small_encoder(**changes):
    options = {"img_size": 32, "patch_size": 16, "embed_dim": 32, "num_layers": 2, "num_heads": 4}
    options.update(changes)
    return ViTEncoder(**options)


def food_like_image(seed=2026, size=(640, 480)):
    rng = np.random.default_rng(seed)
    width, height = size
    ys, xs = np.mgrid[0:height, 0:width]
    base = np.stack(
        [
            127 + 120 * np.sin(xs / 37.0),
            127 + 120 * np.cos(ys / 23.0),
            127 + 120 * np.sin((xs + ys) / 51.0),
        ],
        axis=-1,
    )
    noisy = np.clip(base + rng.normal(0, 25, base.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(noisy, "RGB")


@pytest.fixture(scope="module")
def pretrained():
    import timm

    torch.manual_seed(2026)
    encoder = build_encoder()
    info = load_timm_vit_weights(encoder)
    reference = timm.create_model("vit_base_patch16_384", pretrained=True)
    encoder.eval()
    reference.eval()
    return encoder, reference, info


def test_config_holds_locked_m2_values():
    config = Config()
    assert (config.image_size, config.patch_size, config.embed_dim) == (384, 16, 768)
    assert (config.enc_num_layers, config.enc_num_heads, config.enc_mlp_ratio) == (12, 12, 4.0)
    assert config.enc_layer_norm_eps == 1e-6 and config.keep_cls_token is False
    assert (config.enc_embed_drop, config.enc_attn_drop, config.enc_proj_drop, config.enc_drop_path) == (0.0,) * 4
    assert config.enc_model_name == "vit_base_patch16_384"
    encoder = build_encoder(config)
    assert encoder.patch_embed.grid_size == 24 and encoder.patch_embed.num_patches == 576
    assert tuple(encoder.pos_embed.shape) == (1, 577, 768) and tuple(encoder.cls_token.shape) == (1, 1, 768)
    proj = encoder.patch_embed.proj
    assert isinstance(proj, nn.Conv2d) and (proj.in_channels, proj.out_channels) == (3, 768)
    assert proj.kernel_size == (16, 16) and proj.stride == (16, 16)
    assert len(encoder.layers) == 12
    for layer in encoder.layers:
        assert layer.attn.num_heads == 12 and layer.attn.head_dim == 64
        assert (layer.ffn.fc1.out_features, layer.ffn.fc2.in_features) == (3072, 3072)
        assert isinstance(layer.ffn.act, nn.GELU)
    norms = [module for module in encoder.modules() if isinstance(module, nn.LayerNorm)]
    assert len(norms) == 25 and all(norm.eps == 1e-6 for norm in norms)
    assert sum(parameter.numel() for parameter in encoder.parameters()) == 86_090_496


def test_real_timm_weights_load_with_zero_missing_and_unexpected(pretrained, capsys):
    import timm

    encoder, reference, info = pretrained
    weight_file = Path(info["weight_file"])
    assert info["timm_version"] == timm.__version__
    assert info["model_name"] == "vit_base_patch16_384" and info["pretrained"] is True
    assert info["missing_keys"] == [] and info["unexpected_keys"] == []
    assert info["dropped_keys"] == ["head.weight", "head.bias"]
    assert info["hf_hub_id"] or info["url"]
    assert weight_file.is_file() and info["weight_bytes"] == weight_file.stat().st_size
    assert len(info["weight_sha256"]) == 64
    assert info["weight_sha256"] == hashlib.sha256(weight_file.read_bytes()).hexdigest() == file_sha256(weight_file)
    assert (info["source_grid_size"], info["target_grid_size"], info["pos_embed_interpolated"]) == (24, 24, False)
    assert info["num_source_tensors"] == 152 and info["num_loaded_tensors"] == 150 + 2 * 2 * 12
    assert set(encoder.state_dict()) == {name for names in timm_key_mapping(12).values() for name in names}
    source = reference.state_dict()
    assert torch.equal(encoder.pos_embed, source["pos_embed"]) and torch.equal(encoder.cls_token, source["cls_token"])
    assert torch.equal(encoder.patch_embed.proj.weight, source["patch_embed.proj.weight"])
    for index in (0, 5, 11):
        attn = encoder.layers[index].attn
        qkv_weight = torch.cat([attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight], dim=0)
        qkv_bias = torch.cat([attn.q_proj.bias, attn.k_proj.bias, attn.v_proj.bias], dim=0)
        assert torch.equal(qkv_weight, source[f"blocks.{index}.attn.qkv.weight"])
        assert torch.equal(qkv_bias, source[f"blocks.{index}.attn.qkv.bias"])
        assert torch.equal(encoder.layers[index].ffn.fc2.weight, source[f"blocks.{index}.mlp.fc2.weight"])
    lines = [
        "",
        "[M2 timm weight record]",
        f"timm_version={info['timm_version']} torch_version={torch.__version__}",
        f"model_name={info['model_name']} pretrained_tag={info['pretrained_tag']}",
        f"hf_hub_id={info['hf_hub_id']}",
        f"url={info['url']}",
        f"weight_file={weight_file.name} weight_bytes={info['weight_bytes']}",
        f"weight_sha256={info['weight_sha256']}",
        f"missing_keys={len(info['missing_keys'])} unexpected_keys={len(info['unexpected_keys'])} dropped_keys={info['dropped_keys']}",
        f"source_tensors={info['num_source_tensors']} loaded_tensors={info['num_loaded_tensors']}",
    ]
    with capsys.disabled():
        print("\n".join(lines))


def test_fp32_eval_matches_timm_on_576_patch_features(pretrained, capsys):
    encoder, reference, _ = pretrained
    assert not encoder.training and not reference.training
    photo = build_transform(False)(food_like_image()).unsqueeze(0)
    noise = torch.randn(1, 3, 384, 384, generator=torch.Generator().manual_seed(7))
    assert photo.dtype == torch.float32 and tuple(photo.shape) == (1, 3, 384, 384)
    assert all(parameter.dtype == torch.float32 for parameter in encoder.parameters())
    assert all(block.attn.fused_attn for block in reference.blocks)
    with torch.no_grad():
        ours_photo = encoder(photo)
        ours_photo_cls = encoder(photo, keep_cls_token=True)
        ours_noise = encoder(noise)
        fused_photo = reference.forward_features(photo)
        fused_noise = reference.forward_features(noise)
        for block in reference.blocks:
            block.attn.fused_attn = False
        try:
            plain_photo = reference.forward_features(photo)
            plain_noise = reference.forward_features(noise)
        finally:
            for block in reference.blocks:
                block.attn.fused_attn = True
        encoder64 = copy.deepcopy(encoder).double()
        reference64 = copy.deepcopy(reference).double()
        ours64 = encoder64(photo.double())
        theirs64 = reference64.forward_features(photo.double())
        del encoder64, reference64
    assert tuple(ours_photo.shape) == (1, 576, 768) and ours_photo.numel() == 442_368
    assert tuple(plain_photo.shape) == (1, 577, 768)
    photo_error = float((ours_photo - plain_photo[:, 1:, :]).abs().max())
    cls_error = float((ours_photo_cls - plain_photo).abs().max())
    noise_error = float((ours_noise - plain_noise[:, 1:, :]).abs().max())
    fused_photo_error = float((ours_photo - fused_photo[:, 1:, :]).abs().max())
    fused_noise_error = float((ours_noise - fused_noise[:, 1:, :]).abs().max())
    timm_internal_gap = float((plain_photo - fused_photo).abs().max())
    fp64_error = float((ours64 - theirs64[:, 1:, :]).abs().max())
    ours_to_truth = float((ours_photo.double() - theirs64[:, 1:, :]).abs().max())
    fused_to_truth = float((fused_photo[:, 1:, :].double() - theirs64[:, 1:, :]).abs().max())
    scale = float(plain_photo[:, 1:, :].abs().max())
    with capsys.disabled():
        print(
            "\n[M2 FP32 eval alignment vs timm forward_features[:, 1:, :]]\n"
            f"elements={ours_photo.numel()} (576x768) reference_abs_max={scale:.4f}\n"
            f"vs timm fused_attn=False (FP32): photo_max_abs_error={photo_error:.3e} "
            f"photo_with_cls_max_abs_error={cls_error:.3e} noise_max_abs_error={noise_error:.3e}\n"
            f"vs timm fused_attn=True default (FP32): photo_max_abs_error={fused_photo_error:.3e} "
            f"noise_max_abs_error={fused_noise_error:.3e}\n"
            f"timm fused_attn=True vs timm fused_attn=False (FP32): max_abs_gap={timm_internal_gap:.3e}\n"
            f"vs timm fused_attn=True default (FP64): photo_max_abs_error={fp64_error:.3e}\n"
            f"distance to FP64 reference: ours_fp32={ours_to_truth:.3e} timm_default_fp32={fused_to_truth:.3e}"
        )
    assert photo_error < 1e-4 and cls_error < 1e-4 and noise_error < 1e-4
    assert fp64_error < 1e-9
    assert fused_photo_error < 1e-2 and fused_noise_error < 1e-2
    assert torch.equal(ours_photo, ours_photo_cls[:, 1:, :])


def test_cls_switch_gradient_flow_on_real_encoder(pretrained):
    encoder, _, _ = pretrained
    images = torch.randn(1, 3, 384, 384, generator=torch.Generator().manual_seed(3))
    assert encoder.keep_cls_token is False
    assert all(parameter.requires_grad for parameter in encoder.parameters())
    encoder.zero_grad()
    features = encoder(images)
    assert tuple(features.shape) == (1, 576, 768)
    features.pow(2).mean().backward()
    for name, parameter in encoder.named_parameters():
        assert parameter.grad is not None, name
        assert bool(torch.isfinite(parameter.grad).all()), name
        if not name.endswith("k_proj.bias"):
            assert float(parameter.grad.abs().sum()) > 0, name
    encoder.zero_grad()
    with torch.no_grad():
        assert tuple(encoder(images, keep_cls_token=True).shape) == (1, 577, 768)


def test_keep_cls_token_switch_and_patch_order():
    torch.manual_seed(0)
    dropped = small_encoder(img_size=48)
    kept = small_encoder(img_size=48, keep_cls_token=True)
    kept.load_state_dict(dropped.state_dict())
    dropped.eval()
    kept.eval()
    images = torch.randn(2, 3, 48, 48)
    with torch.no_grad():
        without_cls, with_cls = dropped(images), kept(images)
    assert tuple(without_cls.shape) == (2, 9, 32) and tuple(with_cls.shape) == (2, 10, 32)
    assert torch.equal(without_cls, with_cls[:, 1:, :])
    assert torch.equal(dropped(images, keep_cls_token=True), with_cls)
    with torch.no_grad():
        patches = dropped.patch_embed(images)
        weight, bias = dropped.patch_embed.proj.weight, dropped.patch_embed.proj.bias
        for row, column in ((0, 0), (0, 2), (1, 0), (2, 1)):
            block = images[:, :, row * 16 : row * 16 + 16, column * 16 : column * 16 + 16]
            expected = torch.einsum("bchw,dchw->bd", block, weight) + bias
            assert torch.allclose(patches[:, row * 3 + column, :], expected, atol=1e-5)
    with pytest.raises(ValueError):
        dropped(torch.randn(1, 3, 32, 32))
    with pytest.raises(ValueError):
        ViTEncoder(img_size=40, patch_size=16)


def test_encoder_dropout_defaults_to_zero_and_is_switchable():
    default = build_encoder()
    dropouts = [module for module in default.modules() if isinstance(module, nn.Dropout)]
    paths = [module for module in default.modules() if isinstance(module, DropPath)]
    assert len(dropouts) == 1 + 12 * 4 and all(module.p == 0.0 for module in dropouts)
    assert len(paths) == 24 and all(module.drop_prob == 0.0 for module in paths)
    torch.manual_seed(1)
    plain = small_encoder()
    images = torch.randn(4, 3, 32, 32)
    plain.train()
    assert torch.equal(plain(images), plain(images))
    noisy = small_encoder(embed_drop=0.1, attn_drop=0.2, proj_drop=0.3, drop_path=0.4)
    assert noisy.embed_drop.p == 0.1
    assert all(layer.attn.attn_drop.p == 0.2 and layer.attn.proj_drop.p == 0.3 for layer in noisy.layers)
    assert all(layer.ffn.drop1.p == 0.3 and layer.ffn.drop2.p == 0.3 for layer in noisy.layers)
    assert [layer.drop_path1.drop_prob for layer in noisy.layers] == [0.0, 0.4]
    assert [layer.drop_path2.drop_prob for layer in noisy.layers] == [0.0, 0.4]
    noisy.train()
    assert not torch.equal(noisy(images), noisy(images))
    noisy.eval()
    assert torch.equal(noisy(images), noisy(images))
    switched = build_encoder(Config().override(enc_attn_drop=0.1, enc_proj_drop=0.2, enc_drop_path=0.3, enc_embed_drop=0.05))
    assert switched.embed_drop.p == 0.05 and switched.layers[0].attn.attn_drop.p == 0.1
    assert switched.layers[0].attn.proj_drop.p == 0.2
    assert switched.layers[0].drop_path1.drop_prob == 0.0
    assert switched.layers[11].drop_path1.drop_prob == pytest.approx(0.3)
    assert build_encoder(Config().override(keep_cls_token=True)).keep_cls_token is True
    path = DropPath(0.5)
    path.train()
    torch.manual_seed(5)
    out = path(torch.ones(2000, 3, 2))
    kept = out[:, 0, 0] != 0
    assert set(out.unique().tolist()) == {0.0, 2.0} and 0.4 < float(kept.float().mean()) < 0.6
    assert bool((out == out[:, :1, :1]).all())
    path.eval()
    assert torch.equal(path(torch.ones(4, 3, 2)), torch.ones(4, 3, 2))


def test_pos_embed_bicubic_interpolation_matches_timm(capsys):
    from timm.layers.pos_embed import resample_abs_pos_embed

    source = torch.randn(1, 1 + 14 * 14, 768, generator=torch.Generator().manual_seed(11))
    ours = interpolate_pos_embed(source, 24)
    theirs = resample_abs_pos_embed(
        source, new_size=[24, 24], old_size=[14, 14], num_prefix_tokens=1,
        interpolation="bicubic", antialias=True, align_corners=False,
    )
    error = float((ours - theirs).abs().max())
    with capsys.disabled():
        print(f"\n[M2 pos-embed 14x14 -> 24x24 bicubic(align_corners=False)] max_abs_error_vs_timm={error:.3e}")
    assert tuple(ours.shape) == (1, 577, 768) and error == 0.0
    assert torch.equal(ours[:, :1], source[:, :1])
    assert torch.equal(interpolate_pos_embed(source, (24, 24)), ours)
    grid = source[:, 1:].reshape(1, 14, 14, 768).permute(0, 3, 1, 2)
    manual = torch.nn.functional.interpolate(grid, size=(24, 24), mode="bicubic", align_corners=False, antialias=True)
    assert torch.equal(ours[:, 1:], manual.permute(0, 2, 3, 1).reshape(1, 576, 768))
    same = torch.randn(1, 577, 768)
    assert interpolate_pos_embed(same, 24) is same
    assert interpolate_pos_embed(source, 14) is source
    down = interpolate_pos_embed(same, 14)
    assert tuple(down.shape) == (1, 197, 768) and torch.equal(down[:, :1], same[:, :1])
    with pytest.raises(ValueError):
        interpolate_pos_embed(torch.randn(1, 1 + 15, 8), 4)


def test_cross_resolution_224_weights_are_mapped_and_interpolated():
    import timm
    from timm.layers.pos_embed import resample_abs_pos_embed

    torch.manual_seed(4)
    source = timm.create_model("vit_base_patch16_224", pretrained=False)
    state = source.state_dict()
    encoder = build_encoder()
    converted, report = convert_timm_state_dict(state, encoder)
    assert report["dropped_keys"] == ["head.weight", "head.bias"] and report["unmapped_source_keys"] == []
    assert (report["source_grid_size"], report["target_grid_size"], report["pos_embed_interpolated"]) == (14, 24, True)
    result = encoder.load_state_dict(converted, strict=True)
    assert list(result.missing_keys) == [] and list(result.unexpected_keys) == []
    expected = resample_abs_pos_embed(state["pos_embed"], new_size=[24, 24], old_size=[14, 14], num_prefix_tokens=1)
    assert tuple(encoder.pos_embed.shape) == (1, 577, 768) and torch.equal(encoder.pos_embed, expected)
    info = load_timm_vit_weights(build_encoder(), model_name="vit_base_patch16_224", pretrained=False)
    assert info["missing_keys"] == [] and info["unexpected_keys"] == [] and info["pos_embed_interpolated"] is True
    assert info["weight_file"] is None and info["weight_sha256"] is None and info["pretrained"] is False
    broken = dict(state)
    broken.pop("blocks.3.attn.qkv.weight")
    partial, _ = convert_timm_state_dict(broken, encoder)
    assert sorted(encoder.load_state_dict(partial, strict=False).missing_keys) == [
        "layers.3.attn.k_proj.weight", "layers.3.attn.q_proj.weight", "layers.3.attn.v_proj.weight",
    ]
    extra = dict(state)
    extra["fc_norm.weight"] = torch.ones(768)
    _, extra_report = convert_timm_state_dict(extra, encoder)
    assert extra_report["unmapped_source_keys"] == ["fc_norm.weight"]


def test_m2_files_have_no_comments_no_docstrings_and_no_timm_inside_encoder(pretrained):
    triple_quotes = ('"' * 3, "'" * 3)
    for path in M2_FILES:
        source = path.read_text(encoding="utf-8")
        with open(path, "rb") as handle:
            tokens = list(tokenize.tokenize(handle.readline))
        assert [token.start for token in tokens if token.type == tokenize.COMMENT] == [], path.name
        string_types = {tokenize.STRING, getattr(tokenize, "FSTRING_START", tokenize.STRING)}
        for token in tokens:
            if token.type in string_types:
                assert not token.string.lstrip("rbfuRBFU").startswith(triple_quotes), (path.name, token.start)
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                assert ast.get_docstring(node) is None, (path.name, getattr(node, "name", "module"))
    tree = ast.parse((REPO_ROOT / "encoder.py").read_text(encoding="utf-8"))
    timm_users = set()
    for top in tree.body:
        for node in ast.walk(top):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            if any(name.split(".")[0] == "timm" for name in names):
                timm_users.add(getattr(top, "name", "<module>"))
    assert timm_users == {"load_timm_vit_weights"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in BLACK_BOX_NAMES, node.attr
        if isinstance(node, ast.Name):
            assert node.id not in BLACK_BOX_NAMES, node.id
    allowed = (nn.Conv2d, nn.Linear, nn.LayerNorm, nn.Dropout, nn.GELU, nn.ModuleList)
    encoder, _, _ = pretrained
    for module in encoder.modules():
        owner = type(module).__module__
        assert not owner.startswith("timm"), type(module)
        assert owner == "encoder" or isinstance(module, allowed), type(module)
    assert not hasattr(encoder, "timm_model") and Path(encoder_module.__file__).resolve().parent == REPO_ROOT

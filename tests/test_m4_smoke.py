import ast
import copy
import json
import math
import random
import sys
import tokenize
import warnings
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO_ROOT))

import infer as infer_module
import main as main_module
import train as train_module
from config import Config, parse_config
from data import (
    CaptionCollator,
    CaptionRecords,
    CaptionTokenizer,
    FoodCaptionDataset,
    build_transform,
    load_image,
)
from decoder import DecoderLayer, MultiHeadAttention, TransformerDecoder, build_decoder
from encoder import build_encoder
from infer import caption_image, caption_images, load_model_from_checkpoint, patch_energy_grid
from train import (
    build_optimizer,
    build_scheduler,
    capture_probe_snapshot,
    current_lrs,
    evaluate_val_loss,
    label_smoothed_cross_entropy,
    load_checkpoint,
    lr_multiplier,
    shift_caption_tokens,
    split_micro_batches,
    total_grad_norm,
    train,
    train_step,
    warmup_step_count,
)

M4_FILES = [
    REPO_ROOT / "config.py",
    REPO_ROOT / "decoder.py",
    REPO_ROOT / "train.py",
    REPO_ROOT / "infer.py",
    REPO_ROOT / "main.py",
    Path(__file__).resolve(),
]
BLACK_BOX_ATTRIBUTES = {
    "MultiheadAttention", "TransformerDecoder", "TransformerDecoderLayer", "TransformerEncoder",
    "TransformerEncoderLayer", "Transformer", "scaled_dot_product_attention", "multi_head_attention_forward",
}
WORDS = [
    "plate", "bowl", "rice", "noodles", "soup", "spicy", "sweet", "fried", "grilled", "chicken",
    "pork", "beef", "tofu", "sauce", "green", "onion", "sesame", "garlic", "served", "with",
    "white", "brown", "crispy", "tender", "steamed", "topped", "slices", "pieces", "fresh", "herbs",
]
CPU = torch.device("cpu")


def random_image(seed, size=(48, 40)):
    rng = np.random.default_rng(seed)
    width, height = size
    return Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))


def small_config(root, **changes):
    options = {
        "artifacts_dir": Path(root) / "artifacts",
        "output_dir": Path(root) / "run",
        "image_size": 32,
        "patch_size": 16,
        "embed_dim": 32,
        "enc_num_layers": 2,
        "enc_num_heads": 4,
        "dec_num_layers": 2,
        "dec_num_heads": 4,
        "dec_ffn_dim": 64,
        "dec_dropout": 0.0,
        "batch_size": 4,
        "epochs": 2,
        "max_len": 12,
    }
    options.update(changes)
    return Config().override(**options)


def small_models(config, tokenizer, seed=0):
    torch.manual_seed(seed)
    return build_encoder(config), build_decoder(config, vocab_size=tokenizer.vocab_size)


def make_datasets(synthetic, config):
    train_set = FoodCaptionDataset(synthetic.records, synthetic.tokenizer, "train", list(range(16)), config)
    val_set = FoodCaptionDataset(synthetic.records, synthetic.tokenizer, "val", list(range(16, 24)), config)
    return train_set, val_set


def fixed_batch(dataset, positions, pad_id=0):
    return CaptionCollator(pad_id)([dataset[position] for position in positions])


def model_gap(models_a, models_b):
    worst = 0.0
    for model_a, model_b in zip(models_a, models_b):
        for (name_a, tensor_a), (name_b, tensor_b) in zip(model_a.state_dict().items(), model_b.state_dict().items()):
            assert name_a == name_b
            worst = max(worst, float((tensor_a.double() - tensor_b.double()).abs().max()))
    return worst


def states_equal(state_a, state_b):
    if isinstance(state_a, torch.Tensor):
        return isinstance(state_b, torch.Tensor) and torch.equal(state_a, state_b)
    if isinstance(state_a, dict):
        return set(state_a) == set(state_b) and all(states_equal(state_a[key], state_b[key]) for key in state_a)
    if isinstance(state_a, (list, tuple)):
        return len(state_a) == len(state_b) and all(states_equal(a, b) for a, b in zip(state_a, state_b))
    return state_a == state_b


def without_seconds(records):
    return [{key: value for key, value in record.items() if key != "seconds"} for record in records]


def manual_clean_loss(logit_rows, targets, pad_id, smoothing):
    total = 0.0
    count = 0
    for row, target in zip(logit_rows, targets):
        if target == pad_id:
            continue
        real = [token for token in range(len(row)) if token != pad_id]
        log_z = math.log(sum(math.exp(row[token]) for token in real))
        log_probs = {token: row[token] - log_z for token in real}
        nll = -log_probs[target]
        smooth = -sum(log_probs.values()) / len(real)
        total += (1.0 - smoothing) * nll + smoothing * smooth
        count += 1
    return total, count


@pytest.fixture(scope="module")
def synthetic():
    rng = random.Random(17)
    count = 24
    captions = [" ".join(rng.choice(WORDS) for _ in range(3 + position % 7)).capitalize() + "." for position in range(count)]
    images = [random_image(500 + position) for position in range(count)]
    records = CaptionRecords([f"Dish_{position % 4}" for position in range(count)], captions, images)
    tokenizer = CaptionTokenizer.train(captions, Config().override(vocab_size=200, min_frequency=1))
    return SimpleNamespace(records=records, tokenizer=tokenizer)


@pytest.fixture(scope="module")
def trained(synthetic, tmp_path_factory):
    root = tmp_path_factory.mktemp("m4_trained")
    config = small_config(root, dec_dropout=0.1, grad_accum_steps=2, enc_lr=2e-3, dec_lr=2e-3)
    train_set, val_set = make_datasets(synthetic, config)
    encoder, decoder = small_models(config, synthetic.tokenizer, seed=3)
    calls = []

    def eval_fn(encoder_, decoder_, val_dataset, tokenizer, config_, device):
        calls.append(
            {
                "same_models": encoder_ is encoder and decoder_ is decoder,
                "same_data": val_dataset is val_set and tokenizer is synthetic.tokenizer,
                "config": config_,
                "device": device,
                "training": (encoder_.training, decoder_.training),
            }
        )
        return {"primary_metric": 1.0 / len(calls), "metrics": {"toy_score": 1.0 / len(calls), "calls": len(calls)}}

    lines = []
    result = train(
        config, encoder, decoder, train_set, val_set, synthetic.tokenizer,
        device="cpu", eval_fn=eval_fn, log_every=1, log_fn=lines.append,
    )
    return SimpleNamespace(
        config=config, result=result, calls=calls, lines=lines, train_set=train_set, val_set=val_set,
        encoder=encoder, decoder=decoder, tokenizer=synthetic.tokenizer, root=root,
    )


def test_config_holds_locked_m4_values_and_command_line(tmp_path, monkeypatch):
    monkeypatch.delenv("FOODLENS_OUTPUT_DIR", raising=False)
    config = Config()
    assert (config.label_smoothing, config.optimizer, config.weight_decay) == (0.1, "adamw", 0.01)
    assert config.adam_betas == (0.9, 0.999) and config.adam_eps == 1e-8
    assert (config.enc_lr, config.dec_lr, config.epochs) == (3e-5, 3e-5, 9)
    assert (config.warmup_ratio, config.lr_decay_epochs, config.lr_decay_factor) == (0.05, (8, 9), 0.5)
    assert config.use_bf16 is False and config.grad_clip == 1.0
    assert (config.grad_accum_steps, config.micro_batch_size, config.resolved_micro_batch_size) == (1, None, 32)
    assert config.save_all_epochs is True and config.probe_val_position == 0 and config.probe_enabled is True
    assert config.output_dir == REPO_ROOT / "runs" / "baseline"
    names = {item.name for item in fields(Config)}
    assert not names & {"cider_weight", "train_seed", "primary_metric", "metric_names", "bleu_order", "lr", "warmup_steps"}
    monkeypatch.setenv("FOODLENS_OUTPUT_DIR", str(tmp_path / "env_run"))
    assert Config().output_dir == tmp_path / "env_run"
    monkeypatch.delenv("FOODLENS_OUTPUT_DIR")
    shaped = Config(adam_betas=[0.8, 0.99], lr_decay_epochs=[9, 8], output_dir=str(tmp_path / "x"), optimizer="AdamW")
    assert shaped.adam_betas == (0.8, 0.99) and shaped.lr_decay_epochs == (8, 9)
    assert shaped.output_dir == tmp_path / "x" and isinstance(shaped.output_dir, Path) and shaped.optimizer == "adamw"
    assert Config().override(grad_clip=None).grad_clip is None
    assert Config().override(probe_val_position=None).probe_enabled is False
    assert Config().override(probe_val_position=-1).probe_enabled is False
    assert Config().override(grad_accum_steps=2).resolved_micro_batch_size == 16
    paired = Config().override(micro_batch_size=16, grad_accum_steps=2)
    assert (paired.micro_batch_size, paired.resolved_micro_batch_size, paired.batch_size) == (16, 16, 32)
    assert Config().override(batch_size=4, micro_batch_size=2, grad_accum_steps=2).resolved_micro_batch_size == 2
    for bad in (
        {"micro_batch_size": 0}, {"micro_batch_size": -4}, {"micro_batch_size": 2.0}, {"micro_batch_size": 16},
        {"grad_accum_steps": 0}, {"grad_accum_steps": 3}, {"optimizer": "sgd"}, {"adam_betas": (0.9,)}, {"epochs": 0},
    ):
        with pytest.raises(ValueError):
            Config().override(**bad)
    parsed = parse_config(
        [
            "--epochs", "3", "--enc-lr", "1e-5", "--dec-lr", "2e-4", "--weight-decay", "0.05", "--optimizer", "adam",
            "--label-smoothing", "0.0", "--warmup-ratio", "0.1", "--lr-decay-factor", "0.1", "--adam-eps", "1e-6",
            "--adam-betas", "0.8", "0.98", "--lr-decay-epochs", "2", "3", "--grad-clip", "none",
            "--micro-batch-size", "16", "--grad-accum-steps", "2", "--use-bf16", "--no-save-all-epochs",
            "--output-dir", str(tmp_path / "cli_run"), "--probe-val-position", "off",
        ]
    )
    assert (parsed.epochs, parsed.enc_lr, parsed.dec_lr, parsed.weight_decay) == (3, 1e-5, 2e-4, 0.05)
    assert (parsed.optimizer, parsed.label_smoothing, parsed.warmup_ratio) == ("adam", 0.0, 0.1)
    assert (parsed.lr_decay_factor, parsed.adam_eps, parsed.adam_betas) == (0.1, 1e-6, (0.8, 0.98))
    assert parsed.lr_decay_epochs == (2, 3) and parsed.grad_clip is None
    assert (parsed.micro_batch_size, parsed.grad_accum_steps, parsed.resolved_micro_batch_size) == (16, 2, 16)
    assert parsed.use_bf16 is True and parsed.save_all_epochs is False
    assert parsed.output_dir == tmp_path / "cli_run" and parsed.probe_enabled is False
    plain = parse_config([])
    assert plain.grad_clip == 1.0 and plain.use_bf16 is False and plain.save_all_epochs is True
    assert parse_config(["--grad-clip", "0.5", "--probe-val-position", "7", "--lr-decay-epochs"]).grad_clip == 0.5
    assert parse_config(["--probe-val-position", "7"]).probe_val_position == 7
    assert parse_config(["--lr-decay-epochs"]).lr_decay_epochs == ()
    stored = parsed.to_dict()
    assert json.loads(json.dumps(stored)) == stored and isinstance(stored["output_dir"], str)
    assert stored["adam_betas"] == [0.8, 0.98] and stored["grad_clip"] is None
    rebuilt = Config.from_dict(stored)
    assert rebuilt.output_dir == Config().output_dir and rebuilt.tokenizer_path == Config().tokenizer_path
    assert (rebuilt.epochs, rebuilt.adam_betas, rebuilt.lr_decay_epochs, rebuilt.grad_clip) == (3, (0.8, 0.98), (2, 3), None)
    assert Config.from_dict(stored, keep_paths=True).output_dir == tmp_path / "cli_run"
    assert Config.from_dict({**stored, "field_from_the_future": 1}).epochs == 3


def test_label_smoothed_cross_entropy_matches_hand_calculation(capsys):
    tokens = torch.tensor([[2, 9, 8, 7, 3, 0, 0], [2, 5, 6, 3, 0, 0, 0]])
    inputs, targets = shift_caption_tokens(tokens)
    assert inputs.tolist() == [[2, 9, 8, 7, 3, 0], [2, 5, 6, 3, 0, 0]]
    assert targets.tolist() == [[9, 8, 7, 3, 0, 0], [5, 6, 3, 0, 0, 0]]
    vocab = 11
    logits = torch.randn(2, 6, vocab, dtype=torch.float64, generator=torch.Generator().manual_seed(1)) * 2.0
    logits.requires_grad_(True)
    loss = label_smoothed_cross_entropy(logits, targets)
    loss_sum, valid_tokens = label_smoothed_cross_entropy(logits, targets, return_stats=True)
    expected_sum, expected_count = manual_clean_loss(
        logits.detach().reshape(-1, vocab).tolist(), targets.reshape(-1).tolist(), 0, 0.1
    )
    loss_value = loss.item()
    assert valid_tokens == expected_count == 7 and isinstance(valid_tokens, int)
    assert loss_sum.item() == pytest.approx(expected_sum, abs=1e-10)
    assert loss_value == pytest.approx(expected_sum / 7, abs=1e-10)
    real = [token for token in range(vocab) if token != 0]
    keep = targets.reshape(-1) != 0
    log_probs = torch.log_softmax(logits.detach().reshape(-1, vocab)[keep][:, real], dim=-1)
    target_distribution = torch.full_like(log_probs, 0.1 / (vocab - 1))
    target_distribution[torch.arange(7), targets.reshape(-1)[keep] - 1] += 0.9
    assert float(target_distribution.sum(dim=-1).sub(1.0).abs().max()) < 1e-12
    assert float(target_distribution.min()) == pytest.approx(0.1 / 10) and float(target_distribution.max()) == pytest.approx(0.91)
    assert float(-(target_distribution * log_probs).sum()) == pytest.approx(expected_sum, abs=1e-10)
    builtin_clean = F.cross_entropy(
        logits.detach().reshape(-1, vocab)[keep][:, real], targets.reshape(-1)[keep] - 1, label_smoothing=0.1
    )
    builtin_dirty = F.cross_entropy(
        logits.detach().reshape(-1, vocab), targets.reshape(-1), ignore_index=0, label_smoothing=0.1
    )
    assert float(builtin_clean) == pytest.approx(loss_value, abs=1e-10)
    assert abs(float(builtin_dirty) - loss_value) > 1e-3
    loss.backward()
    gradient = logits.grad
    assert bool(torch.isfinite(gradient).all())
    assert float(gradient[..., 0].abs().max()) == 0.0
    assert float(gradient[targets == 0].abs().max()) == 0.0
    assert float(gradient[targets != 0][:, 1:].abs().min()) > 0.0
    assert float(gradient.sum(dim=-1).abs().max()) < 1e-12
    shaken = logits.detach().clone()
    shaken[..., 0] = torch.tensor([50.0, -50.0, 1e4, -1e4, 3.0, 0.0])
    shaken[targets == 0] = torch.randn(5, vocab, dtype=torch.float64) * 30
    assert float(label_smoothed_cross_entropy(shaken, targets)) == pytest.approx(loss_value, abs=1e-10)
    plain_sum, _ = manual_clean_loss(logits.detach().reshape(-1, vocab).tolist(), targets.reshape(-1).tolist(), 0, 0.0)
    assert float(label_smoothed_cross_entropy(logits.detach(), targets, label_smoothing=0.0)) == pytest.approx(plain_sum / 7, abs=1e-10)
    assert float(label_smoothed_cross_entropy(logits.detach(), targets, label_smoothing=0.0)) < loss_value
    other_sum, other_count = manual_clean_loss(logits.detach().reshape(-1, vocab).tolist(), targets.reshape(-1).tolist(), 3, 0.2)
    assert other_count == 10
    assert float(label_smoothed_cross_entropy(logits.detach(), targets, pad_id=3, label_smoothing=0.2)) == pytest.approx(other_sum / 10, abs=1e-10)
    short_sum, short_count = label_smoothed_cross_entropy(logits.detach()[:1], targets[:1], return_stats=True)
    long_sum, long_count = label_smoothed_cross_entropy(logits.detach()[1:], targets[1:], return_stats=True)
    assert (short_count, long_count) == (4, 3)
    assert float(short_sum + long_sum) / 7 == pytest.approx(loss_value, abs=1e-12)
    mean_of_means = (float(short_sum) / 4 + float(long_sum) / 3) / 2
    assert abs(mean_of_means - loss_value) > 1e-4
    empty = logits.detach().clone().requires_grad_(True)
    nothing = label_smoothed_cross_entropy(empty, torch.zeros(2, 6, dtype=torch.long))
    nothing.backward()
    assert nothing.item() == 0.0 and float(empty.grad.abs().max()) == 0.0
    assert label_smoothed_cross_entropy(empty.detach(), torch.zeros(2, 6, dtype=torch.long), return_stats=True)[1] == 0
    single = label_smoothed_cross_entropy(logits.detach().float(), targets)
    low = label_smoothed_cross_entropy(logits.detach().to(torch.bfloat16), targets)
    assert single.dtype == torch.float32 and low.dtype == torch.float32 and loss.dtype == torch.float64
    assert float(single) == pytest.approx(loss_value, abs=1e-5) and float(low) == pytest.approx(loss_value, abs=0.05)
    torch.manual_seed(5)
    decoder = TransformerDecoder(vocab_size=40, embed_dim=32, num_layers=2, num_heads=4, ffn_dim=64)
    decoder.train()
    ids = torch.tensor([[2, 9, 8, 7, 3, 0, 0], [2, 5, 6, 3, 0, 0, 0], [2, 11, 12, 13, 14, 15, 3]])
    feed, goal = shift_caption_tokens(ids)
    model_logits = decoder(feed, torch.randn(3, 4, 32))
    model_loss = label_smoothed_cross_entropy(model_logits, goal)
    model_loss.backward()
    hand_sum, hand_count = manual_clean_loss(model_logits.detach().double().reshape(-1, 40).tolist(), goal.reshape(-1).tolist(), 0, 0.1)
    assert hand_count == 13 and model_loss.item() == pytest.approx(hand_sum / 13, abs=1e-5)
    assert all(bool(torch.isfinite(parameter.grad).all()) for parameter in decoder.parameters())
    assert float(decoder.token_embedding.weight.grad[0].abs().max()) == 0.0
    assert float(decoder.token_embedding.weight.grad[1:].abs().sum()) > 0.0
    with capsys.disabled():
        print(
            f"\n[M4 clean label smoothing] loss={loss_value:.6f} hand={expected_sum / 7:.6f} "
            f"abs_error={abs(loss_value - expected_sum / 7):.3e} builtin_with_pad={float(builtin_dirty):.6f} "
            f"valid_tokens={valid_tokens}"
        )


def test_optimizer_groups_learning_rates_and_weight_decay():
    torch.manual_seed(2026)
    config = Config().override(enc_lr=1e-5, dec_lr=2e-4)
    encoder, decoder = build_encoder(config), build_decoder(config)
    optimizer = build_optimizer(encoder, decoder, config)
    assert type(optimizer) is torch.optim.AdamW
    assert optimizer.defaults["betas"] == (0.9, 0.999) and optimizer.defaults["eps"] == 1e-8
    groups = {group["name"]: group for group in optimizer.param_groups}
    assert list(groups) == ["encoder_decay", "encoder_no_decay", "decoder_decay", "decoder_no_decay"]
    assert [groups[name]["lr"] for name in groups] == [1e-5, 1e-5, 2e-4, 2e-4]
    assert [groups[name]["weight_decay"] for name in groups] == [0.01, 0.0, 0.01, 0.0]
    assert [len(groups[name]["params"]) for name in groups] == [73, 125, 40, 67]
    assert current_lrs(optimizer) == (1e-5, 2e-4)
    owner = {}
    for name, group in groups.items():
        for parameter in group["params"]:
            assert id(parameter) not in owner
            owner[id(parameter)] = name
    named = [("encoder", name, parameter) for name, parameter in encoder.named_parameters()]
    named += [("decoder", name, parameter) for name, parameter in decoder.named_parameters()]
    assert len(named) == len(owner) == 198 + 107
    assert sum(parameter.numel() for _, _, parameter in named) == 86_090_496 + 39_152_640
    for side, name, parameter in named:
        exempt = name.endswith(".bias") or "norm" in name or name in ("cls_token", "pos_embed", "token_embedding.weight")
        assert owner[id(parameter)] == f"{side}_{'no_decay' if exempt else 'decay'}", name
        if not exempt:
            assert parameter.ndim >= 2 and name.endswith(".weight"), name
    assert owner[id(encoder.patch_embed.proj.weight)] == "encoder_decay" and encoder.patch_embed.proj.weight.ndim == 4
    assert owner[id(encoder.cls_token)] == owner[id(encoder.pos_embed)] == "encoder_no_decay"
    assert decoder.output_proj.weight is decoder.token_embedding.weight
    assert owner[id(decoder.token_embedding.weight)] == "decoder_no_decay"
    assert sum(1 for group in optimizer.param_groups for p in group["params"] if p is decoder.token_embedding.weight) == 1
    for module in list(encoder.modules()) + list(decoder.modules()):
        if isinstance(module, nn.LayerNorm):
            assert owner[id(module.weight)].endswith("no_decay") and owner[id(module.bias)].endswith("no_decay")
    del encoder, decoder, optimizer
    small = Config().override(image_size=32, embed_dim=32, enc_num_layers=2, enc_num_heads=4, dec_num_layers=2, dec_num_heads=4, dec_ffn_dim=64)
    untied_config = small.override(tie_weights=False, out_bias=True)
    untied_encoder, untied_decoder = build_encoder(untied_config), build_decoder(untied_config, vocab_size=50)
    untied = {group["name"]: group for group in build_optimizer(untied_encoder, untied_decoder, untied_config).param_groups}
    assert any(p is untied_decoder.output_proj.weight for p in untied["decoder_decay"]["params"])
    assert any(p is untied_decoder.token_embedding.weight for p in untied["decoder_no_decay"]["params"])
    assert any(p is untied_decoder.output_proj.bias for p in untied["decoder_no_decay"]["params"])
    adam = build_optimizer(untied_encoder, untied_decoder, untied_config.override(optimizer="adam", weight_decay=0.0))
    assert type(adam) is torch.optim.Adam and [group["weight_decay"] for group in adam.param_groups] == [0.0] * 4
    encoder, decoder = build_encoder(small), build_decoder(small, vocab_size=50)
    step_config = small.override(enc_lr=0.1, dec_lr=0.2, weight_decay=0.5)
    optimizer = build_optimizer(encoder, decoder, step_config)
    before = {id(p): p.detach().clone() for group in optimizer.param_groups for p in group["params"]}
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            parameter.grad = torch.zeros_like(parameter)
    optimizer.step()
    for group in optimizer.param_groups:
        factor = 1.0 - group["lr"] * group["weight_decay"]
        expected = {"encoder_decay": 0.95, "encoder_no_decay": 1.0, "decoder_decay": 0.9, "decoder_no_decay": 1.0}
        assert factor == pytest.approx(expected[group["name"]], rel=1e-12)
        for parameter in group["params"]:
            assert torch.allclose(parameter.detach(), before[id(parameter)] * factor, rtol=1e-6, atol=1e-9)
    assert decoder.token_embedding.weight.detach()[0].abs().max().item() == 0.0


def test_lr_schedule_warmup_and_cptr_steps():
    config = Config()
    steps_per_epoch, total_steps = 100, 900
    assert warmup_step_count(total_steps, config) == 45
    assert warmup_step_count(549 * 9, config) == 247 and warmup_step_count(10, config) == 1
    assert warmup_step_count(total_steps, config.override(warmup_ratio=0.0)) == 0
    multipliers = [lr_multiplier(step, total_steps, steps_per_epoch, config) for step in range(total_steps)]
    assert multipliers[0] == pytest.approx(1 / 45) and multipliers[0] > 0
    for step in range(45):
        assert multipliers[step] == pytest.approx((step + 1) / 45)
    assert multipliers[44] == 1.0
    assert all(later > earlier for earlier, later in zip(multipliers[:44], multipliers[1:45]))
    assert set(multipliers[45:700]) == {1.0}
    assert set(multipliers[700:800]) == {0.5} and set(multipliers[800:900]) == {0.25}
    for epoch in range(1, 10):
        expected = {8: 0.5, 9: 0.25}.get(epoch, 1.0)
        assert multipliers[epoch * steps_per_epoch - 1] == expected, epoch
    assert multipliers[699] == 1.0 and multipliers[700] == 0.5 and multipliers[799] == 0.5 and multipliers[800] == 0.25
    assert lr_multiplier(0, total_steps, steps_per_epoch, config.override(warmup_ratio=0.0)) == 1.0
    custom = config.override(lr_decay_epochs=(2,), lr_decay_factor=0.1, warmup_ratio=0.0, epochs=3)
    assert [lr_multiplier(step, 30, 10, custom) for step in (0, 9, 10, 29)] == pytest.approx([1.0, 1.0, 0.1, 0.1])
    real = [lr_multiplier(step, 4941, 549, config) for step in (0, 246, 247, 3842, 3843, 4391, 4392, 4940)]
    assert real == pytest.approx([1 / 247, 1.0, 1.0, 1.0, 0.5, 0.5, 0.25, 0.25])
    rated = config.override(enc_lr=1e-5, dec_lr=3e-5)
    optimizer = build_optimizer(nn.Linear(3, 3), nn.Linear(3, 3), rated)
    scheduler = build_scheduler(optimizer, total_steps, steps_per_epoch, rated)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for step in range(total_steps):
            enc_lr, dec_lr = current_lrs(optimizer)
            assert enc_lr == pytest.approx(1e-5 * multipliers[step], rel=1e-12)
            assert dec_lr == pytest.approx(3e-5 * multipliers[step], rel=1e-12)
            assert all(group["lr"] in (enc_lr, dec_lr) for group in optimizer.param_groups)
            optimizer.step()
            scheduler.step()
    assert scheduler.last_epoch == total_steps
    state = scheduler.state_dict()
    fresh_optimizer = build_optimizer(nn.Linear(3, 3), nn.Linear(3, 3), rated)
    fresh = build_scheduler(fresh_optimizer, total_steps, steps_per_epoch, rated)
    fresh.load_state_dict(state)
    assert fresh.last_epoch == total_steps and fresh.get_last_lr() == scheduler.get_last_lr()


def test_gradient_accumulation_equals_one_large_batch(tmp_path, synthetic, capsys):
    base = small_config(tmp_path, enc_lr=1e-3, dec_lr=1e-3)
    single = base.override(batch_size=4, grad_accum_steps=1)
    split = base.override(batch_size=4, micro_batch_size=2, grad_accum_steps=2)
    assert (single.resolved_micro_batch_size, split.resolved_micro_batch_size) == (4, 2)
    _, val_set = make_datasets(synthetic, base)
    lengths = [len(ids) for ids in val_set.token_ids]
    order = sorted(range(len(lengths)), key=lambda position: lengths[position])
    positions = order[:2] + order[-2:]
    batch = fixed_batch(val_set, positions)
    micro = list(split_micro_batches(batch, 2))
    counts = [int(part["token_ids"][:, 1:].ne(0).sum()) for part in micro]
    assert len(micro) == 2 and counts[0] != counts[1] and sum(counts) == int(batch["token_ids"][:, 1:].ne(0).sum())
    assert micro[0]["token_ids"].size(1) < micro[1]["token_ids"].size(1) == batch["token_ids"].size(1)
    assert [part["images"].size(0) for part in micro] == [2, 2]
    assert [part["images"].size(0) for part in split_micro_batches(batch, 3)] == [3, 1]
    report = {}
    for label, dtype, rate in (("fp32", torch.float32, 3e-5), ("fp64", torch.float64, 1e-3)):
        one = single.override(enc_lr=rate, dec_lr=rate)
        two = split.override(enc_lr=rate, dec_lr=rate)
        reference = tuple(model.to(dtype) for model in small_models(base, synthetic.tokenizer, seed=11))
        twin = tuple(copy.deepcopy(model) for model in reference)
        start = tuple(copy.deepcopy(model) for model in reference)
        typed = {**batch, "images": batch["images"].to(dtype)}
        stats_single = train_step(*reference, build_optimizer(*reference, one), typed, one, CPU)
        stats_split = train_step(*twin, build_optimizer(*twin, two), typed, two, CPU)
        grad_gap = 0.0
        worst = (0.0, "")
        for model_a, model_b in zip(reference, twin):
            for (name, a), (_, b) in zip(model_a.named_parameters(), model_b.named_parameters()):
                grad_gap = max(grad_gap, (a.grad - b.grad).abs().max().item())
                worst = max(worst, ((a.detach() - b.detach()).abs().max().item(), name))
        report[label] = (model_gap(reference, twin), model_gap(reference, start), grad_gap, worst[1], stats_single, stats_split)
        assert stats_single["valid_tokens"] == stats_split["valid_tokens"] == sum(counts)
    gap32, moved32, grad_gap32, worst32, single32, split32 = report["fp32"]
    gap64, moved64, grad_gap64, _, single64, split64 = report["fp64"]
    assert moved32 > 2e-5 and moved64 > 5e-4
    assert gap32 < 1e-5 and grad_gap32 < 1e-6
    assert gap64 < 1e-12 and grad_gap64 < 1e-14
    assert single32["loss"] == pytest.approx(split32["loss"], abs=1e-5)
    assert single64["loss"] == pytest.approx(split64["loss"], abs=1e-12)
    assert single64["grad_norm"] == pytest.approx(split64["grad_norm"], rel=1e-10)
    naive = tuple(model.double() for model in small_models(base, synthetic.tokenizer, seed=11))
    optimizer = build_optimizer(*naive, single)
    optimizer.zero_grad()
    for part in micro:
        loss_sum, tokens = train_module.forward_loss(*naive, part["images"].double(), part["token_ids"], single, CPU)
        (loss_sum / tokens / 2).backward()
    naive_norm = total_grad_norm([p for group in optimizer.param_groups for p in group["params"]])
    assert abs(naive_norm - single64["grad_norm"]) > 1e-6
    with capsys.disabled():
        print(
            f"\n[M4 grad accumulation 2x2 vs 4x1] micro_valid_tokens={counts} "
            f"fp32(lr=3e-5): max_param_gap={gap32:.3e} max_grad_gap={grad_gap32:.3e} param_move={moved32:.3e} "
            f"worst={worst32} | fp64(lr=1e-3): max_param_gap={gap64:.3e} max_grad_gap={grad_gap64:.3e} "
            f"| naive_mean_of_means_grad_norm={naive_norm:.6f} vs token_mean={single64['grad_norm']:.6f}"
        )


def test_grad_clip_and_non_finite_guard(tmp_path, synthetic):
    base = small_config(tmp_path, enc_lr=1e-3, dec_lr=1e-3)
    _, val_set = make_datasets(synthetic, base)
    batch = fixed_batch(val_set, [0, 1, 2, 3])
    seen = {}
    for label, config in (("clipped", base), ("free", base.override(grad_clip=None)), ("tight", base.override(grad_clip=0.01))):
        encoder, decoder = small_models(config, synthetic.tokenizer, seed=21)
        with torch.no_grad():
            decoder.token_embedding.weight.mul_(40.0)
        optimizer = build_optimizer(encoder, decoder, config)
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
        applied = []
        original_step = optimizer.step

        def recording_step(*args, original_step=original_step, parameters=parameters, applied=applied, **kwargs):
            applied.append(total_grad_norm(parameters))
            return original_step(*args, **kwargs)

        optimizer.step = recording_step
        stats = train_step(encoder, decoder, optimizer, batch, config, CPU)
        seen[label] = (stats["grad_norm"], applied[0])
    assert seen["clipped"][0] == pytest.approx(seen["free"][0], rel=1e-6)
    assert seen["tight"][0] == pytest.approx(seen["free"][0], rel=1e-6)
    assert seen["free"][0] > 1.0
    assert seen["free"][1] == pytest.approx(seen["free"][0], rel=1e-6)
    assert seen["clipped"][1] == pytest.approx(1.0, rel=1e-4) and seen["clipped"][1] < seen["clipped"][0]
    assert seen["tight"][1] == pytest.approx(0.01, rel=1e-4)

    encoder, decoder = small_models(base, synthetic.tokenizer, seed=22)
    optimizer = build_optimizer(encoder, decoder, base)
    snapshot = (copy.deepcopy(encoder.state_dict()), copy.deepcopy(decoder.state_dict()))
    poisoned = {**batch, "images": batch["images"].clone()}
    poisoned["images"][2, 0, 5, 5] = float("nan")
    with pytest.raises(RuntimeError) as failure:
        train_step(encoder, decoder, optimizer, poisoned, base, CPU, epoch=3, global_step=7)
    message = str(failure.value)
    assert "non-finite loss" in message and "epoch=3" in message and "global_step=7" in message
    assert f"indices={batch['indices'].tolist()}" in message
    assert states_equal(encoder.state_dict(), snapshot[0]) and states_equal(decoder.state_dict(), snapshot[1])
    assert optimizer.state_dict()["state"] == {}
    infinite = {**batch, "images": batch["images"].clone()}
    infinite["images"][0, 1, 0, 0] = float("inf")
    with pytest.raises(RuntimeError, match="non-finite"):
        train_step(encoder, decoder, optimizer, infinite, base, CPU, epoch=1, global_step=1)
    assert states_equal(encoder.state_dict(), snapshot[0]) and states_equal(decoder.state_dict(), snapshot[1])
    handle = decoder.layers[0].ffn.fc1.weight.register_hook(lambda gradient: gradient * float("nan"))
    with pytest.raises(RuntimeError) as failure:
        train_step(encoder, decoder, optimizer, batch, base, CPU, epoch=2, global_step=9)
    assert "non-finite gradient" in str(failure.value) and "epoch=2" in str(failure.value) and "global_step=9" in str(failure.value)
    assert states_equal(encoder.state_dict(), snapshot[0]) and states_equal(decoder.state_dict(), snapshot[1])
    assert optimizer.state_dict()["state"] == {}
    handle.remove()
    stats = train_step(encoder, decoder, optimizer, batch, base, CPU, epoch=2, global_step=9)
    assert math.isfinite(stats["loss"]) and math.isfinite(stats["grad_norm"])
    assert not states_equal(decoder.state_dict(), snapshot[1]) and optimizer.state_dict()["state"] != {}
    split = base.override(micro_batch_size=2, grad_accum_steps=2)
    encoder, decoder = small_models(split, synthetic.tokenizer, seed=23)
    optimizer = build_optimizer(encoder, decoder, split)
    snapshot = (copy.deepcopy(encoder.state_dict()), copy.deepcopy(decoder.state_dict()))
    late = {**batch, "images": batch["images"].clone()}
    late["images"][3, 2, 1, 1] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite loss"):
        train_step(encoder, decoder, optimizer, late, split, CPU, epoch=1, global_step=4)
    assert states_equal(encoder.state_dict(), snapshot[0]) and states_equal(decoder.state_dict(), snapshot[1])
    assert train_module.autocast_context(base.override(use_bf16=True), CPU).__class__.__name__ == "nullcontext"
    assert train_module.autocast_context(base, torch.device("cuda")).__class__.__name__ == "nullcontext"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bf16 = train_module.autocast_context(base.override(use_bf16=True), torch.device("cuda"))
    assert isinstance(bf16, torch.amp.autocast) and bf16.fast_dtype == torch.bfloat16


def test_single_batch_overfit_and_image_dependence(tmp_path, synthetic, capsys):
    config = small_config(tmp_path, enc_lr=3e-3, dec_lr=3e-3)
    _, val_set = make_datasets(synthetic, config)
    batch = fixed_batch(val_set, [0, 1, 2, 3])
    encoder, decoder = small_models(config, synthetic.tokenizer, seed=31)
    optimizer = build_optimizer(encoder, decoder, config)
    losses = [train_step(encoder, decoder, optimizer, batch, config, CPU, 1, step + 1)["loss"] for step in range(300)]
    assert all(math.isfinite(loss) for loss in losses)
    assert losses[0] > 3.0 and losses[-1] < 0.35 * losses[0] and losses[-1] < 1.5
    assert sum(losses[-20:]) / 20 < sum(losses[:20]) / 20
    assert encoder.training and decoder.training
    encoder.eval()
    decoder.eval()
    captions = caption_images(
        [val_set.records.images[index] for index in batch["indices"].tolist()],
        encoder, decoder, synthetic.tokenizer, config, strategy="greedy",
    )
    truths = [synthetic.tokenizer.decode(row) for row in batch["token_ids"]]
    matches = sum(1 for caption, truth in zip(captions, truths) if caption == truth)
    assert matches >= 3 and len(set(captions)) >= 3
    with torch.no_grad():
        inputs, _ = shift_caption_tokens(batch["token_ids"][:1])
        first = decoder(inputs, encoder(batch["images"][:1]))
        second = decoder(inputs, encoder(batch["images"][1:2]))
    assert float((first - second).abs().max()) > 1e-2
    assert decoder.token_embedding.weight.detach()[0].abs().max().item() == 0.0
    with capsys.disabled():
        print(
            f"\n[M4 single-batch overfit] loss_first={losses[0]:.4f} loss_last={losses[-1]:.4f} "
            f"ratio={losses[-1] / losses[0]:.3f} greedy_exact_matches={matches}/4"
        )


def test_resume_matches_uninterrupted_training(tmp_path, synthetic, capsys):
    def run(name, model_seed, **options):
        config = small_config(tmp_path / name, dec_dropout=0.1, enc_lr=1e-3, dec_lr=1e-3)
        train_set, val_set = make_datasets(synthetic, config)
        encoder, decoder = small_models(config, synthetic.tokenizer, seed=model_seed)
        result = train(
            config, encoder, decoder, train_set, val_set, synthetic.tokenizer, device="cpu", log_fn=None, **options
        )
        return config, result

    full_config, full = run("full", 41)
    half_config, half = run("half", 41, stop_after_epoch=1)
    assert (half["epoch"], half["global_step"], full["epoch"], full["global_step"]) == (1, 4, 2, 8)
    assert sorted(path.name for path in half_config.output_dir.iterdir()) == [
        "best.pt", "epoch_01.pt", "last.pt", "probe_image.png", "probe_trace.json",
    ]
    middle = load_checkpoint(half_config.output_dir / "last.pt")
    assert {"encoder", "decoder", "optimizer", "scheduler", "epoch", "global_step", "best_score",
            "best_metric_name", "history", "config", "rng_state"} <= set(middle)
    assert (middle["epoch"], middle["global_step"], middle["best_metric_name"], middle["kind"]) == (1, 4, "val_loss", "resume")
    assert {"python", "numpy", "torch", "generator"} <= set(middle["rng_state"])
    assert middle["config"] == half_config.to_dict()
    resumed_config = small_config(tmp_path / "half", dec_dropout=0.1, enc_lr=1e-3, dec_lr=1e-3)
    train_set, val_set = make_datasets(synthetic, resumed_config)
    encoder, decoder = small_models(resumed_config, synthetic.tokenizer, seed=977)
    random.seed(5)
    np.random.seed(5)
    resumed = train(
        resumed_config, encoder, decoder, train_set, val_set, synthetic.tokenizer,
        device="cpu", resume_from=half_config.output_dir / "last.pt", log_fn=None,
    )
    assert (resumed["epoch"], resumed["global_step"]) == (2, 8)
    gap = model_gap((full["encoder"], full["decoder"]), (resumed["encoder"], resumed["decoder"]))
    assert gap == 0.0
    assert states_equal(full["encoder"].state_dict(), resumed["encoder"].state_dict())
    assert states_equal(full["decoder"].state_dict(), resumed["decoder"].state_dict())
    assert full["history"]["steps"] == resumed["history"]["steps"] and len(full["history"]["steps"]) == 8
    assert without_seconds(full["history"]["epochs"]) == without_seconds(resumed["history"]["epochs"])
    assert full["history"]["snapshots"] == resumed["history"]["snapshots"] and len(full["history"]["snapshots"]) == 3
    assert (full["best_score"], full["best_metric_name"]) == (resumed["best_score"], resumed["best_metric_name"])
    last_full = load_checkpoint(full_config.output_dir / "last.pt")
    last_resumed = load_checkpoint(half_config.output_dir / "last.pt")
    for key in ("encoder", "decoder", "optimizer", "scheduler", "rng_state"):
        assert states_equal(last_full[key], last_resumed[key]), key
    assert (last_full["epoch"], last_full["global_step"]) == (last_resumed["epoch"], last_resumed["global_step"]) == (2, 8)
    for name in ("best.pt", "epoch_01.pt", "epoch_02.pt"):
        saved_full = load_checkpoint(full_config.output_dir / name)
        saved_resumed = load_checkpoint(half_config.output_dir / name)
        assert states_equal(saved_full["encoder"], saved_resumed["encoder"]), name
        assert states_equal(saved_full["decoder"], saved_resumed["decoder"]), name
        assert saved_full["epoch"] == saved_resumed["epoch"] and saved_full["val_loss"] == saved_resumed["val_loss"]
        assert saved_full["kind"] == "model" and "optimizer" not in saved_full and "rng_state" not in saved_full
    trace_full = json.loads((full_config.output_dir / "probe_trace.json").read_text(encoding="utf-8"))
    trace_resumed = json.loads((half_config.output_dir / "probe_trace.json").read_text(encoding="utf-8"))
    assert trace_full["steps"] == trace_resumed["steps"] and trace_full["snapshots"] == trace_resumed["snapshots"]
    val_losses = {record["epoch"]: record["val_loss"] for record in full["history"]["epochs"] if record["epoch"] > 0}
    best_epoch = min(val_losses, key=val_losses.get)
    best = load_checkpoint(full_config.output_dir / "best.pt")
    assert best["epoch"] == best_epoch and best["val_loss"] == val_losses[best_epoch] == full["best_score"]
    assert full["best_metric_name"] == "val_loss"
    assert [record["is_best"] for record in full["history"]["epochs"]][1] is True

    tampered = dict(middle)
    tampered["rng_state"] = dict(middle["rng_state"])
    tampered["rng_state"]["torch"] = torch.Generator().manual_seed(123).get_state()
    torch.save(tampered, tmp_path / "tampered.pt")
    drift_config = small_config(tmp_path / "drift", dec_dropout=0.1, enc_lr=1e-3, dec_lr=1e-3)
    train_set, val_set = make_datasets(synthetic, drift_config)
    encoder, decoder = small_models(drift_config, synthetic.tokenizer, seed=977)
    drifted = train(
        drift_config, encoder, decoder, train_set, val_set, synthetic.tokenizer,
        device="cpu", resume_from=tmp_path / "tampered.pt", log_fn=None,
    )
    drift = model_gap((full["encoder"], full["decoder"]), (drifted["encoder"], drifted["decoder"]))
    assert drift > 1e-6
    for bad_config, checkpoint in (
        (resumed_config.override(epochs=3), half_config.output_dir / "last.pt"),
        (resumed_config, half_config.output_dir / "best.pt"),
    ):
        train_set, val_set = make_datasets(synthetic, bad_config)
        encoder, decoder = small_models(bad_config, synthetic.tokenizer, seed=1)
        with pytest.raises(ValueError):
            train(
                bad_config.override(output_dir=tmp_path / "rejected"), encoder, decoder, train_set, val_set,
                synthetic.tokenizer, device="cpu", resume_from=checkpoint, log_fn=None,
            )
    with capsys.disabled():
        print(
            f"\n[M4 resume] max_weight_gap_resumed_vs_uninterrupted={gap:.3e} "
            f"max_weight_gap_with_tampered_rng={drift:.3e} steps={len(full['history']['steps'])}"
        )


def test_cross_attention_switch_is_off_by_default_and_rows_sum_to_one():
    torch.manual_seed(51)
    token_ids = torch.tensor([[2, 9, 8, 7, 6, 5], [2, 4, 4, 3, 0, 0]])
    memory = torch.randn(2, 5, 32)
    for pre_norm in (True, False):
        decoder = TransformerDecoder(vocab_size=40, embed_dim=32, num_layers=3, num_heads=4, ffn_dim=64, pre_norm=pre_norm)
        decoder.eval()
        with torch.no_grad():
            plain = decoder(token_ids, memory)
            switched_off = decoder(token_ids, memory, return_cross_attn=False)
            logits, cross_attns = decoder(token_ids, memory, return_cross_attn=True)
        assert isinstance(plain, torch.Tensor) and torch.equal(plain, switched_off) and torch.equal(plain, logits)
        assert isinstance(cross_attns, list) and len(cross_attns) == 3
        for attn in cross_attns:
            assert tuple(attn.shape) == (2, 4, 6, 5) and float(attn.min()) >= 0.0
            assert float((attn.sum(dim=-1) - 1.0).abs().max()) < 1e-5
        assert not torch.equal(cross_attns[0], cross_attns[-1])
        decoder.train()
        torch.manual_seed(1)
        train_plain = decoder(token_ids, memory)
        torch.manual_seed(1)
        train_logits, train_attns = decoder(token_ids, memory, return_cross_attn=True)
        assert torch.equal(train_plain, train_logits) and not torch.equal(train_plain, plain)
        assert all(float((attn.detach().sum(dim=-1) - 1.0).abs().max()) < 1e-5 for attn in train_attns)
        layer = decoder.layers[0]
        assert isinstance(layer, DecoderLayer)
        decoder.eval()
        with torch.no_grad():
            hidden = decoder.embed(token_ids)
            alone = layer(hidden, memory)
            paired, layer_attn = layer(hidden, memory, None, return_cross_attn=True)
        assert torch.equal(alone, paired) and tuple(layer_attn.shape) == (2, 4, 6, 5)
    attention = MultiHeadAttention(32, 4, dropout=0.5)
    attention.train()
    states = torch.randn(2, 3, 32)
    torch.manual_seed(2)
    out = attention(states, memory, memory)
    torch.manual_seed(2)
    out_again, attn = attention(states, memory, memory, return_attn=True)
    attn = attn.detach()
    assert torch.equal(out, out_again) and tuple(attn.shape) == (2, 4, 3, 5)
    assert float((attn.sum(dim=-1) - 1.0).abs().max()) < 1e-5 and float(attn.min()) > 0.0
    q = attention.split_heads(attention.q_proj(states))
    k = attention.split_heads(attention.k_proj(memory))
    expected = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(8), dim=-1)
    assert torch.allclose(attn, expected, atol=1e-7)


def test_training_run_writes_probe_trace_checkpoints_and_calls_eval_fn(trained, synthetic, tmp_path):
    config, result, output_dir = trained.config, trained.result, trained.config.output_dir
    assert sorted(path.name for path in output_dir.iterdir()) == [
        "best.pt", "epoch_01.pt", "epoch_02.pt", "last.pt", "probe_image.png", "probe_trace.json",
    ]
    assert (result["epoch"], result["global_step"], result["steps_per_epoch"], result["total_steps"]) == (2, 8, 4, 8)
    assert len(trained.calls) == 2
    for call in trained.calls:
        assert call["same_models"] and call["same_data"] and call["config"] is config and call["device"] == CPU
    assert (result["best_metric_name"], result["best_score"]) == ("primary_metric", 1.0)
    epochs = result["history"]["epochs"]
    assert [record["epoch"] for record in epochs] == [0, 1, 2]
    assert [record["is_best"] for record in epochs] == [False, True, False]
    assert [record["primary_metric"] for record in epochs] == [None, 1.0, 0.5]
    assert epochs[2]["metrics"] == {"toy_score": 0.5, "calls": 2} and epochs[0]["train_loss"] is None
    assert epochs[2]["val_loss"] < epochs[0]["val_loss"] and epochs[2]["train_loss"] < epochs[1]["train_loss"]
    best = load_checkpoint(output_dir / "best.pt")
    first = load_checkpoint(output_dir / "epoch_01.pt")
    second = load_checkpoint(output_dir / "epoch_02.pt")
    last = load_checkpoint(output_dir / "last.pt")
    assert (best["epoch"], best["primary_metric"], best["best_metric_name"]) == (1, 1.0, "primary_metric")
    assert states_equal(best["encoder"], first["encoder"]) and states_equal(best["decoder"], first["decoder"])
    assert not states_equal(first["decoder"], second["decoder"])
    assert states_equal(second["encoder"], last["encoder"]) and states_equal(second["decoder"], last["decoder"])
    assert states_equal(last["decoder"], trained.decoder.state_dict())
    assert (second["epoch"], second["metrics"], last["best_score"]) == (2, {"toy_score": 0.5, "calls": 2}, 1.0)
    assert set(first) == {"kind", "encoder", "decoder", "config", "epoch", "global_step", "train_loss", "val_loss",
                          "primary_metric", "metrics", "best_score", "best_metric_name", "steps_per_epoch", "total_steps"}
    assert (output_dir / "last.pt").stat().st_size > (output_dir / "epoch_02.pt").stat().st_size

    def reject_constant(name):
        raise AssertionError(f"non-finite JSON constant {name}")

    trace = json.loads((output_dir / "probe_trace.json").read_text(encoding="utf-8"), parse_constant=reject_constant)
    assert set(trace) == {"meta", "steps", "epochs", "snapshots"}
    meta = trace["meta"]
    assert (meta["epochs"], meta["steps_per_epoch"], meta["total_steps"], meta["warmup_steps"]) == (2, 4, 8, 1)
    assert (meta["batch_size"], meta["micro_batch_size"], meta["grad_accum_steps"]) == (4, 2, 2)
    assert (meta["grid_size"], meta["image_size"], meta["patch_size"], meta["probe_image"]) == (2, 32, 16, "probe_image.png")
    assert meta["probe_val_position"] == 0 and meta["probe_index"] == 16 and meta["config"] == config.to_dict()
    assert trace["steps"] == result["history"]["steps"] and trace["epochs"] == epochs
    steps = trace["steps"]
    assert [step["global_step"] for step in steps] == list(range(1, 9))
    assert [step["epoch"] for step in steps] == [1] * 4 + [2] * 4
    for position, step in enumerate(steps):
        expected_lr = 2e-3 * lr_multiplier(position, 8, 4, config)
        assert step["enc_lr"] == pytest.approx(expected_lr) and step["dec_lr"] == pytest.approx(expected_lr)
        assert math.isfinite(step["loss"]) and step["grad_norm"] > 0 and step["valid_tokens"] > 0
    assert steps[-1]["loss"] < steps[0]["loss"]
    snapshots = trace["snapshots"]
    assert [snapshot["epoch"] for snapshot in snapshots] == [0, 1, 2]
    assert [snapshot["global_step"] for snapshot in snapshots] == [0, 4, 8]
    assert snapshots[0]["train_loss"] is None and snapshots[0]["val_loss"] == epochs[0]["val_loss"]
    assert snapshots[2]["train_loss"] == epochs[2]["train_loss"] and snapshots[2]["val_loss"] == epochs[2]["val_loss"]
    sample = trained.val_set[0]
    tokenizer = synthetic.tokenizer
    for snapshot in snapshots:
        assert (snapshot["index"], snapshot["cat"], snapshot["gt_caption"]) == (16, "dish_0", sample["caption"])
        assert snapshot["gt_tokens"] == tokenizer.tokenize(sample["caption"])
        assert snapshot["gt_token_ids"] == sample["token_ids"].tolist()
        assert snapshot["gt_token_ids"][0] == 2 and snapshot["gt_token_ids"][-1] == 3
        assert snapshot["gt_token_ids"][1:-1] == tokenizer.encode(sample["caption"])
        energy = np.array(snapshot["patch_energy_2x2"])
        assert snapshot["grid_size"] == 2 and energy.shape == (2, 2) and float(energy.min()) > 0.0
        assert np.array_equal(energy, np.round(energy, 4))
        for prefix in ("beam", "greedy"):
            ids = snapshot[f"{prefix}_token_ids"]
            assert 5 <= len(ids) <= 12 and not {0, 1, 2, 3} & set(ids)
            assert snapshot[f"{prefix}_tokens"] == [tokenizer.tokenizer.id_to_token(token) for token in ids]
            assert snapshot[f"{prefix}_caption"] == tokenizer.decode(ids)
            assert math.isfinite(snapshot[f"{prefix}_score"]) and isinstance(snapshot[f"{prefix}_finished"], bool)
        for prefix, rows in (("beam", len(snapshot["beam_token_ids"]) + 1), ("gt", len(snapshot["gt_token_ids"]) - 1)):
            grid = np.array(snapshot[f"{prefix}_cross_attn_grid"])
            assert grid.shape == (rows, 2, 2) and float(grid.min()) >= 0.0
            assert np.array_equal(grid, np.round(grid, 4))
            assert float(np.abs(grid.sum(axis=(1, 2)) - 1.0).max()) < 4 * 5e-5 + 1e-9
            sums = np.array(snapshot[f"{prefix}_cross_attn_sums"])
            assert sums.shape == (rows,) and float(np.abs(sums - 1.0).max()) < 1e-5
            assert len(snapshot[f"{prefix}_cross_attn_tokens"]) == rows
            assert snapshot[f"{prefix}_cross_attn_tokens"][-1] == "<eos>"
        assert snapshot["gt_cross_attn_tokens"][:-1] == snapshot["gt_tokens"]
        assert snapshot["beam_cross_attn_tokens"][:-1] == snapshot["beam_tokens"]
    assert snapshots[0]["gt_cross_attn_grid"] != snapshots[2]["gt_cross_attn_grid"]
    assert snapshots[0]["patch_energy_2x2"] != snapshots[2]["patch_energy_2x2"]
    image = Image.open(output_dir / "probe_image.png")
    assert image.mode == "RGB" and image.size == (32, 32)
    resized = build_transform(False, config).transforms[0](load_image(synthetic.records.images[16]))
    assert np.array_equal(np.array(image), np.array(resized))
    encoder, decoder = trained.encoder, trained.decoder
    encoder.train()
    decoder.train()
    for parameter in list(encoder.parameters()) + list(decoder.parameters()):
        parameter.grad = None
    torch.manual_seed(77)
    rng_before = torch.get_rng_state()
    again = capture_probe_snapshot(
        encoder, decoder, sample, tokenizer, config, CPU, 2, 8,
        epochs[2]["train_loss"], epochs[2]["val_loss"], epochs[2]["enc_lr"], epochs[2]["dec_lr"],
    )
    assert again == snapshots[2]
    assert encoder.training and decoder.training and torch.equal(torch.get_rng_state(), rng_before)
    assert all(parameter.grad is None for parameter in list(encoder.parameters()) + list(decoder.parameters()))
    with torch.no_grad():
        encoder.eval()
        memory = encoder(sample["image"].unsqueeze(0))
        encoder.train()
    assert memory.shape == (1, 4, 32)
    assert np.allclose(np.array(again["patch_energy_2x2"]), patch_energy_grid(memory, 2)[0].numpy(), atol=5.1e-5)
    assert np.allclose(np.array(again["patch_energy_2x2"]).reshape(-1), memory[0].norm(dim=-1).numpy(), atol=5.1e-5)
    assert any("epoch 2/2" in line and "val_loss=" in line for line in trained.lines)
    assert any("step 8/8" in line for line in trained.lines) and "epoch 0/2" in trained.lines[0]
    val_loader = train_module.build_dataloader(trained.val_set, config)
    assert evaluate_val_loss(encoder, decoder, val_loader, config, CPU) == epochs[2]["val_loss"]
    assert encoder.training and decoder.training
    total = 0.0
    tokens = 0
    encoder.eval()
    decoder.eval()
    with torch.no_grad():
        for position in range(len(trained.val_set)):
            item = trained.val_set[position]
            inputs, targets = shift_caption_tokens(item["token_ids"].unsqueeze(0))
            loss_sum, count = label_smoothed_cross_entropy(
                decoder(inputs, encoder(item["image"].unsqueeze(0))), targets, return_stats=True
            )
            total += float(loss_sum)
            tokens += count
    assert len(val_loader) == 2 and tokens == sum(len(ids) - 1 for ids in trained.val_set.token_ids)
    assert total / tokens == pytest.approx(epochs[2]["val_loss"], abs=1e-5)

    quiet = small_config(tmp_path, epochs=1, save_all_epochs=False, probe_val_position=None)
    train_set, val_set = make_datasets(synthetic, quiet)
    encoder, decoder = small_models(quiet, tokenizer, seed=5)
    outcome = train(quiet, encoder, decoder, train_set, val_set, tokenizer, device="cpu", log_fn=None)
    assert sorted(path.name for path in quiet.output_dir.iterdir()) == ["best.pt", "last.pt", "probe_trace.json"]
    assert outcome["history"]["snapshots"] == [] and len(outcome["history"]["steps"]) == 4
    quiet_trace = json.loads((quiet.output_dir / "probe_trace.json").read_text(encoding="utf-8"))
    assert quiet_trace["snapshots"] == [] and quiet_trace["meta"]["probe_image"] is None
    assert [record["epoch"] for record in quiet_trace["epochs"]] == [0, 1]


def test_infer_and_main_end_to_end(trained, synthetic, tmp_path, monkeypatch, capsys):
    config, output_dir, tokenizer = trained.config, trained.config.output_dir, synthetic.tokenizer
    tokenizer_path = tokenizer.save(tmp_path / "artifacts" / "tokenizer.json")
    encoder, decoder, loaded_config, meta = load_model_from_checkpoint(output_dir / "best.pt", device="cpu")
    assert not encoder.training and not decoder.training
    assert (meta["kind"], meta["epoch"], meta["best_metric_name"]) == ("model", 1, "primary_metric")
    assert "encoder" not in meta and "decoder" not in meta
    for name in ("image_size", "embed_dim", "enc_num_layers", "dec_num_layers", "dec_ffn_dim", "max_len", "beam_size"):
        assert getattr(loaded_config, name) == getattr(config, name), name
    assert loaded_config.tokenizer_path == Config().tokenizer_path and loaded_config.output_dir == Config().output_dir
    saved = load_checkpoint(output_dir / "best.pt")
    assert states_equal(encoder.state_dict(), saved["encoder"]) and states_equal(decoder.state_dict(), saved["decoder"])
    assert decoder.output_proj.weight is decoder.token_embedding.weight and decoder.vocab_size == tokenizer.vocab_size
    final_encoder, final_decoder, _, final_meta = load_model_from_checkpoint(output_dir / "last.pt", config)
    assert final_meta["kind"] == "resume" and final_meta["epoch"] == 2
    assert states_equal(final_decoder.state_dict(), trained.decoder.state_dict())
    paths = []
    for position in (16, 17, 18):
        path = tmp_path / f"dish_{position}.png"
        synthetic.records.images[position].save(path)
        paths.append(path)
    beam = caption_image(paths[0], final_encoder, final_decoder, tokenizer, config)
    greedy = caption_image(paths[0], final_encoder, final_decoder, tokenizer, config, strategy="greedy")
    assert isinstance(beam, str) and isinstance(greedy, str) and beam and greedy
    last_snapshot = trained.result["history"]["snapshots"][-1]
    assert beam == last_snapshot["beam_caption"] and greedy == last_snapshot["greedy_caption"]
    assert caption_image(synthetic.records.images[16], final_encoder, final_decoder, tokenizer, config) == beam
    assert caption_image(paths[0].read_bytes(), final_encoder, final_decoder, tokenizer, config, device="cpu") == beam
    many = caption_images(paths, final_encoder, final_decoder, tokenizer, config)
    singles = [caption_image(path, final_encoder, final_decoder, tokenizer, config) for path in paths]
    assert many == singles and many[0] == beam
    assert caption_images(paths, final_encoder, final_decoder, tokenizer, config, batch_size=2) == many
    assert caption_images([], final_encoder, final_decoder, tokenizer, config) == []
    trace = caption_image(paths[0], final_encoder, final_decoder, tokenizer, config, return_trace=True)
    assert trace["caption"] == beam and trace["strategy"] == "beam" and len(trace["beams"]) == 3
    assert trace["token_ids"] == last_snapshot["beam_token_ids"] and trace["tokens"] == last_snapshot["beam_tokens"]
    assert trace["cross_attn_grid"] == last_snapshot["beam_cross_attn_grid"]
    assert trace["patch_energy"] == last_snapshot["patch_energy_2x2"] and trace["grid_size"] == 2
    assert all(abs(total - 1.0) < 1e-5 for total in trace["cross_attn_sums"])
    assert len(trace["cross_attn_tokens"]) == len(trace["cross_attn_grid"]) == len(trace["token_ids"]) + 1
    greedy_trace = caption_image(paths[0], final_encoder, final_decoder, tokenizer, config, "greedy", None, True)
    assert greedy_trace["caption"] == greedy and greedy_trace["strategy"] == "greedy" and greedy_trace["beams"] == []
    with pytest.raises(ValueError):
        caption_image(paths[0], final_encoder, final_decoder, tokenizer, config, strategy="sampling")
    final_decoder.train()
    assert caption_image(paths[0], final_encoder, final_decoder, tokenizer, config) == beam and final_decoder.training

    capsys.readouterr()
    arguments = ["infer", "--checkpoint", str(output_dir / "last.pt"), "--tokenizer-path", str(tokenizer_path)]
    for path in paths:
        arguments += ["--image", str(path)]
    printed = main_module.main(arguments + ["--device", "cpu"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert printed == many and lines == [f"{path}\t{caption}" for path, caption in zip(paths, many)]
    greedy_printed = main_module.main(arguments[:7] + ["--strategy", "greedy"])
    assert greedy_printed == [greedy] and capsys.readouterr().out.strip() == f"{paths[0]}\t{greedy}"
    for broken in (["infer", "--image", str(paths[0])], ["infer", "--checkpoint", "x.pt"], ["evaluate"], []):
        with pytest.raises(SystemExit):
            main_module.main(broken)
    capsys.readouterr()

    seen = []

    def fake_datasets(run_config):
        seen.append(run_config)
        train_set, val_set = make_datasets(synthetic, run_config)
        return train_set, val_set, tokenizer

    monkeypatch.setattr(train_module, "build_food500cap_datasets", fake_datasets)
    base = small_config(tmp_path / "cli")
    run_dir = tmp_path / "cli" / "chosen"
    common = ["--no-pretrained", "--device", "cpu", "--output-dir", str(run_dir), "--grad-accum-steps", "2", "--log-every", "0"]
    first = main_module.main(["train", "--stop-after-epoch", "1", "--dec-lr", "1e-3"] + common, base_config=base)
    assert (first["epoch"], first["global_step"], first["output_dir"]) == (1, 4, run_dir)
    assert seen[0].grad_accum_steps == 2 and seen[0].resolved_micro_batch_size == 2 and seen[0].dec_lr == 1e-3
    assert sorted(path.name for path in run_dir.iterdir()) == [
        "best.pt", "epoch_01.pt", "last.pt", "probe_image.png", "probe_trace.json",
    ]
    second = main_module.main(["train", "--resume", "--dec-lr", "1e-3"] + common, base_config=base)
    assert (second["epoch"], second["global_step"]) == (2, 8) and (run_dir / "epoch_02.pt").exists()
    explicit = main_module.main(
        ["train", "--resume", str(run_dir / "last.pt"), "--dec-lr", "1e-3"] + common, base_config=base
    )
    assert (explicit["epoch"], explicit["global_step"]) == (2, 8) and len(explicit["history"]["steps"]) == 8
    out = capsys.readouterr().out
    assert "epoch 0/2" in out and "epoch 1/2" in out and "epoch 2/2" in out and "resumed from" in out
    reloaded = load_model_from_checkpoint(run_dir / "last.pt")
    assert states_equal(reloaded[1].state_dict(), second["decoder"].state_dict())
    cli_caption = main_module.main(
        ["infer", "--checkpoint", str(run_dir / "best.pt"), "--image", str(paths[1]), "--tokenizer-path", str(tokenizer_path)]
    )
    assert len(cli_caption) == 1 and isinstance(cli_caption[0], str)
    capsys.readouterr()


def test_parallel_dataloader_options_and_single_pass_grad_clip(tmp_path, synthetic, monkeypatch):
    config = small_config(tmp_path, enc_lr=1e-3, dec_lr=1e-3)
    train_set, _ = make_datasets(synthetic, config)
    serial = train_module.build_dataloader(train_set, config, num_workers=0)
    assert serial.num_workers == 0 and serial.persistent_workers is False
    parallel = train_module.build_dataloader(train_set, config, num_workers=2, prefetch_factor=3)
    assert parallel.num_workers == 2 and parallel.persistent_workers is True and parallel.prefetch_factor == 3
    parsed = main_module.build_parser().parse_args(["train", "--num-workers", "4", "--prefetch-factor", "3"])
    assert parsed.num_workers == 4 and parsed.prefetch_factor == 3
    encoder, decoder = small_models(config, synthetic.tokenizer, seed=29)
    optimizer = build_optimizer(encoder, decoder, config)
    batch = fixed_batch(train_set, [0, 1, 2, 3])

    def fail_duplicate(_parameters):
        raise AssertionError("total_grad_norm should not run when grad_clip is active")

    monkeypatch.setattr(train_module, "total_grad_norm", fail_duplicate)
    stats = train_step(encoder, decoder, optimizer, batch, config, CPU, epoch=1, global_step=1)
    assert math.isfinite(stats["grad_norm"]) and stats["grad_norm"] > 0.0
    rounded = infer_module.round_nested(torch.tensor([1.23456, 2.34567]), decimals=3)
    assert rounded == [1.235, 2.346]


def test_m4_files_have_no_comments_no_docstrings_and_no_black_box_modules(trained):
    triple_quotes = ('"' * 3, "'" * 3)
    for path in M4_FILES:
        source = path.read_text(encoding="utf-8")
        with open(path, "rb") as handle:
            tokens = list(tokenize.tokenize(handle.readline))
        assert [token.start for token in tokens if token.type == tokenize.COMMENT] == [], path.name
        string_types = {tokenize.STRING, getattr(tokenize, "FSTRING_START", tokenize.STRING)}
        for token in tokens:
            if token.type in string_types:
                assert not token.string.lstrip("rbfuRBFU").startswith(triple_quotes), (path.name, token.start)
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                assert ast.get_docstring(node) is None, (path.name, getattr(node, "name", "module"))
        if path == Path(__file__).resolve():
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in BLACK_BOX_ATTRIBUTES, (path.name, node.attr)
            if isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] != "timm" for alias in node.names), path.name
            if isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "timm", path.name
                if path.name != "decoder.py":
                    assert not {alias.name for alias in node.names} & BLACK_BOX_ATTRIBUTES, path.name
    allowed = (nn.Embedding, nn.Linear, nn.LayerNorm, nn.Dropout, nn.GELU, nn.ModuleList, nn.Conv2d)
    banned = (nn.MultiheadAttention, nn.TransformerDecoder, nn.TransformerDecoderLayer, nn.TransformerEncoder, nn.Transformer)
    for model in (trained.encoder, trained.decoder):
        for module in model.modules():
            assert not isinstance(module, banned), type(module)
            assert type(module).__module__ in ("encoder", "decoder") or isinstance(module, allowed), type(module)
    for module in (train_module, infer_module, main_module):
        assert Path(module.__file__).resolve().parent == REPO_ROOT
    for name in ("train", "load_checkpoint", "save_checkpoint", "capture_probe_snapshot", "evaluate_val_loss"):
        assert callable(getattr(train_module, name))
    for name in ("load_model_from_checkpoint", "caption_image", "caption_images"):
        assert callable(getattr(infer_module, name))

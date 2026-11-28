"""FoodLens 训练主循环：干净 Label Smoothing、AdamW 分组权重衰减、Token 加权梯度累积与探针记录。"""

import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image

from config import Config
from data import (
    CaptionRecords,
    CaptionTokenizer,
    FoodCaptionDataset,
    build_dataloader,
    capture_rng_state,
    find_annotation_mismatches,
    load_split,
    restore_rng_state,
    seed_everything,
)
from decoder import build_decoder, generate
from encoder import build_encoder, load_timm_vit_weights
from infer import (
    SUM_DECIMALS,
    cross_attention_grid,
    describe_hypothesis,
    eval_mode,
    patch_energy_grid,
    resolve_device,
    round_nested,
)

NO_DECAY_NAMES = ("cls_token", "pos_embed")
NO_DECAY_MODULES = (nn.LayerNorm, nn.Embedding)
OPTIMIZER_TYPES = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam}
LAST_CHECKPOINT = "last.pt"
BEST_CHECKPOINT = "best.pt"
PROBE_TRACE = "probe_trace.json"
PROBE_IMAGE = "probe_image.png"


def shift_caption_tokens(token_ids):
    """Teacher-Forcing 右移一位：解码器输入去掉末尾，预测目标去掉开头 <bos>。"""
    return token_ids[:, :-1], token_ids[:, 1:]


def label_smoothed_cross_entropy(logits, targets, pad_id=0, label_smoothing=0.1, return_stats=False):
    """干净标签平滑交叉熵：计算 log_softmax 前将 <pad> 列置为 -inf，杜绝平滑概率漏给填充位。"""
    vocab_size = logits.size(-1)
    flat_logits = logits.reshape(-1, vocab_size)
    if flat_logits.dtype not in (torch.float32, torch.float64):
        flat_logits = flat_logits.float()
    flat_targets = targets.reshape(-1)
    valid = flat_targets.ne(pad_id)
    pad_column = torch.zeros(vocab_size, dtype=torch.bool, device=logits.device)
    pad_column[pad_id] = True
    log_probs = torch.log_softmax(flat_logits[valid].masked_fill(pad_column, float("-inf")), dim=-1)
    nll = -log_probs.gather(1, flat_targets[valid].unsqueeze(1)).squeeze(1)
    smooth = -log_probs.masked_fill(pad_column, 0.0).sum(dim=-1) / (vocab_size - 1)
    loss_sum = ((1.0 - label_smoothing) * nll + label_smoothing * smooth).sum()
    valid_tokens = int(valid.sum())
    if return_stats:
        return loss_sum, valid_tokens
    return loss_sum / max(valid_tokens, 1)


def split_decay_parameters(model, seen=None):
    seen = set() if seen is None else seen
    exempt = {
        id(parameter)
        for module in model.modules()
        if isinstance(module, NO_DECAY_MODULES)
        for parameter in module.parameters(recurse=False)
    }
    decay = []
    no_decay = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or id(parameter) in seen:
            continue
        seen.add(id(parameter))
        leaf = name.rsplit(".", 1)[-1]
        if parameter.ndim < 2 or leaf in NO_DECAY_NAMES or id(parameter) in exempt:
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return decay, no_decay


def build_optimizer(encoder, decoder, config=None):
    """按编码器/解码器与参数维度分组：LayerNorm、bias、Embedding 及位置向量豁免权重衰减。"""
    config = config or Config()
    if config.optimizer not in OPTIMIZER_TYPES:
        raise ValueError(f"unknown optimizer {config.optimizer!r}")
    seen = set()
    groups = []
    for owner, model, lr in (("encoder", encoder, config.enc_lr), ("decoder", decoder, config.dec_lr)):
        decay, no_decay = split_decay_parameters(model, seen)
        for kind, parameters, weight_decay in (("decay", decay, config.weight_decay), ("no_decay", no_decay, 0.0)):
            if parameters:
                groups.append(
                    {"params": parameters, "lr": lr, "weight_decay": weight_decay, "name": f"{owner}_{kind}"}
                )
    return OPTIMIZER_TYPES[config.optimizer](
        groups, lr=config.dec_lr, betas=config.adam_betas, eps=config.adam_eps, weight_decay=config.weight_decay
    )


def warmup_step_count(total_steps, config):
    if config.warmup_ratio <= 0:
        return 0
    return max(1, int(round(total_steps * config.warmup_ratio)))


def lr_multiplier(step, total_steps, steps_per_epoch, config):
    """学习率调度：前 warmup_ratio 线性预热，到达 config.lr_decay_epochs 后按 lr_decay_factor 阶梯衰减。"""
    warmup_steps = warmup_step_count(total_steps, config)
    warmup = (step + 1) / warmup_steps if step < warmup_steps else 1.0
    epoch = step // steps_per_epoch + 1
    passed = sum(1 for decay_epoch in config.lr_decay_epochs if epoch >= decay_epoch)
    return warmup * config.lr_decay_factor**passed


def build_scheduler(optimizer, total_steps, steps_per_epoch, config=None):
    config = config or Config()

    def multiplier(step):
        return lr_multiplier(step, total_steps, steps_per_epoch, config)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def current_lrs(optimizer):
    rates = {}
    for group in optimizer.param_groups:
        rates.setdefault(str(group.get("name", "")).split("_")[0], float(group["lr"]))
    return rates.get("encoder"), rates.get("decoder")


def autocast_context(config, device):
    if config.use_bf16 and torch.device(device).type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def split_micro_batches(batch, micro_batch_size, pad_id=0):
    token_ids = batch["token_ids"]
    for start in range(0, token_ids.size(0), micro_batch_size):
        rows = token_ids[start : start + micro_batch_size]
        width = max(int(rows.ne(pad_id).sum(dim=1).max()), 2)
        yield {"images": batch["images"][start : start + micro_batch_size], "token_ids": rows[:, :width]}


def forward_loss(encoder, decoder, images, token_ids, config, device):
    non_blocking = device.type == "cuda"
    inputs, targets = shift_caption_tokens(token_ids.to(device, non_blocking=non_blocking))
    with autocast_context(config, device):
        logits = decoder(inputs, encoder(images.to(device, non_blocking=non_blocking)))
    return label_smoothed_cross_entropy(logits, targets, config.pad_id, config.label_smoothing, return_stats=True)


def total_grad_norm(parameters):
    norms = [parameter.grad.detach().norm() for parameter in parameters if parameter.grad is not None]
    if not norms:
        return 0.0
    return float(torch.linalg.vector_norm(torch.stack(norms)))


def raise_non_finite(what, epoch, global_step, batch):
    indices = batch["indices"].tolist() if "indices" in batch else []
    raise RuntimeError(f"non-finite {what} at epoch={epoch} global_step={global_step} indices={indices}")


def train_step(encoder, decoder, optimizer, batch, config, device, epoch=0, global_step=0):
    encoder.train()
    decoder.train()
    optimizer.zero_grad(set_to_none=True)
    valid_tokens = int(batch["token_ids"][:, 1:].ne(config.pad_id).sum())
    scale = max(valid_tokens, 1)
    loss_total = 0.0
    for micro in split_micro_batches(batch, config.resolved_micro_batch_size, config.pad_id):
        loss_sum, _ = forward_loss(encoder, decoder, micro["images"], micro["token_ids"], config, device)
        if not bool(torch.isfinite(loss_sum)):
            raise_non_finite("loss", epoch, global_step, batch)
        (loss_sum / scale).backward()
        loss_total += float(loss_sum.detach())
    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    if config.grad_clip is None:
        grad_norm = total_grad_norm(parameters)
        if not math.isfinite(grad_norm):
            raise_non_finite("gradient", epoch, global_step, batch)
    else:
        try:
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(parameters, config.grad_clip, error_if_nonfinite=True)
            )
        except RuntimeError:
            raise_non_finite("gradient", epoch, global_step, batch)
    optimizer.step()
    return {"loss": loss_total / scale, "loss_sum": loss_total, "valid_tokens": valid_tokens, "grad_norm": grad_norm}


def evaluate_val_loss(encoder, decoder, val_loader, config, device):
    loss_total = 0.0
    token_total = 0
    with eval_mode(encoder, decoder):
        for batch in val_loader:
            if batch is None:
                continue
            loss_sum, valid_tokens = forward_loss(
                encoder, decoder, batch["images"], batch["token_ids"], config, device
            )
            loss_total += float(loss_sum)
            token_total += valid_tokens
    return loss_total / max(token_total, 1)


def atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    return path


def save_model_checkpoint(path, encoder, decoder, config, **meta):
    payload = {
        "kind": "model",
        "encoder": encoder.state_dict(),
        "decoder": decoder.state_dict(),
        "config": config.to_dict(),
        **meta,
    }
    return atomic_torch_save(payload, path)


def save_checkpoint(
    path,
    encoder,
    decoder,
    optimizer,
    scheduler,
    epoch,
    global_step,
    best_score,
    best_metric_name,
    history,
    config,
    rng_state,
    **meta,
):
    payload = {
        "kind": "resume",
        "encoder": encoder.state_dict(),
        "decoder": decoder.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "best_score": best_score,
        "best_metric_name": best_metric_name,
        "history": history,
        "config": config.to_dict(),
        "rng_state": rng_state,
        **meta,
    }
    return atomic_torch_save(payload, path)


def apply_checkpoint(payload, encoder=None, decoder=None, optimizer=None, scheduler=None):
    targets = (("encoder", encoder), ("decoder", decoder), ("optimizer", optimizer), ("scheduler", scheduler))
    wanted = [(key, target) for key, target in targets if target is not None]
    missing = [key for key, _ in wanted if key not in payload]
    if missing:
        raise ValueError(f"checkpoint holds no state for {missing}")
    for key, target in wanted:
        target.load_state_dict(payload[key])
    return payload


def load_checkpoint(path, encoder=None, decoder=None, optimizer=None, scheduler=None, map_location="cpu"):
    payload = torch.load(os.fspath(path), map_location=map_location, weights_only=True)
    return apply_checkpoint(payload, encoder, decoder, optimizer, scheduler)


def save_probe_image(sample, config, path):
    mean = torch.tensor(config.mean, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(config.std, dtype=torch.float32).view(3, 1, 1)
    pixels = (sample["image"].detach().cpu().float() * std + mean).clamp(0.0, 1.0)
    array = (pixels * 255.0).round().to(torch.uint8).permute(1, 2, 0).contiguous().numpy()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path, format="PNG")
    return path


def capture_probe_snapshot(
    encoder,
    decoder,
    sample,
    tokenizer,
    config,
    device,
    epoch,
    step,
    train_loss,
    val_loss,
    enc_lr,
    dec_lr,
):
    grid_size = encoder.grid_size
    gt_token_ids = [int(token) for token in sample["token_ids"].tolist()]
    gt_tokens = tokenizer.tokenize(sample["caption"])
    with eval_mode(encoder, decoder):
        memory = encoder(sample["image"].unsqueeze(0).to(device))
        energy = patch_energy_grid(memory, grid_size)[0]
        beam = describe_hypothesis(generate(decoder, memory, config, strategy="beam")[0], tokenizer)
        greedy = describe_hypothesis(generate(decoder, memory, config, strategy="greedy")[0], tokenizer)
        beam_attn = cross_attention_grid(decoder, memory, [config.bos_id] + beam["token_ids"], grid_size)
        gt_attn = cross_attention_grid(decoder, memory, gt_token_ids[:-1], grid_size)
    return {
        "epoch": epoch,
        "global_step": step,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "enc_lr": enc_lr,
        "dec_lr": dec_lr,
        "index": int(sample["index"]),
        "cat": sample["cat"],
        "gt_caption": sample["caption"],
        "gt_tokens": gt_tokens,
        "gt_token_ids": gt_token_ids,
        "grid_size": grid_size,
        f"patch_energy_{grid_size}x{grid_size}": round_nested(energy),
        "beam_caption": beam["caption"],
        "beam_tokens": beam["tokens"],
        "beam_token_ids": beam["token_ids"],
        "beam_score": beam["score"],
        "beam_finished": beam["finished"],
        "greedy_caption": greedy["caption"],
        "greedy_tokens": greedy["tokens"],
        "greedy_token_ids": greedy["token_ids"],
        "greedy_score": greedy["score"],
        "greedy_finished": greedy["finished"],
        "beam_cross_attn_tokens": beam["tokens"] + [config.eos_token],
        "beam_cross_attn_grid": round_nested(beam_attn),
        "beam_cross_attn_sums": round_nested(beam_attn.sum(dim=(1, 2)), SUM_DECIMALS),
        "gt_cross_attn_tokens": gt_tokens + [config.eos_token],
        "gt_cross_attn_grid": round_nested(gt_attn),
        "gt_cross_attn_sums": round_nested(gt_attn.sum(dim=(1, 2)), SUM_DECIMALS),
    }


def write_probe_trace(path, meta, history):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump({"meta": meta, **history}, handle, ensure_ascii=False, allow_nan=False)
    os.replace(temporary, path)
    return path


def build_food500cap_datasets(config=None):
    config = config or Config()
    records = CaptionRecords.from_hf("train", config)
    if Path(config.train_annotation_path).exists():
        reference = CaptionRecords.from_annotation_json(config.train_annotation_path)
        mismatches = find_annotation_mismatches(records, reference)
        if mismatches:
            raise ValueError(f"{len(mismatches)} records differ from {config.train_annotation_path}")
    split = load_split(config.split_path, len(records))
    tokenizer = CaptionTokenizer.load(config.tokenizer_path, config)
    train_dataset = FoodCaptionDataset(records, tokenizer, "train", split["train_indices"], config)
    val_dataset = FoodCaptionDataset(records, tokenizer, "val", split["val_indices"], config)
    return train_dataset, val_dataset, tokenizer


def is_improvement(score, best_score, metric_name):
    if best_score is None:
        return True
    return score < best_score if metric_name == "val_loss" else score > best_score


def train(
    config=None,
    encoder=None,
    decoder=None,
    train_dataset=None,
    val_dataset=None,
    tokenizer=None,
    device=None,
    resume_from=None,
    eval_fn=None,
    pretrained=True,
    stop_after_epoch=None,
    num_workers=0,
    prefetch_factor=None,
    log_every=50,
    log_fn=print,
):
    config = config or Config()
    device = resolve_device(device)

    def emit(message):
        if log_fn is not None:
            log_fn(message)

    seed_everything(config.seed)
    if train_dataset is None or val_dataset is None or tokenizer is None:
        train_dataset, val_dataset, tokenizer = build_food500cap_datasets(config)
    encoder_weights = None
    if encoder is None:
        encoder = build_encoder(config)
        if pretrained and resume_from is None:
            info = load_timm_vit_weights(encoder, config.enc_model_name)
            encoder_weights = {
                key: info[key] for key in ("timm_version", "model_name", "pretrained_tag", "weight_sha256")
            }
    if decoder is None:
        decoder = build_decoder(config, vocab_size=tokenizer.vocab_size)
    encoder.to(device)
    decoder.to(device)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pin_memory = device.type == "cuda"
    train_loader = build_dataloader(
        train_dataset, config, num_workers=num_workers, pin_memory=pin_memory, prefetch_factor=prefetch_factor
    )
    val_loader = build_dataloader(
        val_dataset, config, num_workers=num_workers, pin_memory=pin_memory, prefetch_factor=prefetch_factor
    )
    steps_per_epoch = len(train_loader)
    if steps_per_epoch < 1:
        raise ValueError("the training loader yields no batch")
    total_steps = steps_per_epoch * config.epochs
    optimizer = build_optimizer(encoder, decoder, config)
    scheduler = build_scheduler(optimizer, total_steps, steps_per_epoch, config)
    probe_sample = None
    if config.probe_enabled:
        probe_sample = val_dataset[config.probe_val_position]
        if probe_sample is None:
            raise ValueError(f"probe sample at val position {config.probe_val_position} cannot be loaded")
        if resume_from is None or not (output_dir / PROBE_IMAGE).exists():
            save_probe_image(probe_sample, config, output_dir / PROBE_IMAGE)
    meta = {
        "epochs": config.epochs,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "warmup_steps": warmup_step_count(total_steps, config),
        "batch_size": config.batch_size,
        "micro_batch_size": config.resolved_micro_batch_size,
        "grad_accum_steps": config.grad_accum_steps,
        "image_size": config.image_size,
        "patch_size": config.patch_size,
        "grid_size": encoder.grid_size,
        "beam_size": config.beam_size,
        "probe_val_position": config.probe_val_position if config.probe_enabled else None,
        "probe_index": None if probe_sample is None else int(probe_sample["index"]),
        "probe_image": PROBE_IMAGE if probe_sample is not None else None,
        "encoder_weights": encoder_weights,
        "config": config.to_dict(),
    }
    history = {"steps": [], "epochs": [], "snapshots": []}
    epoch = 0
    global_step = 0
    best_score = None
    best_metric_name = "val_loss" if eval_fn is None else "primary_metric"

    def probe(train_loss, val_loss, enc_lr, dec_lr):
        if probe_sample is None:
            return
        history["snapshots"].append(
            capture_probe_snapshot(
                encoder, decoder, probe_sample, tokenizer, config, device,
                epoch, global_step, train_loss, val_loss, enc_lr, dec_lr,
            )
        )

    if resume_from is not None:
        payload = load_checkpoint(resume_from)
        if "rng_state" not in payload or "history" not in payload:
            raise ValueError(f"{os.fspath(resume_from)!r} is not a resumable checkpoint")
        saved = (payload.get("steps_per_epoch"), payload.get("total_steps"))
        if saved != (steps_per_epoch, total_steps):
            raise ValueError(
                f"checkpoint schedule {saved} differs from the current {(steps_per_epoch, total_steps)}"
            )
        apply_checkpoint(payload, encoder, decoder, optimizer, scheduler)
        epoch = int(payload["epoch"])
        global_step = int(payload["global_step"])
        best_score = payload["best_score"]
        best_metric_name = payload["best_metric_name"]
        history = payload["history"]
        restore_rng_state(payload["rng_state"], train_loader.generator)
        emit(f"resumed from {os.fspath(resume_from)} at epoch {epoch} global_step {global_step}")
    else:
        val_loss = evaluate_val_loss(encoder, decoder, val_loader, config, device)
        enc_lr, dec_lr = current_lrs(optimizer)
        history["epochs"].append(
            {
                "epoch": 0,
                "global_step": 0,
                "train_loss": None,
                "val_loss": val_loss,
                "enc_lr": enc_lr,
                "dec_lr": dec_lr,
                "primary_metric": None,
                "metrics": None,
                "best_metric_name": best_metric_name,
                "best_score": None,
                "is_best": False,
                "seconds": None,
            }
        )
        probe(None, val_loss, enc_lr, dec_lr)
        write_probe_trace(output_dir / PROBE_TRACE, meta, history)
        emit(f"epoch 0/{config.epochs} val_loss={val_loss:.4f} steps_per_epoch={steps_per_epoch}")

    final_epoch = config.epochs if stop_after_epoch is None else min(int(stop_after_epoch), config.epochs)
    while epoch < final_epoch:
        epoch += 1
        started = time.perf_counter()
        loss_total = 0.0
        token_total = 0
        enc_lr, dec_lr = current_lrs(optimizer)
        for batch in train_loader:
            if batch is None:
                continue
            enc_lr, dec_lr = current_lrs(optimizer)
            stats = train_step(encoder, decoder, optimizer, batch, config, device, epoch, global_step + 1)
            scheduler.step()
            global_step += 1
            loss_total += stats["loss_sum"]
            token_total += stats["valid_tokens"]
            history["steps"].append(
                {
                    "global_step": global_step,
                    "epoch": epoch,
                    "loss": stats["loss"],
                    "grad_norm": stats["grad_norm"],
                    "valid_tokens": stats["valid_tokens"],
                    "enc_lr": enc_lr,
                    "dec_lr": dec_lr,
                }
            )
            if log_every and global_step % log_every == 0:
                emit(
                    f"epoch {epoch}/{config.epochs} step {global_step}/{total_steps} "
                    f"loss={stats['loss']:.4f} grad_norm={stats['grad_norm']:.3f} "
                    f"enc_lr={enc_lr:.3e} dec_lr={dec_lr:.3e}"
                )
        train_loss = loss_total / max(token_total, 1)
        val_loss = evaluate_val_loss(encoder, decoder, val_loader, config, device)
        primary_metric = None
        metrics = None
        metric_name = "val_loss"
        score = val_loss
        if eval_fn is not None:
            result = eval_fn(encoder, decoder, val_dataset, tokenizer, config, device)
            primary_metric = float(result["primary_metric"])
            metrics = dict(result.get("metrics") or {})
            metric_name = str(result.get("primary_metric_name", "primary_metric"))
            score = primary_metric
        if metric_name != best_metric_name:
            best_metric_name = metric_name
            best_score = None
        improved = is_improvement(score, best_score, metric_name)
        if improved:
            best_score = score
        seconds = time.perf_counter() - started
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "enc_lr": enc_lr,
            "dec_lr": dec_lr,
            "primary_metric": primary_metric,
            "metrics": metrics,
            "best_metric_name": best_metric_name,
            "best_score": best_score,
            "is_best": improved,
            "seconds": seconds,
        }
        history["epochs"].append(record)
        probe(train_loss, val_loss, enc_lr, dec_lr)
        summary = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "primary_metric": primary_metric,
            "metrics": metrics,
            "best_score": best_score,
            "best_metric_name": best_metric_name,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
        }
        if config.save_all_epochs:
            save_model_checkpoint(output_dir / f"epoch_{epoch:02d}.pt", encoder, decoder, config, **summary)
        if improved:
            save_model_checkpoint(output_dir / BEST_CHECKPOINT, encoder, decoder, config, **summary)
        save_checkpoint(
            output_dir / LAST_CHECKPOINT,
            encoder,
            decoder,
            optimizer,
            scheduler,
            epoch,
            global_step,
            best_score,
            best_metric_name,
            history,
            config,
            capture_rng_state(train_loader.generator),
            train_loss=train_loss,
            val_loss=val_loss,
            primary_metric=primary_metric,
            metrics=metrics,
            steps_per_epoch=steps_per_epoch,
            total_steps=total_steps,
        )
        write_probe_trace(output_dir / PROBE_TRACE, meta, history)
        emit(
            f"epoch {epoch}/{config.epochs} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"{best_metric_name}_best={best_score:.4f}{' *' if improved else ''} {seconds:.1f}s"
        )
    return {
        "encoder": encoder,
        "decoder": decoder,
        "history": history,
        "epoch": epoch,
        "global_step": global_step,
        "best_score": best_score,
        "best_metric_name": best_metric_name,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "output_dir": output_dir,
    }

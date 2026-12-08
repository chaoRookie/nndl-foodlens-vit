import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from task2.config import Task2Config
from task2.data import (
    IngredientVocab,
    PAD_ID,
    Seq2SeqJsonTokenizer,
    TOP_NUMERIC_KEYS,
    atomic_write_json,
    build_task2_dataloader,
    build_task2_datasets,
    load_split_task2,
    seed_everything_task2,
)
from task2.metrics import evaluate_predictions, save_eval_artifacts
from task2.model import build_task2_model
from train import label_smoothed_cross_entropy

NO_DECAY_NAMES = ("cls_token", "pos_embed", "spatial_gate", "global_gate")
NO_DECAY_MODULES = (nn.LayerNorm, nn.GroupNorm, nn.Embedding)


def resolve_device(device=None):
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_context(device, amp_dtype):
    if device.type != "cuda" or amp_dtype == "none":
        return nullcontext()
    if amp_dtype == "bf16":
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    if amp_dtype == "fp16":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    raise ValueError(f"unsupported amp_dtype {amp_dtype!r}")


def split_task2_decay_parameters(module, seen=None):
    seen = set() if seen is None else seen
    exempt = {
        id(p)
        for m in module.modules()
        if isinstance(m, NO_DECAY_MODULES)
        for p in m.parameters(recurse=False)
    }
    decay = []
    no_decay = []
    for name, param in module.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        leaf = name.rsplit(".", 1)[-1]
        if param.ndim < 2 or leaf in NO_DECAY_NAMES or id(param) in exempt:
            no_decay.append(param)
        else:
            decay.append(param)
    return decay, no_decay


def build_task2_optimizer(model, config):
    seen = set()
    groups = []
    enc_decay, enc_no_decay = split_task2_decay_parameters(model.encoder, seen)
    for kind, params, wd in (("decay", enc_decay, config.weight_decay), ("no_decay", enc_no_decay, 0.0)):
        if params:
            groups.append({"params": params, "lr": config.enc_lr, "weight_decay": wd, "name": f"encoder_{kind}"})

    other_decay, other_no_decay = split_task2_decay_parameters(model, seen)
    for kind, params, wd in (("decay", other_decay, config.weight_decay), ("no_decay", other_no_decay, 0.0)):
        if params:
            groups.append({"params": params, "lr": config.dec_lr, "weight_decay": wd, "name": f"other_{kind}"})

    return torch.optim.AdamW(
        groups,
        lr=config.dec_lr,
        betas=tuple(config.adam_betas),
        eps=config.adam_eps,
        weight_decay=config.weight_decay,
    )


def build_cosine_warmup_scheduler(optimizer, total_steps, config):
    warmup_steps = max(1, int(round(total_steps * config.warmup_ratio))) if config.warmup_ratio > 0 else 0
    total = max(int(total_steps), 1)
    lambdas = []
    for group in optimizer.param_groups:
        base_lr = max(float(group["lr"]), 1e-12)
        min_ratio = min(1.0, float(config.min_lr) / base_lr)

        def make_fn(mr):
            def lr_fn(step):
                if warmup_steps > 0 and step < warmup_steps:
                    return float(step + 1) / float(warmup_steps)
                denom = max(total - warmup_steps, 1)
                progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                return mr + (1.0 - mr) * cosine

            return lr_fn

        lambdas.append(make_fn(min_ratio))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambdas)


def compute_b2_loss(outputs, batch, config):
    token_ids = batch["token_ids"]
    dec_target = token_ids[:, 1:]
    loss_name = label_smoothed_cross_entropy(
        outputs["name_logits"],
        dec_target,
        pad_id=PAD_ID,
        label_smoothing=config.label_smoothing,
    )

    item_mask = batch["item_weight_mask"]
    item_target_log = torch.log1p(batch["item_weight_targets"].clamp(min=0.0))
    if item_mask.any():
        loss_item = F.smooth_l1_loss(
            outputs["item_weight_log"].float()[item_mask],
            item_target_log.float()[item_mask],
            beta=config.huber_beta,
        )
    else:
        loss_item = outputs["item_weight_log"].sum() * 0.0

    global_target_log = torch.log1p(batch["global_targets"].clamp(min=0.0))
    loss_global = F.smooth_l1_loss(
        outputs["global_log"].float(),
        global_target_log.float(),
        beta=config.huber_beta,
    )
    total = (
        config.lambda_name * loss_name
        + config.lambda_item * loss_item
        + config.lambda_global * loss_global
    )
    return {
        "loss": total,
        "loss_name": loss_name,
        "loss_item": loss_item,
        "loss_global": loss_global,
    }


def compute_seq2seq_loss(outputs, batch, config):
    dec_target = batch["token_ids"][:, 1:]
    loss_name = label_smoothed_cross_entropy(
        outputs["name_logits"],
        dec_target,
        pad_id=PAD_ID,
        label_smoothing=config.label_smoothing,
    )
    zero = loss_name.detach() * 0.0
    return {
        "loss": loss_name,
        "loss_name": loss_name,
        "loss_item": zero,
        "loss_global": zero,
    }


def move_batch_to_device(batch, device):
    moved = dict(batch)
    for key in (
        "images",
        "aux_map",
        "global_geo",
        "token_ids",
        "item_weight_targets",
        "item_weight_mask",
        "global_targets",
    ):
        if moved.get(key) is not None:
            moved[key] = moved[key].to(device, non_blocking=True)
    return moved


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)
    return path


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


@torch.no_grad()
def evaluate_validation(
    model,
    val_loader,
    val_records,
    split_payload,
    config,
    device,
    vocab=None,
    seq2seq_tokenizer=None,
    compute_text_metrics=False,
    use_ptb=True,
):
    model.eval()
    loss_sums = {"loss": 0.0, "loss_name": 0.0, "loss_item": 0.0, "loss_global": 0.0}
    n_batches = 0
    prediction_entries = {}
    gate_stats_last = {"spatial_gate_abs_mean": 0.0, "global_gate_abs_mean": 0.0}

    for batch in val_loader:
        batch_dev = move_batch_to_device(batch, device)
        dec_in = batch_dev["token_ids"][:, :-1]
        with autocast_context(device, config.amp_dtype):
            outputs = model(
                batch_dev["images"],
                dec_in,
                aux_map=batch_dev["aux_map"],
                global_geo=batch_dev["global_geo"],
            )
            losses = (
                compute_seq2seq_loss(outputs, batch_dev, config)
                if config.arch == "seq2seq"
                else compute_b2_loss(outputs, batch_dev, config)
            )
        for k in loss_sums:
            loss_sums[k] += float(losses[k].item())
        n_batches += 1

        if config.arch == "seq2seq":
            preds = model.predict(
                batch_dev["images"],
                seq2seq_tokenizer,
                max_len=config.seq2seq_max_len,
            )
        else:
            preds = model.predict(
                batch_dev["images"],
                vocab,
                aux_map=batch_dev["aux_map"],
                global_geo=batch_dev["global_geo"],
                min_items=config.min_items,
                max_items=config.max_items,
            )
            if preds and "gate_stats" in preds[0]:
                gate_stats_last = preds[0]["gate_stats"]

        for dish_id, pred in zip(batch["dish_ids"], preds):
            entry = {"dish_id": dish_id, "prediction_text": pred["prediction_text"]}
            if "prediction_json" in pred:
                entry["prediction_json"] = pred["prediction_json"]
            prediction_entries[dish_id] = entry

    avg_losses = {k: (v / max(n_batches, 1)) for k, v in loss_sums.items()}
    summary, slices, qual = evaluate_predictions(
        val_records,
        prediction_entries,
        split_payload,
        split_name="val",
        compute_text_metrics=compute_text_metrics,
        use_ptb=use_ptb,
    )
    return avg_losses, summary, slices, qual, prediction_entries, gate_stats_last


def build_probe_entry(epoch, probe_dish_id, gt_target, pred_entry, gate_stats):
    pred_json = pred_entry.get("prediction_json")
    errors = None
    if pred_json is not None:
        errors = {
            k: round(float(pred_json[k]) - float(gt_target[k]), 2)
            for k in TOP_NUMERIC_KEYS
        }
    return {
        "epoch": int(epoch),
        "dish_id": probe_dish_id,
        "gt": gt_target,
        "pred_text": pred_entry.get("prediction_text"),
        "pred_json": pred_json,
        "numeric_errors": errors,
        "gate_stats": gate_stats,
    }


def write_predictions_jsonl(path, dish_ids, prediction_entries):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        for did in dish_ids:
            row = prediction_entries[did]
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)
    return path


def train_task2(config, device=None, resume=True, probe_index=0):
    seed_everything_task2(config.seed)
    dev = resolve_device(device)
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_path = config.resolve_path(config.split_path)
    split_payload = load_split_task2(split_path, data_root=config.data_root, verify_hashes=True)

    vocab = None
    seq2seq_tokenizer = None
    if config.arch == "seq2seq":
        seq2seq_tokenizer = Seq2SeqJsonTokenizer.load(config.resolve_path(config.seq2seq_vocab_path))
        vocab_size = len(seq2seq_tokenizer)
    else:
        vocab = IngredientVocab.load(config.resolve_path(config.vocab_path))
        vocab_size = len(vocab)

    train_ds, val_ds, _ = build_task2_datasets(
        config,
        split_payload=split_payload,
        vocab=vocab,
        seq2seq_tokenizer=seq2seq_tokenizer,
        include_test=False,
    )
    train_loader = build_task2_dataloader(train_ds, config, is_train=True)
    val_loader = build_task2_dataloader(val_ds, config, is_train=False)

    model, init_report = build_task2_model(config, vocab_size=vocab_size, initialize_weights=True)
    model.to(dev)
    param_counts = count_parameters(model)

    optimizer = build_task2_optimizer(model, config)
    steps_per_epoch = max(len(train_loader), 1)
    total_steps = steps_per_epoch * config.epochs
    scheduler = build_cosine_warmup_scheduler(optimizer, total_steps, config)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and config.amp_dtype == "fp16"))

    start_epoch = 1
    best_f1 = -1.0
    best_mse = float("inf")
    best_f1_epoch = 0
    best_mse_epoch = 0
    no_improve_epochs = 0
    history = []
    probe_trace = []

    last_ckpt_path = out_dir / "last.pt"
    if resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_f1 = float(ckpt.get("best_f1", -1.0))
        best_mse = float(ckpt.get("best_mse", float("inf")))
        best_f1_epoch = int(ckpt.get("best_f1_epoch", 0))
        best_mse_epoch = int(ckpt.get("best_mse_epoch", 0))
        no_improve_epochs = int(ckpt.get("no_improve_epochs", 0))
        history = list(ckpt.get("history", []))
        probe_file = out_dir / "probe_trace_task2.json"
        if probe_file.exists():
            probe_trace = json.loads(probe_file.read_text(encoding="utf-8"))

    probe_rec = val_ds.records[min(probe_index, len(val_ds.records) - 1)]
    probe_dish_id = probe_rec["dish_id"]
    val_dish_ids = [r["dish_id"] for r in val_ds.records]

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t_train_start = time.perf_counter()
    for epoch in range(start_epoch, config.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        tr_sums = {"loss": 0.0, "loss_name": 0.0, "loss_item": 0.0, "loss_global": 0.0}
        tr_steps = 0

        for batch in train_loader:
            batch_dev = move_batch_to_device(batch, dev)
            dec_in = batch_dev["token_ids"][:, :-1]
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(dev, config.amp_dtype):
                outputs = model(
                    batch_dev["images"],
                    dec_in,
                    aux_map=batch_dev["aux_map"],
                    global_geo=batch_dev["global_geo"],
                )
                losses = (
                    compute_seq2seq_loss(outputs, batch_dev, config)
                    if config.arch == "seq2seq"
                    else compute_b2_loss(outputs, batch_dev, config)
                )
            loss = losses["loss"]
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
                optimizer.step()
            scheduler.step()

            for k in tr_sums:
                tr_sums[k] += float(losses[k].item())
            tr_steps += 1

        tr_avg = {k: v / max(tr_steps, 1) for k, v in tr_sums.items()}
        val_losses, val_summary, val_slices, val_qual, val_preds, gate_stats = evaluate_validation(
            model,
            val_loader,
            val_ds.records,
            split_payload,
            config,
            dev,
            vocab=vocab,
            seq2seq_tokenizer=seq2seq_tokenizer,
            compute_text_metrics=config.eval_text_metrics_during_train,
            use_ptb=True,
        )

        primary = val_summary["primary_valid_only"]
        penalized = val_summary["penalized_full_set"]
        sel_f1 = float(penalized["micro_f1"]) if primary["valid_json_rate"] < 1.0 else float(primary["micro_f1"])
        sel_mse = (
            float(penalized["normalized_mean_mse"])
            if primary["valid_json_rate"] < 1.0
            else float(primary["normalized_mean_mse"])
        )

        improved = False
        saved_tags = []
        ckpt_base = {
            "epoch": epoch,
            "config": config.to_dict(),
            "vocab_size": vocab_size,
            "model_state_dict": model.state_dict(),
            "val_summary": val_summary,
            "gate_stats": gate_stats,
            "param_counts": param_counts,
        }

        if sel_f1 > best_f1:
            best_f1 = sel_f1
            best_f1_epoch = epoch
            improved = True
            saved_tags.append("best_f1")
            save_checkpoint(out_dir / "best_f1.pt", ckpt_base)
            write_predictions_jsonl(out_dir / "val_predictions_best_f1.jsonl", val_dish_ids, val_preds)

        if math.isfinite(sel_mse) and sel_mse < best_mse:
            best_mse = sel_mse
            best_mse_epoch = epoch
            improved = True
            saved_tags.append("best_mse")
            save_checkpoint(out_dir / "best_mse.pt", ckpt_base)
            write_predictions_jsonl(out_dir / "val_predictions_best_mse.jsonl", val_dish_ids, val_preds)

        if improved:
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        ep_sec = time.perf_counter() - t_ep
        peak_mem_mb = (
            float(torch.cuda.max_memory_allocated(dev) / (1024 * 1024)) if dev.type == "cuda" else 0.0
        )

        rec = {
            "epoch": epoch,
            "epoch_sec": round(ep_sec, 2),
            "peak_vram_mb": round(peak_mem_mb, 1),
            "lrs": [round(g["lr"], 8) for g in optimizer.param_groups],
            "train": {k: round(v, 5) for k, v in tr_avg.items()},
            "val_loss": {k: round(v, 5) for k, v in val_losses.items()},
            "val_primary": {
                "valid_json_rate": round(primary["valid_json_rate"], 4),
                "schema_complete_rate": round(primary["schema_complete_rate"], 4),
                "micro_f1": round(primary["micro_f1"], 4),
                "sample_avg_f1": round(primary["sample_avg_f1"], 4),
                "raw_mean_mse": round(primary["raw_mean_mse"], 2) if math.isfinite(primary["raw_mean_mse"]) else None,
                "normalized_mean_mse": round(primary["normalized_mean_mse"], 4)
                if math.isfinite(primary["normalized_mean_mse"])
                else None,
                "matched_item_weight_mae": round(primary["matched_item_weight_mae"], 2)
                if math.isfinite(primary["matched_item_weight_mae"])
                else None,
            },
            "val_penalized": {
                "micro_f1": round(penalized["micro_f1"], 4),
                "normalized_mean_mse": round(penalized["normalized_mean_mse"], 4)
                if math.isfinite(penalized["normalized_mean_mse"])
                else None,
            },
            "gate_stats": gate_stats,
            "saved": saved_tags,
            "no_improve_epochs": no_improve_epochs,
        }
        history.append(rec)
        probe_trace.append(
            build_probe_entry(epoch, probe_dish_id, probe_rec["target"], val_preds[probe_dish_id], gate_stats)
        )

        last_payload = dict(ckpt_base)
        last_payload.update(
            {
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else None,
                "best_f1": best_f1,
                "best_mse": best_mse,
                "best_f1_epoch": best_f1_epoch,
                "best_mse_epoch": best_mse_epoch,
                "no_improve_epochs": no_improve_epochs,
                "history": history,
            }
        )
        save_checkpoint(last_ckpt_path, last_payload)
        atomic_write_json(out_dir / "train_history.json", history)
        atomic_write_json(out_dir / "probe_trace_task2.json", probe_trace)
        save_eval_artifacts(out_dir / "eval_last", val_summary, val_slices, val_qual)

        print(
            f"[T2 ep {epoch:02d}/{config.epochs}] "
            f"tr={tr_avg['loss']:.4f} val={val_losses['loss']:.4f} "
            f"valid={primary['valid_json_rate']:.3f} "
            f"f1={primary['micro_f1']:.4f} "
            f"nmse={primary['normalized_mean_mse']:.4f} "
            f"im_mae={primary['matched_item_weight_mae']:.2f} "
            f"t={ep_sec:.1f}s saved={saved_tags}",
            flush=True,
        )

        if config.early_stop_patience > 0 and no_improve_epochs >= config.early_stop_patience:
            print(
                f"[T2] Early stopping at epoch {epoch} (patience={config.early_stop_patience})",
                flush=True,
            )
            break

    total_sec = time.perf_counter() - t_train_start
    run_meta = {
        "config": config.to_dict(),
        "init_report": init_report,
        "param_counts": param_counts,
        "device": str(dev),
        "total_train_sec": round(total_sec, 2),
        "epochs_completed": len(history),
        "best_f1": best_f1,
        "best_f1_epoch": best_f1_epoch,
        "best_mse": best_mse,
        "best_mse_epoch": best_mse_epoch,
        "peak_vram_mb": round(
            float(torch.cuda.max_memory_allocated(dev) / (1024 * 1024)) if dev.type == "cuda" else 0.0,
            1,
        ),
    }
    atomic_write_json(out_dir / "run_meta.json", run_meta)
    return run_meta

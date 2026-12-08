import json

import numpy as np
import pytest
import torch
from PIL import Image

from task2.config import Task2Config
from task2.data import (
    IngredientVocab,
    TOP_NUMERIC_KEYS,
    build_split_task2,
    canonicalize_target_dict,
    serialize_canonical_json,
)
from task2.infer import predict_split
from task2.model import FoodLensTask2B2Model
from task2.train import (
    build_cosine_warmup_scheduler,
    build_task2_optimizer,
    train_task2,
)


def _setup_mini_project(tmp_path):
    for sp in ("train", "val", "test"):
        (tmp_path / "annotations").mkdir(parents=True, exist_ok=True)
        (tmp_path / "images" / sp).mkdir(parents=True, exist_ok=True)

    def mk(did, sp, items, vals, color):
        img = Image.fromarray(np.full((120, 160, 3), color, dtype=np.uint8), mode="RGB")
        rel = f"images/{sp}/{did}.png"
        img.save(tmp_path / rel)
        t = {"items": items}
        for k, v in zip(TOP_NUMERIC_KEYS, vals):
            t[k] = v
        c = canonicalize_target_dict(t, sort_items=True)
        return {
            "schema_version": "nutrition5k-student-v1",
            "dish_id": did,
            "image": rel,
            "split": sp,
            "target": c,
            "target_text": serialize_canonical_json(c),
            "metadata": {"visible_item_mass_coverage": 1.0},
        }

    train_recs = [
        mk(f"tr_{i}", "train", [{"name": "rice", "weight_g": 100.0 + i}, {"name": "egg", "weight_g": 40.0}], [140.0 + i, 210.0, 12.0, 6.0, 25.0], 80 + i * 10)
        for i in range(6)
    ]
    val_recs = [
        mk(f"va_{i}", "val", [{"name": "rice", "weight_g": 95.0}], [95.0, 130.0, 3.0, 0.5, 28.0], 110 + i * 10)
        for i in range(2)
    ]
    test_recs = [
        mk("te_0", "test", [{"name": "egg", "weight_g": 50.0}], [50.0, 75.0, 6.0, 5.0, 0.5], 140)
    ]
    for sp, recs in (("train", train_recs), ("val", val_recs), ("test", test_recs)):
        with open(tmp_path / "annotations" / f"{sp}.jsonl", "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")

    split_path = tmp_path / "split_task2.json"
    vocab_path = tmp_path / "vocab_task2.json"
    build_split_task2(tmp_path, output_path=split_path, excluded_train_ids=(), verify_images=True)
    vocab = IngredientVocab.build_from_records(train_recs)
    vocab.save(vocab_path)
    return split_path, vocab_path


def test_optimizer_groups_and_cosine_warmup():
    cfg = Task2Config(
        image_size=64,
        patch_size=16,
        embed_dim=64,
        enc_num_layers=2,
        enc_num_heads=4,
        dec_num_layers=2,
        dec_num_heads=4,
        dec_ffn_dim=128,
        use_sam=True,
        vit_pretrained=False,
        enc_lr=3e-5,
        dec_lr=3e-4,
        min_lr=1e-6,
        warmup_ratio=0.1,
    )
    model = FoodLensTask2B2Model(cfg, vocab_size=12)
    opt = build_task2_optimizer(model, cfg)
    names = {g["name"]: g for g in opt.param_groups}
    assert names["encoder_decay"]["lr"] == 3e-5
    assert names["encoder_no_decay"]["weight_decay"] == 0.0
    assert names["other_decay"]["lr"] == 3e-4
    assert names["other_no_decay"]["weight_decay"] == 0.0
    no_decay_ids = {id(p) for g in opt.param_groups if g["weight_decay"] == 0.0 for p in g["params"]}
    assert id(model.fusion.spatial_gate) in no_decay_ids
    assert id(model.fusion.global_gate) in no_decay_ids

    sched = build_cosine_warmup_scheduler(opt, total_steps=20, config=cfg)
    lrs = []
    for _ in range(20):
        lrs.append(opt.param_groups[2]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] < lrs[1]
    assert lrs[-1] <= lrs[2]


def test_train_smoke_resume_and_test_seal(tmp_path):
    split_path, vocab_path = _setup_mini_project(tmp_path)
    out_dir = tmp_path / "run_smoke"
    cfg = Task2Config(
        data_root=str(tmp_path),
        split_path=str(split_path),
        vocab_path=str(vocab_path),
        output_dir=str(out_dir),
        image_size=64,
        patch_size=16,
        embed_dim=64,
        enc_num_layers=2,
        enc_num_heads=4,
        dec_num_layers=2,
        dec_num_heads=4,
        dec_ffn_dim=128,
        item_head_hidden=32,
        global_head_hidden=64,
        vit_pretrained=False,
        exclude_outliers=False,
        batch_size=2,
        num_workers=0,
        epochs=1,
        amp_dtype="none",
        eval_text_metrics_during_train=False,
    )
    meta1 = train_task2(cfg, device="cpu", resume=False)
    assert meta1["epochs_completed"] == 1
    assert (out_dir / "best_f1.pt").exists()
    assert (out_dir / "best_mse.pt").exists()
    assert (out_dir / "last.pt").exists()
    assert (out_dir / "probe_trace_task2.json").exists()

    cfg.epochs = 2
    meta2 = train_task2(cfg, device="cpu", resume=True)
    assert meta2["epochs_completed"] == 2

    with pytest.raises(PermissionError):
        predict_split(out_dir / "best_mse.pt", split="test", data_root=str(tmp_path), device="cpu")

    preds, summary = predict_split(
        out_dir / "best_mse.pt",
        split="val",
        out_pred_path=out_dir / "val_pred.jsonl",
        out_eval_dir=out_dir / "val_eval",
        data_root=str(tmp_path),
        device="cpu",
        compute_text_metrics=False,
    )
    assert len(preds) == 2
    assert summary["primary_valid_only"]["valid_json_rate"] == 1.0

import json
from pathlib import Path

import torch

from task2.config import Task2Config
from task2.data import (
    GeoFeatureStore,
    IngredientVocab,
    NutritionTask2Dataset,
    Seq2SeqJsonTokenizer,
    build_task2_dataloader,
    load_jsonl_records,
    load_split_task2,
)
from task2.metrics import evaluate_predictions, save_eval_artifacts
from task2.model import build_task2_model
from task2.train import move_batch_to_device, resolve_device, write_predictions_jsonl


def load_task2_checkpoint(checkpoint_path, device=None, override_data_root=None, override_geo_dir=None):
    dev = resolve_device(device)
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    config = Task2Config.from_dict(ckpt["config"])
    if override_data_root:
        config.data_root = str(override_data_root)
    if override_geo_dir is not None:
        config.geo_feature_dir = str(override_geo_dir)
    vocab_size = int(ckpt["vocab_size"])
    model, _ = build_task2_model(config, vocab_size=vocab_size, initialize_weights=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(dev)
    model.eval()
    return model, config, ckpt


@torch.no_grad()
def predict_split(
    checkpoint_path,
    split="val",
    out_pred_path=None,
    out_eval_dir=None,
    data_root=None,
    geo_feature_dir=None,
    device=None,
    allow_test_unseal=False,
    compute_text_metrics=True,
    use_ptb=True,
    batch_size=None,
):
    if split == "test" and not allow_test_unseal:
        raise PermissionError(
            "official test split is sealed; pass allow_test_unseal=True only after T2-M6 approval"
        )
    dev = resolve_device(device)
    model, config, _ = load_task2_checkpoint(
        checkpoint_path,
        device=dev,
        override_data_root=data_root,
        override_geo_dir=geo_feature_dir,
    )
    if batch_size is not None:
        config.batch_size = int(batch_size)

    vocab = None
    seq2seq_tokenizer = None
    if config.arch == "seq2seq":
        seq2seq_tokenizer = Seq2SeqJsonTokenizer.load(config.resolve_path(config.seq2seq_vocab_path))
    else:
        vocab = IngredientVocab.load(config.resolve_path(config.vocab_path))

    records = load_jsonl_records(config.data_root, split)
    geo_store = None
    if config.use_fusion():
        geo_store = GeoFeatureStore(config.geo_feature_dir, use_sam=config.use_sam, use_da2=config.use_da2)

    ds = NutritionTask2Dataset(
        records,
        config.data_root,
        config,
        vocab=vocab,
        seq2seq_tokenizer=seq2seq_tokenizer,
        is_train=False,
        geo_store=geo_store,
    )
    loader = build_task2_dataloader(ds, config, is_train=False)

    prediction_entries = {}
    for batch in loader:
        batch_dev = move_batch_to_device(batch, dev)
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
        for dish_id, pred in zip(batch["dish_ids"], preds):
            entry = {"dish_id": dish_id, "prediction_text": pred["prediction_text"]}
            if "prediction_json" in pred:
                entry["prediction_json"] = pred["prediction_json"]
            prediction_entries[dish_id] = entry

    dish_ids = [rec["dish_id"] for rec in records]
    if out_pred_path is not None:
        write_predictions_jsonl(out_pred_path, dish_ids, prediction_entries)

    summary = None
    if out_eval_dir is not None:
        split_payload = load_split_task2(
            config.resolve_path(config.split_path),
            data_root=config.data_root,
            verify_hashes=True,
        )
        summary, slices, qual = evaluate_predictions(
            records,
            prediction_entries,
            split_payload,
            split_name=split,
            compute_text_metrics=compute_text_metrics,
            use_ptb=use_ptb,
        )
        save_eval_artifacts(out_eval_dir, summary, slices, qual)

    return prediction_entries, summary

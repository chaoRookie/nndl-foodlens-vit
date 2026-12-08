import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from task2.config import Task2Config
from task2.data import (
    BOS_ID,
    EOS_ID,
    IngredientVocab,
    NutritionTask2Dataset,
    PAD_ID,
    Seq2SeqJsonTokenizer,
    SynchronizedTransform,
    TOP_NUMERIC_KEYS,
    UNK_ID,
    build_split_task2,
    canonicalize_target_dict,
    collate_task2_batch,
    letterbox_aux_tensor,
    letterbox_rgb,
    load_split_task2,
    serialize_canonical_json,
)


def _make_synthetic_dataset(tmp_path):
    for sp in ("train", "val", "test"):
        (tmp_path / "annotations").mkdir(parents=True, exist_ok=True)
        (tmp_path / "images" / sp).mkdir(parents=True, exist_ok=True)

    def make_rec(dish_id, split, items, totals, cov=1.0):
        img = Image.fromarray(np.full((480, 640, 3), 100, dtype=np.uint8), mode="RGB")
        rel = f"images/{split}/{dish_id}.png"
        img.save(tmp_path / rel)
        target = {"items": items}
        for k, v in zip(TOP_NUMERIC_KEYS, totals):
            target[k] = v
        canon = canonicalize_target_dict(target, sort_items=True)
        return {
            "schema_version": "nutrition5k-student-v1",
            "dish_id": dish_id,
            "image": rel,
            "split": split,
            "target": canon,
            "target_text": serialize_canonical_json(canon),
            "metadata": {"visible_item_mass_coverage": cov},
        }

    train_recs = [
        make_rec("dish_t1", "train", [{"name": "white rice", "weight_g": 120.0}, {"name": "fish", "weight_g": 60.0}], [180.0, 220.5, 18.2, 4.1, 28.0]),
        make_rec("dish_t2", "train", [{"name": "carrot", "weight_g": 50.0}], [50.0, 20.5, 0.5, 0.1, 4.8]),
        make_rec("dish_1560974769", "train", [{"name": "white rice", "weight_g": 2991.0}], [3051.0, 3943.3, 80.0, 10.0, 844.6]),
    ]
    val_recs = [
        make_rec("dish_v1", "val", [{"name": "pilaf", "weight_g": 80.0}, {"name": "fish", "weight_g": 40.0}], [120.0, 180.0, 14.0, 6.0, 18.0], cov=0.15),
    ]
    test_recs = [
        make_rec("dish_s1", "test", [{"name": "carrot", "weight_g": 30.0}], [30.0, 12.3, 0.3, 0.1, 2.9]),
    ]
    for sp, recs in (("train", train_recs), ("val", val_recs), ("test", test_recs)):
        with open(tmp_path / "annotations" / f"{sp}.jsonl", "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return train_recs, val_recs, test_recs


def test_split_build_outlier_exclusion_and_tamper_detection(tmp_path):
    _make_synthetic_dataset(tmp_path)
    split_file = tmp_path / "split_task2.json"
    payload = build_split_task2(tmp_path, output_path=split_file, verify_images=True)
    assert payload["counts"] == {"train_total": 3, "train_active": 2, "val": 1, "test": 1}
    assert payload["train_excluded_outliers"] == ["dish_1560974769"]
    assert payload["slices"]["val"]["oov_ids"] == ["dish_v1"]
    assert payload["slices"]["val"]["fish_ids"] == ["dish_v1"]
    assert payload["slices"]["val"]["low_coverage_lt_20pct_ids"] == ["dish_v1"]

    loaded = load_split_task2(split_file, data_root=tmp_path, verify_hashes=True)
    assert loaded["counts"]["train_active"] == 2

    ann_train = tmp_path / "annotations" / "train.jsonl"
    ann_train.write_text(ann_train.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_split_task2(split_file, data_root=tmp_path, verify_hashes=True)


def test_vocab_and_seq2seq_tokenizer_roundtrip(tmp_path):
    train_recs, _, _ = _make_synthetic_dataset(tmp_path)
    vocab = IngredientVocab.build_from_records(train_recs)
    assert len(vocab) == 7
    assert vocab.encode_name("white rice") >= 4
    assert vocab.encode_name("unseen_item") == UNK_ID
    ids, weights = vocab.encode_items(train_recs[0]["target"]["items"])
    assert ids[0] == BOS_ID and ids[-1] == EOS_ID
    assert weights == [120.0, 60.0]

    vocab_path = tmp_path / "vocab.json"
    vocab.save(vocab_path)
    loaded = IngredientVocab.load(vocab_path)
    assert loaded.tokens == vocab.tokens

    s2s = Seq2SeqJsonTokenizer.train_from_records(train_recs, vocab_size=128)
    for rec in train_recs:
        enc = s2s.encode(rec["target_text"], max_len=224)
        assert enc[0] == BOS_ID and enc[-1] == EOS_ID
        dec = s2s.decode(enc)
        assert dec == rec["target_text"]


def test_letterbox_and_synchronized_transform():
    arr = np.zeros((480, 640, 3), dtype=np.uint8)
    arr[:, :320, 0] = 200
    arr[:240, :, 1] = 150
    pil_img = Image.fromarray(arr, mode="RGB")

    lb = letterbox_rgb(pil_img, target_size=384, pad_value=128)
    assert lb.size == (384, 384)
    lb_arr = np.asarray(lb)
    assert np.all(lb_arr[:48] == 128)
    assert np.all(lb_arr[-48:] == 128)

    aux = torch.zeros(4, 288, 384, dtype=torch.float32)
    aux[0, :144, :192] = 1.0
    aux_lb = letterbox_aux_tensor(aux, target_size=384, pad_value=0.0)
    assert aux_lb.shape == (4, 384, 384)
    assert torch.all(aux_lb[:, :48, :] == 0.0)
    assert torch.all(aux_lb[:, -48:, :] == 0.0)
    assert torch.all(aux_lb[0, 48:192, :192] == 1.0)

    cfg = Task2Config(hflip_prob=1.0, vflip_prob=1.0, color_jitter=(0.15, 0.15, 0.15, 0.02))
    tf = SynchronizedTransform(cfg, is_train=True)
    img_t, aux_t = tf(pil_img, aux, rng=random.Random(123))
    assert img_t.shape == (3, 384, 384)
    assert aux_t.shape == (4, 384, 384)
    assert torch.all(aux_t[0, 192:336, 192:] == 1.0)
    assert torch.all(aux_t[0, 48:192, :192] == 0.0)


def test_dataset_and_collate_causal_alignment(tmp_path):
    train_recs, _, _ = _make_synthetic_dataset(tmp_path)
    vocab = IngredientVocab.build_from_records(train_recs)
    cfg = Task2Config(data_root=str(tmp_path))
    ds = NutritionTask2Dataset(train_recs[:2], tmp_path, cfg, vocab=vocab, is_train=False)
    batch = collate_task2_batch([ds[0], ds[1]])
    assert batch["images"].shape == (2, 3, 384, 384)
    assert batch["token_ids"].shape == (2, 4)
    assert batch["item_weight_mask"].shape == (2, 3)
    assert not batch["item_weight_mask"][0, 0]
    assert batch["item_weight_mask"][0, 1] and batch["item_weight_mask"][0, 2]
    assert batch["item_weight_mask"][1, 1] and not batch["item_weight_mask"][1, 2]
    assert torch.isclose(batch["item_weight_targets"][0, 1], torch.tensor(120.0))
    assert torch.isclose(batch["item_weight_targets"][0, 2], torch.tensor(60.0))
    assert batch["token_ids"][1, 3].item() == PAD_ID

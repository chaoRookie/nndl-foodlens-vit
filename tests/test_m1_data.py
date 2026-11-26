import ast
import io
import json
import math
import random
import sys
import tokenize
from collections import Counter
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO_ROOT))

import config as config_module
import data
from config import Config, parse_config
from data import (
    CaptionCollator,
    CaptionRecords,
    CaptionTokenizer,
    FoodCaptionDataset,
    build_dataloader,
    build_transform,
    capture_rng_state,
    clean_caption,
    filter_long_captions,
    find_test_leaked_indices,
    image_content_hash,
    load_image,
    load_or_create_split,
    load_or_train_tokenizer,
    load_split,
    make_generator,
    normalize_category,
    restore_rng_state,
    save_split,
    scan_images,
    seed_everything,
    split_records,
    train_tokenizer,
    val_count_for_class,
)

M1_FILES = [REPO_ROOT / "config.py", REPO_ROOT / "data.py", Path(__file__).resolve()]
WORDS = [
    "plate", "bowl", "rice", "noodles", "soup", "spicy", "sweet", "fried", "grilled", "chicken",
    "pork", "beef", "tofu", "sauce", "green", "onion", "sesame", "garlic", "served", "with",
    "white", "brown", "crispy", "tender", "steamed", "topped", "slices", "pieces", "fresh", "herbs",
]


def expected_val_count(count, val_ratio=0.1):
    return max(1, int(math.floor(count * val_ratio + 0.5)))


def percentile_nearest_rank(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def random_image(seed, size=(64, 48), mode="RGB"):
    rng = np.random.default_rng(seed)
    width, height = size
    array = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    return Image.fromarray(array, "RGB").convert(mode)


def png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def synthetic_caption(rng):
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(3, 14))).capitalize() + "."


def temp_config(tmp_path, **changes):
    return Config(artifacts_dir=tmp_path / "artifacts").override(**changes)


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    base = Config()
    if not base.train_annotation_path.exists() or not base.test_annotation_path.exists():
        pytest.skip(f"real Food-500 Cap annotations not found under {base.data_root}")
    config = base.override(artifacts_dir=tmp_path_factory.mktemp("real_artifacts"))
    train_records = CaptionRecords.from_annotation_json(config.train_annotation_path)
    test_records = CaptionRecords.from_annotation_json(config.test_annotation_path)
    split = load_or_create_split(train_records, config)
    tokenizer = load_or_train_tokenizer(train_records, split["train_indices"], config)
    return SimpleNamespace(
        config=config, train_records=train_records, test_records=test_records, split=split, tokenizer=tokenizer
    )


@pytest.fixture(scope="module")
def synthetic():
    rng = random.Random(11)
    count = 70
    sizes = [(64, 48), (48, 64), (97, 61), (120, 40), (33, 77)]
    modes = ["RGB", "RGBA", "L", "RGB", "P"]
    raw_cats = [f"Dish_{position % 5}" for position in range(count)]
    captions = [synthetic_caption(rng) for _ in range(count)]
    images = [random_image(position, sizes[position % 5], modes[position % 5]) for position in range(count)]
    records = CaptionRecords(raw_cats, captions, images)
    tokenizer = CaptionTokenizer.train(captions, Config().override(vocab_size=400, min_frequency=1))
    return SimpleNamespace(records=records, tokenizer=tokenizer)


def test_config_holds_locked_m1_values_only():
    config = Config()
    assert (config.num_classes, config.val_ratio, config.split_seed) == (494, 0.1, 2026)
    assert (config.vocab_size, config.min_frequency, config.continuing_subword_prefix) == (1750, 2, "##")
    assert config.special_tokens == ("<pad>", "<unk>", "<bos>", "<eos>")
    assert (config.pad_id, config.unk_id, config.bos_id, config.eos_id) == (0, 1, 2, 3)
    assert (config.max_caption_tokens, config.word_pattern) == (43, "[a-z0-9]+")
    assert (config.image_size, config.interpolation, config.antialias) == (384, "bicubic", True)
    assert config.mean == (0.5, 0.5, 0.5) and config.std == (0.5, 0.5, 0.5)
    assert config.train_crop_scale == (0.8, 1.0) and config.train_crop_ratio == (3 / 4, 4 / 3)
    assert (config.hflip_prob, config.batch_size, config.train_drop_last, config.seed) == (0.5, 32, True, 2026)
    assert config.hf_dataset_name == "advancedcv/Food500Cap"
    names = {item.name for item in fields(Config)}
    pending = {"lr", "warmup_steps", "train_seed", "cider_weight"}
    assert not names & pending


def test_config_override_and_command_line(tmp_path):
    config = parse_config(["--seed", "7", "--split-seed", "9", "--batch-size", "4", "--artifacts-dir", str(tmp_path)])
    assert (config.seed, config.split_seed, config.batch_size) == (7, 9, 4)
    assert config.split_path == tmp_path / "split.json"
    assert config.tokenizer_path == tmp_path / "tokenizer.json"
    assert config.bad_images_log_path == tmp_path / "bad_images.log"
    assert parse_config([]).seed == 2026 and parse_config([]).split_seed == 2026
    assert Config().override(split_path=tmp_path / "x.json").split_path == tmp_path / "x.json"
    with pytest.raises(KeyError):
        Config().override(unknown_future_field=9)


def test_real_categories_merge_to_494_and_cover_test(real):
    train_records, test_records = real.train_records, real.test_records
    assert len(train_records) == 19877 and len(test_records) == 4938
    spellings = {}
    for raw in train_records.raw_cats:
        spellings.setdefault(normalize_category(raw), set()).add(raw)
    assert len(set(train_records.raw_cats)) == 514
    assert sum(1 for group in spellings.values() if len(group) > 1) == 19
    assert len(train_records.classes) == 494 == real.config.num_classes
    assert len(test_records.classes) == 494
    assert set(test_records.classes) <= set(train_records.classes)
    assert all(cat == cat.strip().lower() for cat in train_records.cats)


def test_real_split_rounds_per_class_without_overlap(real, tmp_path):
    cats, split, config = real.train_records.cats, real.split, real.config
    train, val = set(split["train_indices"]), set(split["val_indices"])
    assert not train & val
    assert train | val == set(range(19877))
    assert split["split_seed"] == 2026 and split["num_classes"] == 494 and split["num_records"] == 19877
    totals = Counter(cats)
    val_counts = Counter(cats[index] for index in val)
    train_counts = Counter(cats[index] for index in train)
    assert sum(1 for count in totals.values() if count % 10) == 17
    for cat, total in totals.items():
        assert val_counts[cat] == expected_val_count(total) == val_count_for_class(total, 0.1)
        assert val_counts[cat] >= 1 and train_counts[cat] >= 1
    assert len(val) == sum(expected_val_count(total) for total in totals.values())
    assert split == split_records(cats, config.val_ratio, 2026)
    assert split["val_indices"] != split_records(cats, config.val_ratio, 7)["val_indices"]
    assert config.split_path.name == "split.json" and config.split_path.exists()
    assert load_split(config.split_path, 19877) == split
    assert load_or_create_split(real.train_records, config) == split
    copy_path = save_split(split, tmp_path / "copy" / "split.json")
    stored = json.loads(copy_path.read_text(encoding="utf-8"))
    assert stored == split
    assert {"split_seed", "num_classes", "train_indices", "val_indices", "dedup"} <= set(stored)
    assert stored["dedup"]["checked"] is False and stored["dedup"]["duplicate_groups"] == []
    with pytest.raises(ValueError):
        load_split(copy_path, 100)


def test_real_tokenizer_is_frozen_with_special_ids(real):
    tokenizer, config = real.tokenizer, real.config
    vocab = tokenizer.get_vocab()
    assert (vocab["<pad>"], vocab["<unk>"], vocab["<bos>"], vocab["<eos>"]) == (0, 1, 2, 3)
    assert (tokenizer.pad_id, tokenizer.unk_id, tokenizer.bos_id, tokenizer.eos_id) == (0, 1, 2, 3)
    assert tokenizer.vocab_size <= 1750
    assert any(token.startswith("##") for token in vocab)
    assert all(token in config.special_tokens or token.replace("##", "", 1).isalnum() for token in vocab)
    assert config.tokenizer_path.name == "tokenizer.json" and config.tokenizer_path.exists()
    stored = json.loads(config.tokenizer_path.read_text(encoding="utf-8"))
    assert stored["model"]["type"] == "WordPiece"
    assert stored["model"]["continuing_subword_prefix"] == "##"
    reloaded = CaptionTokenizer.load(config.tokenizer_path, config)
    assert reloaded.get_vocab() == vocab
    sample = [real.train_records.captions[index] for index in real.split["val_indices"][:300]]
    assert reloaded.encode_batch(sample, True, True) == tokenizer.encode_batch(sample, True, True)
    assert load_or_train_tokenizer(real.train_records, real.split["train_indices"], config).get_vocab() == vocab


def test_real_encode_decode_roundtrip(real):
    tokenizer = real.tokenizer
    text = "A plate of Caramelized asparaguses, served with SPICY sauce!"
    body = tokenizer.encode(text)
    wrapped = tokenizer.encode(text, add_bos=True, add_eos=True)
    assert wrapped == [2] + body + [3]
    assert tokenizer.encode(text, add_bos=True) == [2] + body
    assert tokenizer.encode(text, add_eos=True) == body + [3]
    assert tokenizer.decode(wrapped) == "a plate of caramelized asparaguses served with spicy sauce"
    assert tokenizer.decode(torch.tensor(wrapped + [0, 0])) == tokenizer.decode(body)
    assert "<bos>" in tokenizer.decode(wrapped, skip_special_tokens=False)
    assert any(token.startswith("##") for token in tokenizer.tokenize(text))
    checked = 0
    for records in (real.train_records, real.test_records):
        encoded = tokenizer.encode_batch(records.captions, add_bos=True, add_eos=True)
        for caption, ids in zip(records.captions, encoded):
            if tokenizer.unk_id in ids:
                continue
            assert tokenizer.decode(ids) == clean_caption(caption)
            checked += 1
    assert checked > 20000


def test_real_long_captions_filtered_only_for_train(real):
    records, split, tokenizer, config = real.train_records, real.split, real.tokenizer, real.config
    train_set = FoodCaptionDataset(records, tokenizer, "train", split["train_indices"], config)
    val_set = FoodCaptionDataset(records, tokenizer, "val", split["val_indices"], config)
    test_set = FoodCaptionDataset(real.test_records, tokenizer, "test", None, config)
    lengths = dict(zip(split["train_indices"], tokenizer.token_lengths([records.captions[i] for i in split["train_indices"]])))
    assert len(train_set) + len(train_set.dropped_indices) == len(split["train_indices"])
    assert train_set.dropped_indices and all(lengths[index] > 43 for index in train_set.dropped_indices)
    assert all(lengths[index] <= 43 for index in train_set.indices)
    assert max(len(ids) for ids in train_set.token_ids) <= 43 + 2
    assert len(val_set) == len(split["val_indices"]) and val_set.dropped_indices == []
    assert val_set.indices == split["val_indices"]
    assert len(test_set) == 4938 and test_set.dropped_indices == []
    kept, dropped = filter_long_captions(records.captions, split["train_indices"], tokenizer, 43)
    assert kept == train_set.indices and dropped == train_set.dropped_indices


def test_real_statistics_report(real, capsys):
    records, split, tokenizer = real.train_records, real.split, real.tokenizer
    train_captions = [records.captions[index] for index in split["train_indices"]]
    val_captions = [records.captions[index] for index in split["val_indices"]]
    train_lengths = tokenizer.token_lengths(train_captions)
    val_ids = tokenizer.encode_batch(val_captions)
    test_ids = tokenizer.encode_batch(real.test_records.captions)
    dropped = sum(1 for length in train_lengths if length > 43)
    lines = [
        "",
        "[M1 real-data statistics]",
        f"official_train={len(records)} official_test={len(real.test_records)} classes={len(records.classes)}",
        f"train={len(split['train_indices'])} val={len(split['val_indices'])} split_seed={split['split_seed']}",
        f"vocab_size={tokenizer.vocab_size}",
        f"train_mean_len={sum(train_lengths) / len(train_lengths):.2f} train_p99_len={percentile_nearest_rank(train_lengths, 0.99)} train_max_len={max(train_lengths)}",
        f"train_filtered_gt43={dropped} ({100 * dropped / len(train_lengths):.2f}%) train_kept={len(train_lengths) - dropped}",
        f"val_unk={sum(ids.count(tokenizer.unk_id) for ids in val_ids)} val_max_len={max(len(ids) for ids in val_ids)} val_gt43={sum(1 for ids in val_ids if len(ids) > 43)}",
        f"test_unk={sum(ids.count(tokenizer.unk_id) for ids in test_ids)} test_max_len={max(len(ids) for ids in test_ids)} test_gt43={sum(1 for ids in test_ids if len(ids) > 43)}",
    ]
    with capsys.disabled():
        print("\n".join(lines))
    assert len(split["train_indices"]) + len(split["val_indices"]) == len(records)


def test_tokenizer_sees_training_captions_only():
    train_captions = ["Grilled chicken with rice and sesame sauce."] * 30 + ["Steamed tofu with garlic."] * 30
    val_captions = ["Xylophonequartz jumbo."] * 40
    records = CaptionRecords(["a"] * 100, train_captions + val_captions)
    tokenizer = train_tokenizer(records, list(range(60)), Config().override(vocab_size=400, min_frequency=2))
    vocab = tokenizer.get_vocab()
    assert "chicken" in vocab and "tofu" in vocab
    assert "xylophonequartz" not in vocab and "jumbo" not in vocab
    assert tokenizer.unk_id in tokenizer.encode("xylophonequartz")
    leaked = train_tokenizer(records, list(range(100)), Config().override(vocab_size=400, min_frequency=2))
    assert "xylophonequartz" in leaked.get_vocab()


def test_tokenizer_cleaning_and_save_load(tmp_path, synthetic):
    tokenizer = synthetic.tokenizer
    assert clean_caption("Hello, World! It's 2 EGGS-and_ham.") == "hello world it s 2 eggs and ham"
    assert tokenizer.tokenize("RICE, noodles!!") == ["rice", "noodles"]
    path = tokenizer.save(tmp_path / "nested" / "tokenizer.json")
    reloaded = CaptionTokenizer.load(path)
    assert reloaded.get_vocab() == tokenizer.get_vocab()
    for caption in synthetic.records.captions:
        ids = reloaded.encode(caption, add_bos=True, add_eos=True)
        assert ids[0] == 2 and ids[-1] == 3 and 0 not in ids
        assert reloaded.decode(ids) == clean_caption(caption)
    broken = json.loads(path.read_text(encoding="utf-8"))
    broken["model"]["vocab"]["<pad>"], broken["model"]["vocab"]["<unk>"] = 1, 0
    for token in broken["added_tokens"]:
        token["id"] = {"<pad>": 1, "<unk>": 0}.get(token["content"], token["id"])
    bad_path = tmp_path / "bad_tokenizer.json"
    bad_path.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(ValueError):
        CaptionTokenizer.load(bad_path)


def test_exif_orientation_is_applied(tmp_path):
    image = Image.new("RGB", (40, 20), (255, 0, 0))
    image.paste((0, 0, 255), (20, 0, 40, 20))
    exif = Image.Exif()
    exif[0x0112] = 6
    path = tmp_path / "rotated.jpg"
    image.save(path, format="JPEG", quality=95, exif=exif)
    assert Image.open(path).size == (40, 20)
    loaded = load_image(path)
    assert loaded.mode == "RGB" and loaded.size == (20, 40)
    top, bottom = loaded.getpixel((10, 4)), loaded.getpixel((10, 35))
    assert top[0] > 200 and top[2] < 60
    assert bottom[2] > 200 and bottom[0] < 60
    assert load_image(path.read_bytes()).size == (20, 40)
    assert load_image({"bytes": path.read_bytes(), "path": None}).size == (20, 40)
    assert load_image({"bytes": None, "path": str(path)}).size == (20, 40)
    assert load_image(Image.open(path)).size == (20, 40)


def test_every_mode_becomes_three_channel_rgb(tmp_path):
    transform = build_transform(False)
    for mode in ("RGBA", "L", "P", "LA", "CMYK", "1", "RGB"):
        memory = load_image(random_image(3, (50, 30), mode))
        assert memory.mode == "RGB"
        assert transform(memory).shape == (3, 384, 384)
    for mode in ("RGBA", "L", "P"):
        path = tmp_path / f"{mode}.png"
        random_image(4, (50, 30), mode).save(path)
        assert load_image(path).mode == "RGB"
        assert transform(load_image(str(path))).shape == (3, 384, 384)


def test_duplicate_images_never_cross_train_and_val(tmp_path):
    count = 40
    cats = [f"class_{position // 10}" for position in range(count)]
    payloads = [png_bytes(random_image(100 + position)) for position in range(count)]
    payloads[1] = payloads[0]
    payloads[15] = payloads[2]
    payloads[21] = payloads[20]
    payloads[33] = payloads[20]
    paths = []
    for position, payload in enumerate(payloads):
        path = tmp_path / f"image_{position:02d}.png"
        path.write_bytes(payload)
        paths.append(path)
    records = CaptionRecords(cats, [f"caption {position}" for position in range(count)], paths)
    hashes, bad = scan_images(records, tmp_path / "bad.log")
    assert bad == [] and not (tmp_path / "bad.log").exists()
    assert all(len(digest) == 64 for digest in hashes)
    assert hashes[0] == hashes[1] and hashes[2] == hashes[15] and hashes[20] == hashes[21] == hashes[33]
    assert len(set(hashes)) == count - 4
    groups = [[0, 1], [2, 15], [20, 21, 33]]
    for seed in range(60):
        split = split_records(cats, 0.1, seed, hashes)
        train, val = set(split["train_indices"]), set(split["val_indices"])
        assert not train & val and train | val == set(range(count))
        assert [group["indices"] for group in split["dedup"]["duplicate_groups"]] == groups
        for group in groups:
            assert set(group) <= train or set(group) <= val
        assert Counter(cats[index] for index in val) == {f"class_{k}": 1 for k in range(4)}
    naive_leaks = 0
    for seed in range(60):
        naive_val = set(split_records(cats, 0.1, seed)["val_indices"])
        naive_leaks += any(0 < len(set(group) & naive_val) < len(group) for group in groups)
    assert naive_leaks > 0
    split = split_records(cats, 0.1, 2026, hashes)
    assert split["dedup"]["checked"] is True
    assert split["dedup"]["num_duplicate_groups"] == 3 and split["dedup"]["num_duplicate_records"] == 7
    assert split["dedup"]["duplicate_groups"][0]["sha256"] == hashes[0]
    assert load_split(save_split(split, tmp_path / "split.json"), count) == split
    crossing = json.loads(json.dumps(split))
    crossing["train_indices"].remove(1)
    crossing["val_indices"].append(1)
    with pytest.raises(ValueError):
        save_split(crossing, tmp_path / "crossing.json")
    first, second = random_image(7), random_image(7)
    assert image_content_hash(first) == image_content_hash(second) != image_content_hash(random_image(8))
    assert image_content_hash(paths[0]) == image_content_hash(payloads[0]) == image_content_hash({"bytes": payloads[0]})
    memory_records = CaptionRecords(["a"] * 6, ["c"] * 6, [first, second] + [random_image(20 + k) for k in range(4)])
    memory_hashes, _ = scan_images(memory_records)
    memory_split = split_records(memory_records.cats, 0.5, 2026, memory_hashes)
    assert {0, 1} <= set(memory_split["train_indices"])
    leaked = find_test_leaked_indices(hashes, [hashes[0], hashes[5]])
    assert leaked == [0, 1, 5]
    purified = split_records(cats, 0.1, 2026, hashes, (), leaked)
    assert purified["test_leaked_indices"] == [0, 1, 5]
    assert not set(leaked) & (set(purified["train_indices"]) | set(purified["val_indices"]))
    tampered = json.loads(json.dumps(purified))
    tampered["train_indices"].append(5)
    with pytest.raises(ValueError):
        save_split(tampered, tmp_path / "tampered_leak.json")


def test_bad_images_are_skipped_and_logged(tmp_path, synthetic):
    paths = []
    for position in range(8):
        path = tmp_path / f"photo_{position}.jpg"
        random_image(200 + position).save(path, format="JPEG")
        paths.append(path)
    paths[2].write_bytes(b"this is not an image at all")
    whole = paths[5].read_bytes()
    paths[5].write_bytes(whole[: len(whole) // 2])
    paths[6].unlink()
    captions = synthetic.records.captions[:8]
    records = CaptionRecords(["x"] * 4 + ["y"] * 4, captions, paths)
    scan_log = tmp_path / "logs" / "scan_bad_images.log"
    hashes, bad = scan_images(records, scan_log)
    assert bad == [2, 5, 6]
    assert [hashes[index] for index in bad] == [None, None, None]
    logged = scan_log.read_text(encoding="utf-8").splitlines()
    assert [line.split("\t")[0] for line in logged] == ["2", "5", "6"]
    assert [line.split("\t")[1] for line in logged] == [str(paths[index]) for index in bad]
    split = split_records(records.cats, 0.1, 2026, hashes, bad)
    assert split["bad_indices"] == [2, 5, 6]
    assert sorted(split["train_indices"] + split["val_indices"]) == [0, 1, 3, 4, 7]
    config = temp_config(tmp_path, batch_size=4)
    dataset = FoodCaptionDataset(records, synthetic.tokenizer, "val", list(range(8)), config)
    assert dataset[2] is None and dataset[0] is not None
    batches = list(build_dataloader(dataset))
    assert [batch["indices"].tolist() for batch in batches] == [[0, 1, 3], [4, 7]]
    assert [batch["images"].shape for batch in batches] == [(3, 3, 384, 384), (2, 3, 384, 384)]
    assert config.bad_images_log_path.name == "bad_images.log"
    runtime = config.bad_images_log_path.read_text(encoding="utf-8").splitlines()
    assert sorted(line.split("\t")[0] for line in runtime) == ["2", "2", "5", "6"]
    assert CaptionCollator(0)([None, None]) is None


def test_transform_pipelines_match_locked_design():
    train, evaluation = build_transform(True).transforms, build_transform(False).transforms
    assert [type(step) for step in train] == [
        transforms.RandomResizedCrop, transforms.RandomHorizontalFlip, transforms.ToTensor, transforms.Normalize,
    ]
    crop, flip, _, normalize = train
    assert tuple(crop.size) == (384, 384) and tuple(crop.scale) == (0.8, 1.0)
    assert tuple(crop.ratio) == (3 / 4, 4 / 3)
    assert crop.interpolation == InterpolationMode.BICUBIC and crop.antialias is True
    assert flip.p == 0.5
    assert tuple(normalize.mean) == (0.5, 0.5, 0.5) and tuple(normalize.std) == (0.5, 0.5, 0.5)
    assert [type(step) for step in evaluation] == [transforms.Resize, transforms.ToTensor, transforms.Normalize]
    resize = evaluation[0]
    assert tuple(resize.size) == (384, 384)
    assert resize.interpolation == InterpolationMode.BICUBIC and resize.antialias is True
    assert tuple(evaluation[2].mean) == (0.5, 0.5, 0.5) and tuple(evaluation[2].std) == (0.5, 0.5, 0.5)
    custom = {"interpolation": "bilinear", "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225), "crop_pct": 0.9}
    for is_train in (True, False):
        steps = build_transform(is_train, data_config=custom).transforms
        assert steps[0].interpolation == InterpolationMode.BILINEAR
        assert tuple(steps[0].size) == (384, 384)
        assert tuple(steps[-1].mean) == (0.485, 0.456, 0.406) and tuple(steps[-1].std) == (0.229, 0.224, 0.225)
    with pytest.raises(ValueError):
        build_transform(False, data_config={"interpolation": "magic"})


def test_eval_transform_keeps_whole_image_and_is_deterministic():
    image = Image.new("RGB", (300, 100), (0, 0, 0))
    image.paste((255, 255, 255), (0, 0, 150, 50))
    image.paste((255, 0, 0), (150, 0, 300, 50))
    image.paste((0, 255, 0), (0, 50, 150, 100))
    transform = build_transform(False)
    seed_everything(1)
    first = transform(image)
    seed_everything(999)
    second = transform(image)
    assert torch.equal(first, second)
    assert first.shape == (3, 384, 384) and first.dtype == torch.float32
    assert float(first.min()) >= -1.0 and float(first.max()) <= 1.0
    assert first[:, 5, 5].tolist() == pytest.approx([1.0, 1.0, 1.0], abs=0.05)
    assert first[:, 5, 378].tolist() == pytest.approx([1.0, -1.0, -1.0], abs=0.05)
    assert first[:, 378, 5].tolist() == pytest.approx([-1.0, 1.0, -1.0], abs=0.05)
    assert first[:, 378, 378].tolist() == pytest.approx([-1.0, -1.0, -1.0], abs=0.05)
    assert not any(type(step).__name__.startswith("Random") for step in transform.transforms)
    train_transform = build_transform(True)
    noise = random_image(5, (200, 160))
    seed_everything(1)
    one = train_transform(noise)
    seed_everything(2)
    two = train_transform(noise)
    seed_everything(1)
    again = train_transform(noise)
    assert torch.equal(one, again) and not torch.equal(one, two)
    assert one.shape == (3, 384, 384) and float(one.min()) >= -1.0 and float(one.max()) <= 1.0


def test_batches_have_locked_shape_range_and_right_padding(tmp_path, synthetic):
    config = temp_config(tmp_path)
    train_set = FoodCaptionDataset(synthetic.records, synthetic.tokenizer, "train", None, config)
    val_set = FoodCaptionDataset(synthetic.records, synthetic.tokenizer, "val", None, config)
    assert len(train_set) == 70 and len(val_set) == 70
    seed_everything(config.seed)
    train_loader, val_loader = build_dataloader(train_set), build_dataloader(val_set)
    assert train_loader.batch_size == 32 and train_loader.drop_last is True
    assert val_loader.batch_size == 32 and val_loader.drop_last is False
    train_batches, val_batches = list(train_loader), list(val_loader)
    assert len(train_loader) == 2 and [batch["images"].shape[0] for batch in train_batches] == [32, 32]
    assert len(val_loader) == 3 and [batch["images"].shape[0] for batch in val_batches] == [32, 32, 6]
    assert torch.cat([batch["indices"] for batch in val_batches]).tolist() == list(range(70))
    seen = torch.cat([batch["indices"] for batch in train_batches]).tolist()
    assert len(set(seen)) == 64 and seen != sorted(seen)
    for batch in train_batches + val_batches:
        images, token_ids, mask, lengths = batch["images"], batch["token_ids"], batch["attention_mask"], batch["lengths"]
        size = images.shape[0]
        assert images.shape == (size, 3, 384, 384) and images.dtype == torch.float32
        assert float(images.min()) >= -1.0 and float(images.max()) <= 1.0
        assert float(images.min()) < -0.5 and float(images.max()) > 0.5
        assert token_ids.dtype == torch.long and token_ids.shape == (size, int(lengths.max()))
        assert mask.dtype == torch.bool and mask.shape == token_ids.shape
        assert torch.equal(mask, token_ids != 0)
        assert len(batch["cats"]) == size and len(batch["captions"]) == size
        for row in range(size):
            length = int(lengths[row])
            assert token_ids[row, 0] == 2 and token_ids[row, length - 1] == 3
            assert bool((token_ids[row, :length] != 0).all()) and bool((token_ids[row, length:] == 0).all())
            index = int(batch["indices"][row])
            assert batch["captions"][row] == synthetic.records.captions[index]
            assert batch["cats"][row] == synthetic.records.cats[index] == f"dish_{index % 5}"
            assert synthetic.tokenizer.decode(token_ids[row]) == clean_caption(batch["captions"][row])
    assert train_batches[0]["images"].shape == (32, 3, 384, 384)
    assert any(int(batch["lengths"].min()) < int(batch["lengths"].max()) for batch in val_batches)
    collated = CaptionCollator(0)([
        {"image": torch.zeros(3, 2, 2), "token_ids": torch.tensor([2, 9, 8, 7, 3]), "index": 4, "cat": "a", "caption": "x"},
        None,
        {"image": torch.ones(3, 2, 2), "token_ids": torch.tensor([2, 5, 3]), "index": 9, "cat": "b", "caption": "y"},
    ])
    assert collated["token_ids"].tolist() == [[2, 9, 8, 7, 3], [2, 5, 3, 0, 0]]
    assert collated["attention_mask"].tolist() == [[True] * 5, [True, True, True, False, False]]
    assert collated["lengths"].tolist() == [5, 3] and collated["indices"].tolist() == [4, 9]


def test_seed_2026_reproduces_and_rng_state_restores(tmp_path, synthetic):
    config = temp_config(tmp_path)

    def run_epoch(seed=None):
        seed_everything(config.seed if seed is None else seed)
        dataset = FoodCaptionDataset(synthetic.records, synthetic.tokenizer, "train", None, config)
        loader = build_dataloader(dataset, seed=seed)
        return [(batch["indices"].clone(), batch["images"].clone()) for batch in loader]

    first, second, other = run_epoch(), run_epoch(), run_epoch(7)
    for (indices_a, images_a), (indices_b, images_b) in zip(first, second):
        assert torch.equal(indices_a, indices_b) and torch.equal(images_a, images_b)
    assert any(not torch.equal(a[0], b[0]) for a, b in zip(first, other))
    dataset = FoodCaptionDataset(synthetic.records, synthetic.tokenizer, "train", None, config)
    default_loader = build_dataloader(dataset)
    assert torch.equal(default_loader.generator.get_state(), torch.Generator().manual_seed(2026).get_state())
    assert torch.equal(make_generator().get_state(), torch.Generator().manual_seed(2026).get_state())

    def draw(generator):
        return (
            random.random(),
            float(np.random.rand()),
            float(np.random.normal()),
            float(torch.rand(1)),
            float(torch.rand(1, generator=generator)),
        )

    assert seed_everything() == 2026
    generator = make_generator(2026)
    draw(generator)
    state_path = tmp_path / "rng_state.pt"
    torch.save(capture_rng_state(generator), state_path)
    expected = [draw(generator) for _ in range(3)]
    seed_everything(123)
    restore_rng_state(torch.load(state_path, weights_only=True), generator)
    assert [draw(generator) for _ in range(3)] == expected
    with pytest.raises(ValueError):
        restore_rng_state(capture_rng_state(), generator)

    seed_everything(config.seed)
    loader = build_dataloader(dataset)
    list(loader)
    state = capture_rng_state(loader.generator)
    resumed_from = [(batch["indices"].clone(), batch["images"].clone()) for batch in loader]
    seed_everything(55)
    restore_rng_state(state, loader.generator)
    replay = [(batch["indices"].clone(), batch["images"].clone()) for batch in loader]
    for (indices_a, images_a), (indices_b, images_b) in zip(resumed_from, replay):
        assert torch.equal(indices_a, indices_b) and torch.equal(images_a, images_b)
    assert not torch.equal(first[0][0], resumed_from[0][0])


def test_validation_loading_has_no_randomness(tmp_path, synthetic):
    config = temp_config(tmp_path)
    dataset = FoodCaptionDataset(synthetic.records, synthetic.tokenizer, "val", None, config)
    runs = []
    for seed in (1, 2026, 31337):
        seed_everything(seed)
        runs.append(list(build_dataloader(dataset, seed=seed)))
    for batches in runs[1:]:
        for batch_a, batch_b in zip(runs[0], batches):
            assert torch.equal(batch_a["indices"], batch_b["indices"])
            assert torch.equal(batch_a["images"], batch_b["images"])
            assert torch.equal(batch_a["token_ids"], batch_b["token_ids"])
    assert torch.cat([batch["indices"] for batch in runs[0]]).tolist() == dataset.indices
    with pytest.raises(ValueError):
        FoodCaptionDataset(synthetic.records, synthetic.tokenizer, "dev", None, config)


def test_m1_files_have_no_comments_and_no_docstrings():
    triple_quotes = ('"' * 3, "'" * 3)
    for path in M1_FILES:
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
    assert config_module.PROJECT_ROOT == REPO_ROOT and Path(data.__file__).resolve().parent == REPO_ROOT

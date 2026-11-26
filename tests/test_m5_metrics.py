import ast
import json
import sys
import tokenize
from pathlib import Path

import pytest
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.dont_write_bytecode = True

import main as main_module
import metrics as metrics_module
from config import Config
from data import CaptionRecords, CaptionTokenizer, FoodCaptionDataset
from decoder import build_decoder
from encoder import build_encoder
from train import save_model_checkpoint

M5_FILES = (
    REPO_ROOT / "metrics.py",
    REPO_ROOT / "main.py",
    Path(__file__).resolve(),
)


def make_tiny_dataset(tmp_path):
    captions = [
        "Fried pork belly with apple puree and rye bread.",
        "A plate of warm crispy apple pie on a white dish.",
        "Grilled salmon fillet with lemon butter and green asparagus.",
        "Steamed dumplings served in a small bamboo basket.",
    ]
    categories = ["aebleflaesk", "apple_pie", "salmon", "dumplings"]
    paths = []
    for idx in range(len(captions)):
        img_path = tmp_path / f"dish_{idx}.png"
        color = (40 + idx * 50, 80 + idx * 30, 120 + idx * 20)
        Image.new("RGB", (48, 48), color).save(img_path)
        paths.append(img_path)
    config = Config().override(
        data_root=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        output_dir=tmp_path / "runs",
        image_size=32,
        patch_size=16,
        embed_dim=32,
        enc_num_layers=1,
        enc_num_heads=4,
        dec_num_layers=1,
        dec_num_heads=4,
        dec_ffn_dim=64,
        dec_dropout=0.0,
        vocab_size=64,
        min_frequency=1,
        batch_size=2,
        max_len=12,
        min_len=3,
    )
    tokenizer = CaptionTokenizer.train(captions, config)
    tokenizer.save(config.tokenizer_path)
    records = CaptionRecords(captions, categories, images=paths)
    dataset = FoodCaptionDataset(records, tokenizer, "val", list(range(len(captions))), config)
    return dataset, tokenizer, config, captions


def test_all_five_metric_families_with_ptb_and_spice(capsys):
    references = {
        0: "Fried pork belly with apple puree.",
        1: "A plate of apple pie.",
        2: "Grilled salmon with green asparagus.",
    }
    identical = {
        0: "fried pork belly with apple puree",
        1: "a plate of apple pie",
        2: "grilled salmon with green asparagus",
    }
    perturbed = {
        0: "fried pork belly with yellow puree",
        1: "a plate of beef steak",
        2: "grilled salmon with green asparagus",
    }
    perfect = metrics_module.evaluate_captions(references, identical, use_ptb=True)
    noisy = metrics_module.evaluate_captions(references, perturbed, use_ptb=True)
    for key in metrics_module.ALL_METRICS:
        assert key in perfect["raw_scores"] and key in perfect["scaled_scores"]
        assert perfect["scaled_scores"][key] == pytest.approx(perfect["raw_scores"][key] * 100.0, abs=1e-3)
        assert perfect["scaled_scores"][key] > noisy["scaled_scores"][key]
    assert perfect["scaled_scores"]["BLEU@4"] > 99.0
    assert perfect["scaled_scores"]["ROUGE-L"] > 99.0
    assert perfect["scaled_scores"]["SPICE"] > 99.0
    assert perfect["primary_metric"] == "CIDEr-D"
    assert perfect["meta"]["use_ptb"] is True and perfect["meta"]["java_version"] is not None
    with capsys.disabled():
        print(f"\n[M5 all-5 perfect] {perfect['scaled_scores']}")
        print(f"[M5 all-5 noisy]   {noisy['scaled_scores']}")


def test_rank_epoch_results_uses_cider_then_bleu4_then_val_loss():
    records = [
        {"epoch": 1, "val_loss": 2.1, "scaled_scores": {"CIDEr-D": 30.0, "BLEU@4": 10.0}},
        {"epoch": 2, "val_loss": 1.9, "scaled_scores": {"CIDEr-D": 35.0, "BLEU@4": 11.0}},
        {"epoch": 3, "val_loss": 2.3, "scaled_scores": {"CIDEr-D": 35.0, "BLEU@4": 12.5}},
        {"epoch": 4, "val_loss": 2.0, "scaled_scores": {"CIDEr-D": 35.0, "BLEU@4": 12.5}},
    ]
    champion, ranked = metrics_module.rank_epoch_results(records)
    assert champion["epoch"] == 4
    assert [item["epoch"] for item in ranked] == [4, 3, 2, 1]


def test_official_test_set_is_sealed_by_default(tmp_path):
    with pytest.raises(PermissionError, match="sealed"):
        metrics_module.evaluate_checkpoint(tmp_path / "dummy.pt", split="test")


def test_checkpoint_eval_writes_frozen_artifacts_and_consensus(tmp_path):
    dataset, tokenizer, config, captions = make_tiny_dataset(tmp_path)
    torch.manual_seed(2026)
    encoder = build_encoder(config)
    decoder = build_decoder(config, vocab_size=tokenizer.vocab_size)
    ckpt_dir = tmp_path / "run"
    ckpt1 = save_model_checkpoint(ckpt_dir / "epoch_01.pt", encoder, decoder, config, epoch=1, val_loss=3.5)
    save_model_checkpoint(ckpt_dir / "epoch_02.pt", encoder, decoder, config, epoch=2, val_loss=3.1)

    eval_out = tmp_path / "eval_single"
    fast_metrics = ("BLEU@1", "BLEU@2", "BLEU@3", "BLEU@4", "ROUGE-L", "METEOR", "CIDEr-D")
    result = metrics_module.evaluate_checkpoint(
        ckpt1,
        dataset=dataset,
        tokenizer=tokenizer,
        config=config,
        metrics=fast_metrics,
        use_ptb=True,
        compute_val_loss=True,
        output_dir=eval_out,
    )
    assert (eval_out / "eval_summary.json").exists()
    assert (eval_out / "predictions.jsonl").exists()
    assert (eval_out / "qualitative_samples.json").exists()
    summary = json.loads((eval_out / "eval_summary.json").read_text(encoding="utf-8"))
    lines = (eval_out / "predictions.jsonl").read_text(encoding="utf-8").strip().splitlines()
    qual = json.loads((eval_out / "qualitative_samples.json").read_text(encoding="utf-8"))
    assert summary["num_samples"] == 4 and len(lines) == 4
    assert summary["val_loss"] is not None and summary["primary_metric"] == "CIDEr-D"
    assert len(qual["top"]) == 4 and len(qual["bottom"]) == 4 and len(qual["random"]) == 4

    overview = metrics_module.evaluate_run_epochs(
        ckpt_dir,
        dataset=dataset,
        tokenizer=tokenizer,
        config=config,
        metrics=("BLEU@4", "ROUGE-L", "CIDEr-D"),
        use_ptb=False,
        output_dir=tmp_path / "eval_all",
    )
    assert (tmp_path / "eval_all" / "all_epochs_eval.json").exists()
    assert overview["champion"]["epoch"] == 2
    assert len(overview["epochs"]) == 2

    val_refs = {i: text for i, text in enumerate(captions)}
    baseline = metrics_module.evaluate_consensus_baseline(
        captions, val_refs, metrics=("BLEU@4", "ROUGE-L", "CIDEr-D"), use_ptb=False
    )
    assert baseline["consensus_caption"] in captions
    assert baseline["scaled_scores"]["CIDEr-D"] > 0.0

    parsed = main_module.build_parser().parse_args(
        ["eval", "--checkpoint", str(ckpt1), "--split", "val", "--eval-out", str(eval_out)]
    )
    assert parsed.command == "eval" and parsed.split == "val" and parsed.use_ptb is True and parsed.allow_test_seal_break is False


def test_m5_files_have_no_comments_and_no_docstrings():
    triple_quotes = ('"' * 3, "'" * 3)
    for path in M5_FILES:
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

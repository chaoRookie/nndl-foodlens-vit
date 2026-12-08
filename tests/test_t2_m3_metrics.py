import json
import math

import pytest

from task2.data import TOP_NUMERIC_KEYS, canonicalize_target_dict, serialize_canonical_json
from task2.metrics import evaluate_predictions, main as metrics_cli_main, parse_and_validate_prediction


def _sample_gt_and_split():
    def rec(did, items, nums):
        t = {"items": items}
        for k, v in zip(TOP_NUMERIC_KEYS, nums):
            t[k] = v
        c = canonicalize_target_dict(t, sort_items=True)
        return {"dish_id": did, "split": "val", "target": c, "target_text": serialize_canonical_json(c)}

    gt = [
        rec("d1", [{"name": "fish", "weight_g": 100.0}, {"name": "rice", "weight_g": 50.0}], [150.0, 200.0, 20.0, 5.0, 30.0]),
        rec("d2", [{"name": "apple", "weight_g": 80.0}], [80.0, 40.0, 0.2, 0.1, 10.0]),
    ]
    split = {
        "train_std_5": {k: 10.0 for k in TOP_NUMERIC_KEYS},
        "train_mean_5": {
            "total_weight_g": 100.0,
            "total_calories_kcal": 100.0,
            "protein_g": 10.0,
            "fat_g": 5.0,
            "carbohydrate_g": 20.0,
        },
        "slices": {
            "val": {
                "fish_ids": ["d1"],
                "oov_ids": ["d2"],
                "low_coverage_lt_20pct_ids": ["d1"],
                "item_count_buckets": {"1-3": ["d1", "d2"], "4-6": [], "7+": []},
                "border_band_ids": ["d2"],
                "high_sim_ids": ["d2"],
            }
        },
    }
    return gt, split


def test_perfect_predictions_score():
    gt, split = _sample_gt_and_split()
    preds = {r["dish_id"]: {"dish_id": r["dish_id"], "prediction_text": r["target_text"]} for r in gt}
    summary, slices, qual = evaluate_predictions(gt, preds, split, split_name="val", compute_text_metrics=False)
    p = summary["primary_valid_only"]
    assert p["valid_json_rate"] == 1.0
    assert p["schema_complete_rate"] == 1.0
    assert p["micro_f1"] == 1.0
    assert p["sample_avg_f1"] == 1.0
    assert p["raw_mean_mse"] == 0.0
    assert p["normalized_mean_mse"] == 0.0
    assert p["matched_item_count"] == 3
    assert p["matched_item_weight_mae"] == 0.0
    assert slices["fish"]["n_total"] == 1
    assert slices["exclude_high_sim_sensitivity"]["n_total"] == 1
    assert len(qual["invalid_examples"]) == 0


def test_invalid_json_penalized_and_text_precedence():
    gt, split = _sample_gt_and_split()
    preds = {
        "d1": {"dish_id": "d1", "prediction_text": gt[0]["target_text"]},
        "d2": {"dish_id": "d2", "prediction_text": "{broken json", "prediction_json": gt[1]["target"]},
    }
    parsed_d2 = parse_and_validate_prediction(preds["d2"])
    assert not parsed_d2["json_valid"]
    assert not parsed_d2["schema_valid"]

    summary, _, qual = evaluate_predictions(gt, preds, split, split_name="val", compute_text_metrics=False)
    prim = summary["primary_valid_only"]
    pen = summary["penalized_full_set"]
    assert prim["n_schema_valid"] == 1
    assert prim["valid_json_rate"] == 0.5
    assert prim["micro_f1"] == 1.0
    assert prim["raw_mean_mse"] == 0.0
    assert pen["n_evaluated"] == 2
    assert math.isclose(pen["sample_avg_f1"], 0.5)
    assert math.isclose(pen["micro_f1"], 4.0 / 5.0)
    assert pen["raw_mean_mse"] > 0.0
    assert len(qual["invalid_examples"]) == 1


def test_metrics_cli_end_to_end(tmp_path):
    gt, split = _sample_gt_and_split()
    (tmp_path / "annotations").mkdir(parents=True)
    with open(tmp_path / "annotations" / "val.jsonl", "w", encoding="utf-8") as fh:
        for r in gt:
            fh.write(json.dumps(r) + "\n")
    split_file = tmp_path / "split.json"
    split_file.write_text(json.dumps(split), encoding="utf-8")
    pred_file = tmp_path / "preds.jsonl"
    with open(pred_file, "w", encoding="utf-8") as fh:
        for r in gt:
            fh.write(json.dumps({"dish_id": r["dish_id"], "prediction_text": r["target_text"]}) + "\n")
    out_dir = tmp_path / "eval_out"
    metrics_cli_main(
        [
            "--data-root",
            str(tmp_path),
            "--split",
            "val",
            "--split-file",
            str(split_file),
            "--pred",
            str(pred_file),
            "--out-dir",
            str(out_dir),
            "--skip-text-metrics",
        ]
    )
    assert (out_dir / "eval_summary_task2.json").exists()
    assert (out_dir / "slice_diagnostics.json").exists()
    assert (out_dir / "qualitative_samples_task2.json").exists()


def test_text_metrics_uses_scaled_scores(monkeypatch):
    import metrics as task1_metrics

    gt, split = _sample_gt_and_split()
    preds = {r["dish_id"]: {"dish_id": r["dish_id"], "prediction_text": r["target_text"]} for r in gt}
    fake_scores = {"BLEU@4": 100.0, "METEOR": 100.0, "ROUGE-L": 100.0, "CIDEr-D": 1000.0}

    def fake_evaluate_captions(refs, hyps, metrics=None, use_ptb=True, **kwargs):
        return {
            "scale": 100.0,
            "raw_scores": {k: v / 100.0 for k, v in fake_scores.items()},
            "scaled_scores": fake_scores,
        }

    monkeypatch.setattr(task1_metrics, "evaluate_captions", fake_evaluate_captions)
    summary, _, _ = evaluate_predictions(gt, preds, split, split_name="val", compute_text_metrics=True, use_ptb=False)
    assert summary["primary_valid_only"]["text_metrics"] == fake_scores

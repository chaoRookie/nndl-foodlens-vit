import argparse
import json
import math
from pathlib import Path

import numpy as np

from task2.data import (
    TOP_JSON_KEYS,
    TOP_NUMERIC_KEYS,
    atomic_write_json,
    canonicalize_target_dict,
    load_jsonl_records,
    load_split_task2,
    serialize_canonical_json,
)

E2_TEXT_METRICS = ("BLEU@4", "METEOR", "ROUGE-L", "CIDEr-D")


def is_valid_nonneg_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    val = float(value)
    return math.isfinite(val) and val >= 0.0


def parse_and_validate_prediction(entry):
    obj = None
    json_valid = False
    if "prediction_text" in entry and entry["prediction_text"] is not None:
        raw_text = entry["prediction_text"]
        if isinstance(raw_text, str):
            try:
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict):
                    obj = parsed
                    json_valid = True
            except (json.JSONDecodeError, TypeError, ValueError):
                return {"json_valid": False, "schema_valid": False, "parsed": None, "canonical_text": None}
    elif "prediction_json" in entry and isinstance(entry["prediction_json"], dict):
        obj = entry["prediction_json"]
        json_valid = True

    if not json_valid or obj is None:
        return {"json_valid": False, "schema_valid": False, "parsed": None, "canonical_text": None}

    if not all(key in obj for key in TOP_JSON_KEYS):
        return {"json_valid": True, "schema_valid": False, "parsed": None, "canonical_text": None}

    items = obj.get("items")
    if not isinstance(items, list):
        return {"json_valid": True, "schema_valid": False, "parsed": None, "canonical_text": None}

    for item in items:
        if not isinstance(item, dict):
            return {"json_valid": True, "schema_valid": False, "parsed": None, "canonical_text": None}
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            return {"json_valid": True, "schema_valid": False, "parsed": None, "canonical_text": None}
        if not is_valid_nonneg_number(item.get("weight_g")):
            return {"json_valid": True, "schema_valid": False, "parsed": None, "canonical_text": None}

    for key in TOP_NUMERIC_KEYS:
        if not is_valid_nonneg_number(obj.get(key)):
            return {"json_valid": True, "schema_valid": False, "parsed": None, "canonical_text": None}

    canon_dict = canonicalize_target_dict(obj, sort_items=True, dedup_items=False)
    canon_text = serialize_canonical_json(canon_dict, sort_items=True, dedup_items=False)
    return {
        "json_valid": True,
        "schema_valid": True,
        "parsed": canon_dict,
        "canonical_text": canon_text,
    }


def _aggregate_item_weights(items):
    weights = {}
    for item in items:
        name = str(item["name"]).strip()
        if not name:
            continue
        weights[name] = weights.get(name, 0.0) + float(item["weight_g"])
    return weights


def compute_subset_metrics(
    gt_by_id,
    parsed_by_id,
    dish_ids,
    train_std_5,
    train_mean_5,
    penalize_invalid=False,
    compute_text_metrics=False,
    use_ptb=True,
):
    n_total = len(dish_ids)
    n_json_valid = 0
    n_schema_valid = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    sample_f1s = []

    sq_errors = {k: [] for k in TOP_NUMERIC_KEYS}
    abs_errors = {k: [] for k in TOP_NUMERIC_KEYS}
    signed_errors = {k: [] for k in TOP_NUMERIC_KEYS}

    matched_sq = []
    matched_abs = []
    text_refs = {}
    text_preds = {}

    for did in dish_ids:
        gt_rec = gt_by_id[did]
        gt_target = gt_rec["target"]
        gt_names = {item["name"].strip() for item in gt_target["items"] if item["name"].strip()}
        gt_weights = _aggregate_item_weights(gt_target["items"])

        info = parsed_by_id.get(did)
        if info is not None and info["json_valid"]:
            n_json_valid += 1
        is_valid = bool(info is not None and info["schema_valid"])
        if is_valid:
            n_schema_valid += 1

        if not is_valid and not penalize_invalid:
            continue

        if is_valid:
            pred_target = info["parsed"]
            pred_names = {item["name"].strip() for item in pred_target["items"] if item["name"].strip()}
            pred_weights = _aggregate_item_weights(pred_target["items"])
            tp = len(gt_names & pred_names)
            fp = len(pred_names - gt_names)
            fn = len(gt_names - pred_names)
            total_tp += tp
            total_fp += fp
            total_fn += fn
            denom = 2 * tp + fp + fn
            sample_f1s.append((2.0 * tp / denom) if denom > 0 else 1.0)

            for name in gt_names & pred_names:
                diff = pred_weights[name] - gt_weights[name]
                matched_sq.append(diff * diff)
                matched_abs.append(abs(diff))

            for key in TOP_NUMERIC_KEYS:
                diff = float(pred_target[key]) - float(gt_target[key])
                sq_errors[key].append(diff * diff)
                abs_errors[key].append(abs(diff))
                signed_errors[key].append(diff)

            if compute_text_metrics:
                text_refs[did] = serialize_canonical_json(gt_target, sort_items=True, dedup_items=False)
                text_preds[did] = info["canonical_text"]
        else:
            fn = len(gt_names)
            total_fn += fn
            sample_f1s.append(0.0)
            for key in TOP_NUMERIC_KEYS:
                diff = float(train_mean_5[key]) - float(gt_target[key])
                sq_errors[key].append(diff * diff)
                abs_errors[key].append(abs(diff))
                signed_errors[key].append(diff)

    n_eval = len(sample_f1s)
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (2.0 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0
    sample_avg_f1 = float(np.mean(sample_f1s)) if sample_f1s else 0.0

    per_field = {}
    raw_mses = []
    norm_mses = []
    for key in TOP_NUMERIC_KEYS:
        if sq_errors[key]:
            mse = float(np.mean(sq_errors[key]))
            mae = float(np.mean(abs_errors[key]))
            rmse = math.sqrt(mse)
            bias = float(np.mean(signed_errors[key]))
        else:
            mse = float("nan")
            mae = float("nan")
            rmse = float("nan")
            bias = float("nan")
        std_k = float(train_std_5[key])
        norm_mse = mse / (std_k * std_k) if (std_k > 0 and math.isfinite(mse)) else float("nan")
        per_field[key] = {
            "mse": mse,
            "mae": mae,
            "rmse": rmse,
            "normalized_mse": norm_mse,
            "mean_signed_error": bias,
        }
        if math.isfinite(mse):
            raw_mses.append(mse)
        if math.isfinite(norm_mse):
            norm_mses.append(norm_mse)

    raw_mean_mse = float(np.mean(raw_mses)) if raw_mses else float("nan")
    normalized_mean_mse = float(np.mean(norm_mses)) if norm_mses else float("nan")

    matched_item_mse = float(np.mean(matched_sq)) if matched_sq else float("nan")
    matched_item_mae = float(np.mean(matched_abs)) if matched_abs else float("nan")

    text_scores = None
    if compute_text_metrics and text_preds:
        from metrics import evaluate_captions

        report = evaluate_captions(
            text_refs,
            text_preds,
            metrics=E2_TEXT_METRICS,
            use_ptb=use_ptb,
        )
        text_scores = report["scaled_scores"]

    return {
        "n_total": n_total,
        "n_json_valid": n_json_valid,
        "n_schema_valid": n_schema_valid,
        "n_evaluated": n_eval,
        "valid_json_rate": (n_json_valid / n_total) if n_total > 0 else 0.0,
        "schema_complete_rate": (n_schema_valid / n_total) if n_total > 0 else 0.0,
        "micro_f1": micro_f1,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "sample_avg_f1": sample_avg_f1,
        "raw_mean_mse": raw_mean_mse,
        "normalized_mean_mse": normalized_mean_mse,
        "per_field": per_field,
        "matched_item_count": len(matched_sq),
        "matched_item_weight_mse": matched_item_mse,
        "matched_item_weight_mae": matched_item_mae,
        "text_metrics": text_scores,
    }


def load_predictions_jsonl(pred_path):
    entries = {}
    with open(pred_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            dish_id = row["dish_id"]
            entries[dish_id] = row
    return entries


def evaluate_predictions(
    gt_records,
    prediction_entries,
    split_payload,
    split_name="val",
    compute_text_metrics=True,
    use_ptb=True,
):
    gt_by_id = {rec["dish_id"]: rec for rec in gt_records}
    all_ids = [rec["dish_id"] for rec in gt_records]
    parsed_by_id = {}
    for did in all_ids:
        entry = prediction_entries.get(did)
        if entry is None:
            parsed_by_id[did] = {"json_valid": False, "schema_valid": False, "parsed": None, "canonical_text": None}
        else:
            parsed_by_id[did] = parse_and_validate_prediction(entry)

    train_std_5 = split_payload["train_std_5"]
    train_mean_5 = split_payload["train_mean_5"]

    primary = compute_subset_metrics(
        gt_by_id,
        parsed_by_id,
        all_ids,
        train_std_5,
        train_mean_5,
        penalize_invalid=False,
        compute_text_metrics=compute_text_metrics,
        use_ptb=use_ptb,
    )
    penalized = compute_subset_metrics(
        gt_by_id,
        parsed_by_id,
        all_ids,
        train_std_5,
        train_mean_5,
        penalize_invalid=True,
        compute_text_metrics=False,
        use_ptb=use_ptb,
    )

    slice_defs = split_payload.get("slices", {}).get(split_name, {})
    id_set = set(all_ids)

    def filter_ids(raw_list):
        return [did for did in raw_list if did in id_set]

    fish_ids = filter_ids(slice_defs.get("fish_ids", []))
    fish_set = set(fish_ids)
    non_fish_ids = [did for did in all_ids if did not in fish_set]

    oov_ids = filter_ids(slice_defs.get("oov_ids", []))
    oov_set = set(oov_ids)
    in_vocab_ids = [did for did in all_ids if did not in oov_set]

    low_cov_ids = filter_ids(slice_defs.get("low_coverage_lt_20pct_ids", []))
    buckets = slice_defs.get("item_count_buckets", {})
    border_ids = filter_ids(slice_defs.get("border_band_ids", []))
    high_sim_set = set(filter_ids(slice_defs.get("high_sim_ids", [])))
    no_high_sim_ids = [did for did in all_ids if did not in high_sim_set]

    weights_sorted = sorted(all_ids, key=lambda d: float(gt_by_id[d]["target"]["total_weight_g"]), reverse=True)
    top10_n = max(1, len(all_ids) // 10)
    large_portion_ids = weights_sorted[:top10_n]

    named_slices = {
        "fish": fish_ids,
        "non_fish": non_fish_ids,
        "has_oov": oov_ids,
        "in_vocab": in_vocab_ids,
        "low_coverage_lt_20pct": low_cov_ids,
        "item_count_1_3": filter_ids(buckets.get("1-3", [])),
        "item_count_4_6": filter_ids(buckets.get("4-6", [])),
        "item_count_7_plus": filter_ids(buckets.get("7+", [])),
        "border_band": border_ids,
        "exclude_high_sim_sensitivity": no_high_sim_ids,
        "large_portion_top10pct": large_portion_ids,
    }

    slice_results = {}
    for slice_name, subset_ids in named_slices.items():
        if not subset_ids:
            slice_results[slice_name] = {"n_total": 0}
            continue
        slice_results[slice_name] = compute_subset_metrics(
            gt_by_id,
            parsed_by_id,
            subset_ids,
            train_std_5,
            train_mean_5,
            penalize_invalid=False,
            compute_text_metrics=False,
            use_ptb=use_ptb,
        )

    per_sample_errors = []
    for did in all_ids:
        gt_target = gt_by_id[did]["target"]
        info = parsed_by_id[did]
        if info["schema_valid"]:
            pred_target = info["parsed"]
            norm_terms = [
                ((float(pred_target[k]) - float(gt_target[k])) / float(train_std_5[k])) ** 2
                for k in TOP_NUMERIC_KEYS
                if float(train_std_5[k]) > 0.0
            ]
            norm_err = float(np.mean(norm_terms)) if norm_terms else 0.0
            gt_names = {it["name"].strip() for it in gt_target["items"]}
            pred_names = {it["name"].strip() for it in pred_target["items"]}
            tp = len(gt_names & pred_names)
            denom = len(gt_names) + len(pred_names)
            f1 = (2.0 * tp / denom) if denom > 0 else 1.0
        else:
            pred_target = None
            norm_err = float("inf")
            f1 = 0.0
        per_sample_errors.append(
            {
                "dish_id": did,
                "schema_valid": info["schema_valid"],
                "sample_f1": f1,
                "normalized_mse": norm_err,
                "gt": gt_target,
                "pred": pred_target,
                "raw_pred_text": prediction_entries.get(did, {}).get("prediction_text"),
            }
        )

    valid_samples = [x for x in per_sample_errors if x["schema_valid"]]
    valid_samples.sort(key=lambda x: x["normalized_mse"])
    invalid_samples = [x for x in per_sample_errors if not x["schema_valid"]]
    qualitative = {
        "best_5": valid_samples[:5],
        "worst_5": list(reversed(valid_samples[-5:])) if valid_samples else [],
        "invalid_examples": invalid_samples[:10],
    }

    summary = {
        "split": split_name,
        "primary_valid_only": primary,
        "penalized_full_set": penalized,
    }
    return summary, slice_results, qualitative


def save_eval_artifacts(out_dir, summary, slice_results, qualitative):
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_root / "eval_summary_task2.json", summary)
    atomic_write_json(out_root / "slice_diagnostics.json", slice_results)
    atomic_write_json(out_root / "qualitative_samples_task2.json", qualitative)
    return out_root


def main(argv=None):
    parser = argparse.ArgumentParser(description="FoodLens Task 2 standalone evaluator")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--split-file", default="artifacts/split_task2.json")
    parser.add_argument("--pred", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--skip-text-metrics", action="store_true")
    parser.add_argument("--no-ptb", action="store_true")
    args = parser.parse_args(argv)

    gt_records = load_jsonl_records(args.data_root, args.split)
    pred_entries = load_predictions_jsonl(args.pred)
    split_payload = load_split_task2(args.split_file, data_root=args.data_root, verify_hashes=True)
    summary, slices, qual = evaluate_predictions(
        gt_records,
        pred_entries,
        split_payload,
        split_name=args.split,
        compute_text_metrics=not args.skip_text_metrics,
        use_ptb=not args.no_ptb,
    )
    save_eval_artifacts(args.out_dir, summary, slices, qual)
    p = summary["primary_valid_only"]
    print(
        json.dumps(
            {
                "split": args.split,
                "valid_json_rate": round(p["valid_json_rate"], 4),
                "schema_complete_rate": round(p["schema_complete_rate"], 4),
                "n_valid": p["n_schema_valid"],
                "n_total": p["n_total"],
                "micro_f1": round(p["micro_f1"], 4),
                "sample_avg_f1": round(p["sample_avg_f1"], 4),
                "raw_mean_mse": round(p["raw_mean_mse"], 2) if math.isfinite(p["raw_mean_mse"]) else None,
                "normalized_mean_mse": round(p["normalized_mean_mse"], 4) if math.isfinite(p["normalized_mean_mse"]) else None,
                "matched_item_weight_mae": round(p["matched_item_weight_mae"], 2) if math.isfinite(p["matched_item_weight_mae"]) else None,
                "text_metrics": p["text_metrics"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

"""FoodLens 五大家族自动评测模块：统一 PTBTokenizer 计算 BLEU@1-4 / ROUGE-L / METEOR / CIDEr-D / SPICE，并强制封印测试集。"""

import importlib.metadata
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
from urllib.request import urlretrieve

import torch

from config import Config
from data import CaptionTokenizer, build_dataloader, clean_caption
from decoder import generate
from infer import describe_hypothesis, eval_mode, load_model_from_checkpoint, resolve_device
from train import build_food500cap_datasets, evaluate_val_loss

PRIMARY_METRIC = "CIDEr-D"
REPORTED_METRICS = ("BLEU@4", "METEOR", "CIDEr-D", "SPICE")
ALL_METRICS = ("BLEU@1", "BLEU@2", "BLEU@3", "BLEU@4", "ROUGE-L", "METEOR", "CIDEr-D", "SPICE")
DEFAULT_SCALE = 100.0
MAVEN_CORENLP_BASE = "https://repo1.maven.org/maven2/edu/stanford/nlp/stanford-corenlp/3.6.0"
SPICE_JARS = ("stanford-corenlp-3.6.0.jar", "stanford-corenlp-3.6.0-models.jar")
JDK_CANDIDATE_BINS = (
    Path.home() / ".local" / "jdk-11" / "bin",
    Path("/opt/homebrew/opt/openjdk@11/bin"),
    Path("/usr/local/opt/openjdk@11/bin"),
    Path("/opt/homebrew/opt/openjdk/bin"),
    Path("/usr/local/opt/openjdk/bin"),
)
WORD_RE = re.compile(r"[a-z0-9]+")


def ensure_java_on_path():
    java_path = shutil.which("java")
    if java_path:
        try:
            out = subprocess.check_output([java_path, "-version"], stderr=subprocess.STDOUT, text=True)
            if "Unable to locate a Java Runtime" not in out:
                return out.splitlines()[0].strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    for candidate_dir in JDK_CANDIDATE_BINS:
        candidate = candidate_dir / "java"
        if candidate.exists():
            os.environ["PATH"] = f"{candidate_dir}{os.pathsep}{os.environ.get('PATH', '')}"
            out = subprocess.check_output([str(candidate), "-version"], stderr=subprocess.STDOUT, text=True)
            return out.splitlines()[0].strip()
    raise RuntimeError("Java runtime not found; install OpenJDK 11 for PTBTokenizer/METEOR/SPICE")


def _download_atomic(url, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_name(f".{destination.name}.tmp")
    urlretrieve(url, tmp_path)
    os.replace(tmp_path, destination)
    return destination


def ensure_spice_models(cache_dir=None):
    import pycocoevalcap.spice as spice_pkg

    spice_lib = Path(spice_pkg.__file__).resolve().parent / "lib"
    spice_lib.mkdir(parents=True, exist_ok=True)
    cache_root = Path(cache_dir) if cache_dir is not None else Path.home() / ".cache" / "foodlens" / "spice-lib"
    cache_root.mkdir(parents=True, exist_ok=True)
    paths = []
    for jar_name in SPICE_JARS:
        target = spice_lib / jar_name
        cached = cache_root / jar_name
        if target.exists() and target.stat().st_size > 1_000_000:
            if not cached.exists():
                shutil.copy2(target, cached)
            paths.append(target)
            continue
        if not cached.exists() or cached.stat().st_size < 1_000_000:
            _download_atomic(f"{MAVEN_CORENLP_BASE}/{jar_name}", cached)
        if target.exists() or target.is_symlink():
            target.unlink()
        try:
            os.symlink(cached, target)
        except OSError:
            shutil.copy2(cached, target)
        paths.append(target)
    return paths


def git_revision(repo_root=None):
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent
    try:
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True).strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def environment_metadata(repo_root=None):
    try:
        coco_version = importlib.metadata.version("pycocoevalcap")
    except importlib.metadata.PackageNotFoundError:
        coco_version = None
    try:
        java_version = ensure_java_on_path()
    except RuntimeError:
        java_version = None
    return {
        "torch_version": torch.__version__,
        "pycocoevalcap_version": coco_version,
        "java_version": java_version,
        "git": git_revision(repo_root),
    }


def _normalize_entries(mapping):
    normalized = {}
    for key, value in mapping.items():
        if isinstance(value, str):
            normalized[key] = [{"caption": value}]
        elif isinstance(value, (list, tuple)):
            items = []
            for element in value:
                items.append({"caption": element} if isinstance(element, str) else {"caption": str(element["caption"])})
            normalized[key] = items
        else:
            normalized[key] = [{"caption": str(value)}]
    return normalized


def _simple_tokenize(entries):
    tokenized = {}
    for key, items in entries.items():
        tokenized[key] = [" ".join(WORD_RE.findall(item["caption"].lower())) for item in items]
    return tokenized


def tokenize_for_eval(references, predictions, use_ptb=True):
    gts_raw = _normalize_entries(references)
    res_raw = _normalize_entries(predictions)
    if set(gts_raw) != set(res_raw):
        raise ValueError("references and predictions must share the exact same sample keys")
    if use_ptb:
        ensure_java_on_path()
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

        tokenizer = PTBTokenizer()
        return tokenizer.tokenize(gts_raw), tokenizer.tokenize(res_raw)
    return _simple_tokenize(gts_raw), _simple_tokenize(res_raw)


def _spice_sample_f1(entry):
    value = entry
    if isinstance(entry, dict):
        if "All" in entry and isinstance(entry["All"], dict) and "f" in entry["All"]:
            value = entry["All"]["f"]
        elif "f" in entry:
            value = entry["f"]
    if value is None or value == "NaN":
        return 0.0
    parsed = float(value)
    return 0.0 if math.isnan(parsed) else parsed


def _compute_spice_score(gts, res, spice_cache_dir=None):
    """以无 LMDB 缓存模式调用官方 spice-1.0.jar，兼容 macOS arm64 与 Linux x86_64 跨平台场景图评测。"""
    ensure_java_on_path()
    ensure_spice_models(spice_cache_dir)
    import pycocoevalcap.spice as spice_pkg

    spice_dir = Path(spice_pkg.__file__).resolve().parent
    spice_jar = spice_dir / "spice-1.0.jar"
    keys = sorted(gts.keys())
    input_data = [{"image_id": key, "test": res[key][0], "refs": gts[key]} for key in keys]
    with tempfile.TemporaryDirectory(prefix="foodlens_spice_") as tmp_dir:
        in_file = Path(tmp_dir) / "spice_in.json"
        out_file = Path(tmp_dir) / "spice_out.json"
        in_file.write_text(json.dumps(input_data, ensure_ascii=False), encoding="utf-8")
        cmd = [
            "java",
            "-jar",
            "-Xmx8G",
            str(spice_jar),
            str(in_file),
            "-out",
            str(out_file),
            "-subset",
            "-silent",
        ]
        subprocess.check_call(cmd, cwd=str(spice_dir))
        results = json.loads(out_file.read_text(encoding="utf-8"))
    by_id = {item["image_id"]: item["scores"] for item in results}
    per_scores = [by_id[key] for key in keys]
    valid = []
    for entry in per_scores:
        raw = entry["All"]["f"] if isinstance(entry, dict) and isinstance(entry.get("All"), dict) else entry
        if raw is None or raw == "NaN":
            continue
        parsed = float(raw)
        if not math.isnan(parsed):
            valid.append(parsed)
    avg = sum(valid) / len(valid) if valid else 0.0
    return avg, per_scores


def evaluate_captions(
    references,
    predictions,
    metrics=ALL_METRICS,
    use_ptb=True,
    scale=DEFAULT_SCALE,
    spice_cache_dir=None,
):
    requested = tuple(metrics)
    t0 = time.perf_counter()
    gts, res = tokenize_for_eval(references, predictions, use_ptb=use_ptb)
    keys = sorted(gts.keys())
    raw_scores = {}
    per_image = {key: {} for key in keys}

    if any(name.startswith("BLEU") for name in requested):
        from pycocoevalcap.bleu.bleu import Bleu

        bleu_scores, bleu_per = Bleu(4).compute_score(gts, res)
        for order in range(1, 5):
            label = f"BLEU@{order}"
            if label in requested:
                raw_scores[label] = float(bleu_scores[order - 1])
                for key, value in zip(keys, bleu_per[order - 1]):
                    per_image[key][label] = float(value)

    if "ROUGE-L" in requested:
        from pycocoevalcap.rouge.rouge import Rouge

        rouge_score, rouge_per = Rouge().compute_score(gts, res)
        raw_scores["ROUGE-L"] = float(rouge_score)
        for key, value in zip(keys, rouge_per):
            per_image[key]["ROUGE-L"] = float(value)

    if "METEOR" in requested:
        ensure_java_on_path()
        from pycocoevalcap.meteor.meteor import Meteor

        scorer = Meteor()
        try:
            meteor_score, meteor_per = scorer.compute_score(gts, res)
        finally:
            if hasattr(scorer, "meteor_p") and scorer.meteor_p is not None:
                scorer.meteor_p.terminate()
                scorer.meteor_p.wait()
        raw_scores["METEOR"] = float(meteor_score)
        for key, value in zip(keys, meteor_per):
            per_image[key]["METEOR"] = float(value)

    if "CIDEr-D" in requested:
        from pycocoevalcap.cider.cider import Cider

        cider_score, cider_per = Cider().compute_score(gts, res)
        raw_scores["CIDEr-D"] = float(cider_score)
        for key, value in zip(keys, cider_per):
            per_image[key]["CIDEr-D"] = float(value)

    if "SPICE" in requested:
        spice_score, spice_per = _compute_spice_score(gts, res, spice_cache_dir=spice_cache_dir)
        raw_scores["SPICE"] = float(spice_score)
        for key, entry in zip(keys, spice_per):
            per_image[key]["SPICE"] = _spice_sample_f1(entry)

    scaled_scores = {name: round(value * scale, 4) for name, value in raw_scores.items()}
    scaled_per_image = {
        key: {name: round(value * scale, 4) for name, value in scores.items()}
        for key, scores in per_image.items()
    }
    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "scale": float(scale),
        "primary_metric": PRIMARY_METRIC if PRIMARY_METRIC in raw_scores else requested[0],
        "reported_metrics": [name for name in REPORTED_METRICS if name in raw_scores],
        "raw_scores": raw_scores,
        "scaled_scores": scaled_scores,
        "per_image_raw": per_image,
        "per_image_scaled": scaled_per_image,
        "meta": {
            "num_samples": len(keys),
            "use_ptb": bool(use_ptb),
            "elapsed_sec": elapsed,
            **environment_metadata(),
        },
    }


def rank_epoch_results(epoch_records, primary_metric=PRIMARY_METRIC):
    """按 M5-01 选优口径排序：主看 CIDEr-D 最高，平手依次看 BLEU@4 更高、val_loss 更低、较早轮次。"""
    if not epoch_records:
        raise ValueError("epoch_records must not be empty")

    def sort_key(record):
        scores = record.get("scaled_scores", {})
        primary = float(scores.get(primary_metric, float("-inf")))
        bleu4 = float(scores.get("BLEU@4", float("-inf")))
        val_loss = record.get("val_loss")
        neg_loss = -float(val_loss) if val_loss is not None else float("-inf")
        epoch = int(record.get("epoch", 0))
        return (primary, bleu4, neg_loss, -epoch)

    ordered = sorted(epoch_records, key=sort_key, reverse=True)
    return ordered[0], ordered


def select_qualitative_samples(
    prediction_rows,
    per_image_scaled,
    metric_name=PRIMARY_METRIC,
    top_k=10,
    bottom_k=10,
    random_k=10,
    seed=2026,
):
    """固定种子客观抽样 30 条定性案例（最好 10 条 + 最差 10 条 + 随机 10 条），杜绝主观挑样例。"""
    enriched = []
    for row in prediction_rows:
        key = row["index"]
        scores = per_image_scaled.get(key, {})
        enriched.append({**row, "metrics_scaled": scores, "rank_score": float(scores.get(metric_name, 0.0))})
    by_best = sorted(enriched, key=lambda item: (-item["rank_score"], item["index"]))
    by_worst = sorted(enriched, key=lambda item: (item["rank_score"], item["index"]))
    rng = random.Random(seed)
    pool = list(enriched)
    rng.shuffle(pool)
    return {
        "metric_name": metric_name,
        "seed": seed,
        "top": by_best[: min(top_k, len(by_best))],
        "bottom": by_worst[: min(bottom_k, len(by_worst))],
        "random": pool[: min(random_k, len(pool))],
    }


def atomic_write_json(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)
    return path


def atomic_write_jsonl(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else "")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)
    return path


def find_consensus_caption(train_captions, sample_limit=2000, seed=2026):
    if not train_captions:
        raise ValueError("train_captions must not be empty")
    cleaned = [WORD_RE.findall(clean_caption(caption)) for caption in train_captions]
    doc_freq = Counter()
    for tokens in cleaned:
        doc_freq.update(set(tokens))
    total_docs = len(cleaned)
    weights = {token: float(torch.log(torch.tensor(total_docs / freq)).item()) for token, freq in doc_freq.items()}
    mean_vec = Counter()
    for tokens in cleaned:
        counts = Counter(tokens)
        norm = sum((cnt * weights[tok]) ** 2 for tok, cnt in counts.items()) ** 0.5
        if norm == 0.0:
            continue
        for tok, cnt in counts.items():
            mean_vec[tok] += (cnt * weights[tok]) / norm
    indices = list(range(len(train_captions)))
    if len(indices) > sample_limit:
        rng = random.Random(seed)
        indices = rng.sample(indices, sample_limit)
    best_idx = indices[0]
    best_score = float("-inf")
    for idx in indices:
        counts = Counter(cleaned[idx])
        norm = sum((cnt * weights[tok]) ** 2 for tok, cnt in counts.items()) ** 0.5
        if norm == 0.0:
            continue
        score = sum((cnt * weights[tok]) / norm * mean_vec[tok] for tok, cnt in counts.items())
        if score > best_score:
            best_score = score
            best_idx = idx
    return train_captions[best_idx]


def evaluate_consensus_baseline(
    train_captions,
    val_references,
    metrics=ALL_METRICS,
    use_ptb=True,
    scale=DEFAULT_SCALE,
    seed=2026,
    spice_cache_dir=None,
):
    consensus = find_consensus_caption(train_captions, seed=seed)
    predictions = {key: consensus for key in val_references}
    result = evaluate_captions(
        val_references,
        predictions,
        metrics=metrics,
        use_ptb=use_ptb,
        scale=scale,
        spice_cache_dir=spice_cache_dir,
    )
    return {
        "consensus_caption": consensus,
        "raw_scores": result["raw_scores"],
        "scaled_scores": result["scaled_scores"],
        "meta": result["meta"],
    }


def generate_dataset_predictions(
    encoder,
    decoder,
    dataset,
    tokenizer,
    config=None,
    strategy=None,
    device=None,
    batch_size=None,
    num_workers=0,
    use_cache=True,
    **generate_overrides,
):
    config = config or dataset.config
    device = resolve_device(device)
    encoder.to(device)
    decoder.to(device)
    pin_memory = device.type == "cuda"
    loader = build_dataloader(
        dataset,
        config,
        batch_size=config.batch_size if batch_size is None else batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    strategy = config.decode_strategy if strategy is None else strategy
    rows = []
    t0 = time.perf_counter()
    with eval_mode(encoder, decoder):
        for batch in loader:
            if batch is None:
                continue
            images = batch["images"].to(device, non_blocking=pin_memory)
            memory = encoder(images)
            hypotheses = generate(
                decoder,
                memory,
                config,
                strategy=strategy,
                use_cache=use_cache,
                **generate_overrides,
            )
            for idx, category, gt_caption, hypothesis in zip(
                batch["indices"].tolist(),
                batch["cats"],
                batch["captions"],
                hypotheses,
            ):
                described = describe_hypothesis(hypothesis, tokenizer)
                rows.append(
                    {
                        "index": int(idx),
                        "category": str(category),
                        "ground_truth": str(gt_caption),
                        "prediction": described["caption"],
                        "tokens": described["tokens"],
                        "token_ids": described["token_ids"],
                        "score": described["score"],
                        "logprob_sum": described["logprob_sum"],
                        "finished": described["finished"],
                    }
                )
    elapsed = round(time.perf_counter() - t0, 3)
    return rows, elapsed


def evaluate_model_on_dataset(
    encoder,
    decoder,
    dataset,
    tokenizer,
    config=None,
    strategy=None,
    device=None,
    batch_size=None,
    num_workers=0,
    metrics=ALL_METRICS,
    use_ptb=True,
    scale=DEFAULT_SCALE,
    use_cache=True,
    compute_val_loss=False,
    output_dir=None,
    checkpoint_meta=None,
    spice_cache_dir=None,
    **generate_overrides,
):
    config = config or dataset.config
    device = resolve_device(device)
    rows, gen_elapsed = generate_dataset_predictions(
        encoder,
        decoder,
        dataset,
        tokenizer,
        config=config,
        strategy=strategy,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        use_cache=use_cache,
        **generate_overrides,
    )
    references = {row["index"]: row["ground_truth"] for row in rows}
    predictions = {row["index"]: row["prediction"] for row in rows}
    scored = evaluate_captions(
        references,
        predictions,
        metrics=metrics,
        use_ptb=use_ptb,
        scale=scale,
        spice_cache_dir=spice_cache_dir,
    )
    val_loss = None
    if compute_val_loss:
        pin_memory = device.type == "cuda"
        loader = build_dataloader(
            dataset,
            config,
            batch_size=config.batch_size if batch_size is None else batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        val_loss = float(evaluate_val_loss(encoder, decoder, loader, config, device))
    elif checkpoint_meta and "val_loss" in checkpoint_meta:
        val_loss = float(checkpoint_meta["val_loss"])

    qualitative = select_qualitative_samples(
        rows,
        scored["per_image_scaled"],
        metric_name=scored["primary_metric"],
        seed=config.seed,
    )
    summary = {
        "split": dataset.split,
        "strategy": config.decode_strategy if strategy is None else strategy,
        "beam_size": int(generate_overrides.get("beam_size", config.beam_size)),
        "length_penalty_alpha": float(generate_overrides.get("length_penalty_alpha", config.length_penalty_alpha)),
        "use_cache": bool(use_cache),
        "val_loss": val_loss,
        "primary_metric": scored["primary_metric"],
        "reported_metrics": scored["reported_metrics"],
        "scale": scored["scale"],
        "raw_scores": scored["raw_scores"],
        "scaled_scores": scored["scaled_scores"],
        "generation_elapsed_sec": gen_elapsed,
        "scoring_elapsed_sec": scored["meta"]["elapsed_sec"],
        "num_samples": len(rows),
        "checkpoint_meta": checkpoint_meta or {},
        "meta": scored["meta"],
    }
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        enriched_rows = [{**row, "metrics_scaled": scored["per_image_scaled"].get(row["index"], {})} for row in rows]
        atomic_write_json(summary, out / "eval_summary.json")
        atomic_write_jsonl(enriched_rows, out / "predictions.jsonl")
        atomic_write_json(qualitative, out / "qualitative_samples.json")
    return {
        "summary": summary,
        "predictions": rows,
        "qualitative": qualitative,
        "per_image_scaled": scored["per_image_scaled"],
    }


def evaluate_checkpoint(
    checkpoint_path,
    dataset=None,
    tokenizer=None,
    config=None,
    split="val",
    allow_test_seal_break=False,
    strategy=None,
    device=None,
    batch_size=None,
    num_workers=0,
    metrics=ALL_METRICS,
    use_ptb=True,
    scale=DEFAULT_SCALE,
    use_cache=True,
    compute_val_loss=False,
    output_dir=None,
    spice_cache_dir=None,
    **generate_overrides,
):
    if split == "test" and not allow_test_seal_break:
        raise PermissionError("official test set is sealed by M5-02; pass allow_test_seal_break=True only after final freeze")
    encoder, decoder, loaded_config, meta = load_model_from_checkpoint(checkpoint_path, config=config, device=device)
    active_config = loaded_config if config is None else config
    if tokenizer is None:
        tokenizer = CaptionTokenizer.load(active_config.tokenizer_path, active_config)
    if dataset is None:
        train_ds, val_ds, _ = build_food500cap_datasets(active_config)
        if split == "val":
            dataset = val_ds
        elif split == "train":
            dataset = train_ds
        else:
            raise ValueError(f"unsupported split {split!r}; pass explicit test dataset when seal is broken")
    meta_with_path = {**meta, "checkpoint_path": str(Path(checkpoint_path).resolve())}
    return evaluate_model_on_dataset(
        encoder,
        decoder,
        dataset,
        tokenizer,
        config=active_config,
        strategy=strategy,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        metrics=metrics,
        use_ptb=use_ptb,
        scale=scale,
        use_cache=use_cache,
        compute_val_loss=compute_val_loss,
        output_dir=output_dir,
        checkpoint_meta=meta_with_path,
        spice_cache_dir=spice_cache_dir,
        **generate_overrides,
    )


def evaluate_run_epochs(
    run_dir,
    dataset=None,
    tokenizer=None,
    config=None,
    device=None,
    batch_size=None,
    num_workers=0,
    metrics=ALL_METRICS,
    use_ptb=True,
    scale=DEFAULT_SCALE,
    output_dir=None,
    spice_cache_dir=None,
):
    run_path = Path(run_dir)
    checkpoints = sorted(run_path.glob("epoch_*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"no epoch_*.pt checkpoints found in {run_path}")
    out_root = Path(output_dir) if output_dir is not None else run_path / "eval"
    out_root.mkdir(parents=True, exist_ok=True)
    records = []
    for ckpt in checkpoints:
        stem = ckpt.stem
        result = evaluate_checkpoint(
            ckpt,
            dataset=dataset,
            tokenizer=tokenizer,
            config=config,
            split="val",
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            metrics=metrics,
            use_ptb=use_ptb,
            scale=scale,
            output_dir=out_root / stem,
            spice_cache_dir=spice_cache_dir,
        )
        summary = result["summary"]
        records.append(
            {
                "epoch": int(summary["checkpoint_meta"].get("epoch", 0)),
                "checkpoint": ckpt.name,
                "val_loss": summary["val_loss"],
                "scaled_scores": summary["scaled_scores"],
                "raw_scores": summary["raw_scores"],
                "generation_elapsed_sec": summary["generation_elapsed_sec"],
                "scoring_elapsed_sec": summary["scoring_elapsed_sec"],
            }
        )
    champion, ranked = rank_epoch_results(records)
    overview = {
        "run_dir": str(run_path.resolve()),
        "primary_metric": PRIMARY_METRIC,
        "champion": champion,
        "epochs": sorted(records, key=lambda item: item["epoch"]),
        "ranked": ranked,
        "meta": environment_metadata(),
    }
    atomic_write_json(overview, out_root / "all_epochs_eval.json")
    return overview


def make_train_eval_fn(
    metrics=("BLEU@4", "ROUGE-L", "CIDEr-D"),
    use_ptb=True,
    scale=DEFAULT_SCALE,
    batch_size=None,
    num_workers=0,
    spice_cache_dir=None,
):
    def eval_fn(encoder, decoder, val_dataset, tokenizer, config, device):
        result = evaluate_model_on_dataset(
            encoder,
            decoder,
            val_dataset,
            tokenizer,
            config=config,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            metrics=metrics,
            use_ptb=use_ptb,
            scale=scale,
            spice_cache_dir=spice_cache_dir,
        )
        scores = result["summary"]["scaled_scores"]
        primary_name = PRIMARY_METRIC if PRIMARY_METRIC in scores else next(iter(scores))
        return {
            "primary_metric": float(scores[primary_name]),
            "primary_metric_name": primary_name,
            "metrics": scores,
        }

    return eval_fn

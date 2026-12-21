import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

from grpo.reward import words


MODELS = ("E0", "E1a", "E1b", "E2")
PAIRS = (("E1a", "E0"), ("E1b", "E0"), ("E2", "E0"), ("E1b", "E1a"), ("E2", "E1b"))
FIELDS = ("图号", "位置", "描述", "主菜", "可见配菜数", "说对配菜数", "虚构", "重复", "语病", "排名", "理由")


FINALISTS = ("E0","E1a","E6")
EXTRA = ("E3","E4","E5","E6")
COMPARISONS = PAIRS + tuple((name,"E0") for name in EXTRA) + (
    ("E1a","E3"),("E4","E3"),("E1a","E4"),("E5","E1b"),("E6","E2"),("E6","E5"),("E5","E3"),("E6","E3"),("E6","E4"),("E5","E4"),("E6","E1a")
)


def read(folder):
    rows = list(map(json.loads, (folder / "predictions.jsonl").read_text().splitlines()))
    data = {row["index"]: row for row in rows}
    if len(rows) != len(data):
        raise ValueError("duplicate indices")
    return data


def check(data, ids):
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate validation indices")
    for name, rows in data.items():
        if set(rows) != set(ids):
            raise ValueError(name)
        if any(rows[i][key] != data["E0"][i][key] for i in ids for key in ("category", "ground_truth")):
            raise ValueError("reference mismatch")


def repeated(row, n):
    tokens = row["prediction"].split()
    if n == 1:
        return any(a == b for a, b in zip(tokens, tokens[1:]))
    groups = list(zip(*(tokens[i:] for i in range(n))))
    return len(groups) != len(set(groups))


def literal(row):
    target = words(row["category"])
    text = words(row["prediction"])
    return any(text[i:i+len(target)] == target for i in range(len(text)))


def describe(rows):
    texts = [row["prediction"] for row in rows]
    return dict(count=len(rows), unique=len(set(texts)), literal=sum(map(literal, rows)),
                adjacent=sum(repeated(r, 1) for r in rows), trigram=sum(repeated(r, 3) for r in rows),
                unfinished=sum(not r["finished"] for r in rows), mean_words=float(np.mean([len(t.split()) for t in texts])),
                most_frequent=Counter(texts).most_common(3))


def compare(new, base):
    diff = np.array([a["metrics_scaled"]["CIDEr-D"] - b["metrics_scaled"]["CIDEr-D"] for a,b in zip(new, base, strict=True)])
    rng = np.random.default_rng(2026)
    means = np.concatenate([diff[rng.integers(len(diff), size=(100, len(diff)))].mean(1) for _ in range(20)])
    gained = [a["index"] for a,b in zip(new,base) if literal(a) and not literal(b)]
    lost = [a["index"] for a,b in zip(new,base) if literal(b) and not literal(a)]
    return dict(delta=float(diff.mean()), ci95=np.quantile(means, [.025,.975]).tolist(),
                gained=len(gained), lost=len(lost), gained_examples=gained[:10], lost_examples=lost[:10])


def summarize(data, ids):
    check(data,ids)
    ordered = {m:[rows[i] for i in ids] for m,rows in data.items()}
    return dict(models={m:describe(rows) for m,rows in ordered.items()},
                pairs={f"{m}-{b}":compare(ordered[m],ordered[b]) for m,b in COMPARISONS if m in ordered and b in ordered})


def balanced_positions(count):
    rng = random.Random(20261223)
    assignments = []
    while len(assignments) < count:
        base = rng.sample(FINALISTS, 3)
        assignments.extend(base[i:]+base[:i] for i in range(3))
    assignments = assignments[:count]
    rng.shuffle(assignments)
    return assignments


def pack(data, selection, root, dest, modes=MODELS):
    import pyarrow.parquet as pq
    if len(selection) != 100 or len({data["E0"][i]["category"] for i in selection}) != 100:
        raise ValueError("expected 100 distinct categories")
    if dest.exists():
        raise FileExistsError(dest)
    offset = 0
    selected = {}
    for part in sorted(root.glob("train-*.parquet")):
        table = pq.read_table(part, columns=["image","caption","cat"])
        for idx in selection:
            if offset <= idx < offset + len(table):
                selected[idx] = table.slice(idx - offset, 1).to_pylist()[0]
        offset += len(table)
    images = [selected[i] for i in selection]
    for i,row in zip(selection,images,strict=True):
        if row["caption"] != data["E0"][i]["ground_truth"] or row["cat"].lower() != data["E0"][i]["category"]:
            raise ValueError(i)
    dest.mkdir(parents=True)
    key = {}
    rng = random.Random(20261221 if modes == MODELS else 20261222)
    positions = balanced_positions(len(selection)) if modes == FINALISTS else None
    with (dest/"盲评.csv").open("w",encoding="utf-8-sig",newline="") as f:
        out = csv.writer(f)
        out.writerow(FIELDS)
        for number,(i,row) in enumerate(zip(selection,images),1):
            blob = row["image"]["bytes"]
            ext = "png" if blob.startswith(b"\x89PNG") else "jpg"
            filename = f"image_{number:03}.{ext}"
            (dest/filename).write_bytes(blob)
            models = positions[number-1] if positions else rng.sample(modes,len(modes))
            key[filename] = dict(index=i,models=models)
            for pos,m in zip("ABCDEFGH",models):
                out.writerow([filename,pos,data[m][i]["prediction"],*([""]*8)])
    (dest/"填写说明.txt").write_text("先看原图，记录可辨认的主要配菜数量，再逐句判断。同图的可见配菜数保持一致。\n主菜填 正确、错误、泛称、未知。未提主菜归入泛称。\n说对配菜数填非负整数。虚构、重复、语病填 是、否、未知。看不清请填未知。\n排名填 1 到本图描述总数，1 最好，允许并列。无法排名填未知。理由简述具体依据。\n请保留图号、位置和原始描述，保存为 UTF-8 CSV。\n")
    return key


def tally(path, key, data):
    with path.open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    modes = tuple(next(iter(key.values()))["models"])
    if any(sorted(x["models"])!=sorted(modes) for x in key.values()):
        raise ValueError("inconsistent mapping")
    positions = list("ABCDEFGH"[:len(modes)])
    allowed = ["未知"] + [str(i+1) for i in range(len(modes))]
    scored = {m:{} for m in modes}
    totals = {}
    for row in rows:
        file = row["图号"]
        entry = key[file]
        if row["位置"] not in positions:
            raise ValueError(file)
        m = entry["models"][positions.index(row["位置"])]
        if file in scored[m] or row["描述"] != data[m][entry["index"]]["prediction"]:
            raise ValueError(file)
        if row["主菜"] not in ("正确","错误","泛称","未知") or any(row[k] not in ("是","否","未知") for k in ("虚构","重复","语病")):
            raise ValueError(file)
        total, hit = int(row["可见配菜数"]), int(row["说对配菜数"])
        if not 0 <= hit <= total or totals.setdefault(file,total) != total or row["排名"] not in allowed:
            raise ValueError(file)
        scored[m][file] = row
    if any(set(scores) != set(key) for scores in scored.values()):
        raise ValueError("missing ratings")
    models = {}
    for m,ratings in scored.items():
        items = list(ratings.values())
        models[m] = {k:dict(Counter(r[k] for r in items)) for k in ("主菜","虚构","重复","语病")}
        models[m]["配菜召回率"] = sum(int(r["说对配菜数"]) for r in items)/sum(totals.values()) if sum(totals.values()) else None
    pairs = {}
    for m,b in COMPARISONS:
        if m not in modes or b not in modes:
            continue
        counts = Counter()
        for file in key:
            a,c = scored[m][file], scored[b][file]
            x,y = a["排名"],c["排名"]
            counts["未知" if "未知" in (x,y) else "胜" if x<y else "负" if x>y else "平"] += 1
            for k,label in (("主菜","错误"),("虚构","是")):
                if "未知" in (a[k],c[k]):
                    counts[k+"待核"] += 1
                elif (a[k]==label) != (c[k]==label):
                    counts[k+("新增" if a[k]==label else "减少")] += 1
        pairs[m+"-"+b] = dict(counts)
    return dict(models=models,pairs=pairs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("runs/frozen_5090/baseline_ep15/eval/epoch_13"))
    parser.add_argument("--results", type=Path, default=Path("results_grpo"))
    parser.add_argument("--parquet", type=Path)
    parser.add_argument("--ratings", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--second",action="store_true")
    group.add_argument("--finalists",action="store_true")
    args = parser.parse_args()
    modes = FINALISTS if args.finalists else ("E0",)+EXTRA if args.second else MODELS
    suffix = "_finalists" if args.finalists else "_second" if args.second else ""
    root = args.results
    data = {"E0":read(args.base)}
    data.update({m:read(root/m) for m in MODELS[1:]+EXTRA if (root/m/"predictions.jsonl").exists()})
    ids = json.loads(Path("artifacts/split.json").read_text())["val_indices"]
    report = summarize(data,ids)
    for mode,info in report["models"].items():
        folder = args.base if mode == "E0" else root/mode
        original = json.loads((folder/"eval_summary.json").read_text())
        if (original["split"],original["num_samples"],original["strategy"],original["beam_size"],original["length_penalty_alpha"]) != ("val",len(ids),"beam",3,.6):
            raise ValueError("evaluation protocol")
        info["metrics"] = original["scaled_scores"]
        info["cider"] = original["raw_scores"]["CIDEr-D"]*100
        if abs(info["cider"]-np.mean([r["metrics_scaled"]["CIDEr-D"] for r in data[mode].values()])) > .0001:
            raise ValueError("inconsistent predictions")
    for pair,stats in report["pairs"].items():
        a,b = pair.split("-")
        stats["delta"] = report["models"][a]["cider"] - report["models"][b]["cider"]
        if b=="E0":
            stats["within_two_points"] = stats["delta"] >= -2
    (root/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    if args.parquet:
        if not set(modes).issubset(data):
            raise ValueError("missing candidate predictions")
        key = pack(data,json.loads((root/"selection.json").read_text()),args.parquet,root/("blind"+suffix),modes)
        (root/("key"+suffix+".json")).write_text(json.dumps(key))
    if args.ratings:
        result = tally(args.ratings,json.loads((root/("key"+suffix+".json")).read_text()),data)
        (root/("human"+suffix+".json")).write_text(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()

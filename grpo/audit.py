import json
import math
import sys
from collections import Counter
from pathlib import Path


def audit(folder, order=None):
    samples = {"E3":0, "E4":4}.get(folder.name,8)
    batches = sorted((folder / "batches").glob("*.json"))
    stats = Counter()
    seen = []
    totals = []
    for file in batches:
        batch = json.loads(file.read_text())
        ids = batch["indices"]
        seen.extend(ids)
        report = batch["report"]
        n = len(ids)
        if report["seen"] != len(seen) or len(report["updates"]) != 2:
            raise ValueError(file)
        if any(len(batch[k]) != n*samples for k in ("dish","sentences","cider")):
            raise ValueError(file)
        if not all(math.isfinite(v) for u in report["updates"] for v in u):
            raise ValueError(file)
        if samples == 4:
            rewards = batch["cider"]
            for x,y in zip(rewards[::2],rewards[1::2],strict=True):
                stats["positive" if x>y else "negative" if x<y else "tie"] += 1
        for j in range(0,n*8 if samples==8 else 0,8):
            dish = batch["dish"][j:j+8]
            if len(set(dish)) == 1:
                stats[{-1:"all_negative",0:"all_neutral",1:"all_positive"}[dish[0]]] += 1
            else:
                stats["mixed"] += 1
            if max(dish) < 1:
                stats["no_positive"] += 1
        totals.append(report)
    if order is not None and order != seen:
        raise ValueError("sample order differs")
    if len(seen)!=len(set(seen)):
        raise ValueError("duplicate training IDs")
    return seen, dict(groups=dict(stats),images=len(seen),updates=len(totals)*2,seconds=totals[-1]["elapsed"],
                      peak_mib=max(r["peak_mib"] for r in totals),last_kl=totals[-1]["updates"][-1][2] if samples==8 else None,
                      max_grad_norm=max(u[3] for r in totals for u in r["updates"]))


def main():
    root = Path(sys.argv[1])
    order = None
    records = {}
    expected = set(json.loads(Path("artifacts/split.json").read_text())["train_indices"])
    for mode in ("E1a","E1b","E2"):
        order, records[mode] = audit(root / mode, order)
        if set(order) != expected:
            raise ValueError(mode)
    if len(sys.argv)>2:
        for mode in ("E3","E4","E5","E6"):
            _,records[mode] = audit(Path(sys.argv[2])/mode,order)
    print(json.dumps(records,indent=2))


if __name__ == "__main__":
    main()

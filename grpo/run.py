import argparse
import copy
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from data import CaptionCollator, CaptionRecords, CaptionTokenizer, FoodCaptionDataset, load_split, seed_everything
from infer import load_model_from_checkpoint
from metrics import evaluate_model_on_dataset, generate_dataset_predictions, tokenize_for_eval
from grpo.policy import Policy, advantages, objective, sample, logp, combined, scst_loss
from grpo.reward import Names, Cider


def datasets(root, cfg):
    import pyarrow.parquet as pq
    files = sorted(root.glob("train-*.parquet"))
    if len(files) != 7:
        raise ValueError(files)
    table = pq.read_table(files, columns=["cat", "caption", "image"])
    rec = CaptionRecords(table["cat"].to_pylist(), table["caption"].to_pylist(), [s.as_py() for s in table["image"]])
    split = load_split("artifacts/split.json", len(rec))
    train, val = split["train_indices"], split["val_indices"]
    classes = sorted({rec.cats[i] for i in train})
    if (len(classes), len(train), len(val)) != (494, 17775, 1976) or set(train) & (set(val) | set(split["test_leaked_indices"])):
        raise ValueError("wrong split")
    tok = CaptionTokenizer.load("artifacts/tokenizer.json", cfg)
    return rec, train, val, classes, tok


def save(path, data):
    tmp = path.with_suffix(".partial")
    torch.save(data, tmp)
    tmp.replace(path)


def fit(args, folder, net, cfg, rec, indices, classes, tok, rules, scorer):
    device = next(net.parameters()).device
    reference = None if args.mode in ("E3","E4") else copy.deepcopy(net).requires_grad_(False).eval()
    opt = net.optimizer()
    model_path = folder / "state.pt"
    start = 0
    seed_everything(2026)
    order = random.Random(2026).sample(indices, len(indices))
    if args.pilot:
        order = order[:128]
    if model_path.exists():
        saved = torch.load(model_path, map_location="cpu", weights_only=True)
        if saved["classes"] != classes or saved["mode"] != args.mode:
            raise ValueError("incompatible state")
        net.load_state_dict(saved["net"])
        opt.load_state_dict(saved["opt"])
        start = saved["seen"]
        torch.cuda.set_rng_state(saved["rng"])
        del saved
    dataset = FoodCaptionDataset(rec, tok, "val", order[start:], cfg)
    loader = DataLoader(dataset, batch_size=16, num_workers=2, collate_fn=CaptionCollator(), pin_memory=True)
    seen = start
    tick = time.monotonic()
    prev = tick
    torch.cuda.reset_peak_memory_stats()
    evidence = folder / "batches"
    evidence.mkdir(exist_ok=True)
    for batch in loader:
        idx = batch["indices"].tolist()
        n = len(idx)
        if idx != order[seen:seen + min(16, len(order) - seen)]:
            raise RuntimeError("incomplete batch")
        imgs = batch["images"].to(device)
        labels = torch.tensor([classes.index(c) for c in batch["cats"]], device=device)
        targets = batch["token_ids"].to(device) if args.mode in ("E3", "E5", "E6") else None
        stats, texts, scores, names = [], [], [], []
        ids = mask = None
        zero = imgs.new_zeros(())
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            if args.mode != "E3" and (step == 0 or args.mode == "E4"):
                paired = args.mode == "E4"
                group = 2 if paired else 8
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    ids, old, mask = sample(net.dec, net.enc(imgs), cfg, group, paired)
                    if not paired:
                        ref = logp(reference.dec, reference.enc(imgs), ids, mask, cfg)
                sentences = [tok.decode(row) for row in ids.tolist()]
                values = [scorer(idx[j // group], t) for j, t in enumerate(sentences)]
                ratings = [rules.score(t, rec.cats[idx[j // group]]) for j, t in enumerate(sentences)]
                texts.extend(sentences)
                scores.extend(values)
                names.extend(ratings)
                cider = torch.tensor(values, device=device, dtype=torch.float32).reshape(n, group)
                dish = torch.tensor(ratings, device=device).reshape(n, group)
                if paired:
                    ids, mask, old = ids[::2], mask[::2], old[::2]
                else:
                    adv = advantages(cider if args.mode == "E1a" else cider + dish)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(imgs, ids, mask, cfg, labels, targets)
                current, cls = out[:2]
                ce = out[2] if targets is not None else zero
                if args.mode == "E3":
                    pg, kl = zero, zero
                elif args.mode == "E4":
                    pg, kl = scst_loss(current, mask, cider), zero
                else:
                    pg, kl = objective(current, old, ref, mask, adv)
                loss = combined(args.mode, pg, ce, cls)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            if net.head is not None and seen == 0:
                before = net.head.weight.detach().clone()
            opt.step()
            if net.head is not None and seen == 0 and torch.equal(before, net.head.weight):
                raise RuntimeError("head not updated")
            stats.append([float(v.detach()) for v in (pg, cls, kl, norm, (current - old)[mask].abs().mean() if current is not None else zero, ce)])
        seen += n
        now = time.monotonic()
        report = dict(seen=seen, seconds=round(now-prev, 3), elapsed=round(now-tick, 2), peak_mib=round(torch.cuda.max_memory_allocated()/2**20), cider=sum(scores)/len(scores) if scores else None, correct=names.count(1), wrong=names.count(-1), updates=stats)
        prev = now
        (evidence / f"{seen:05}.json").write_text(json.dumps(dict(report=report, indices=idx, sentences=texts, cider=scores, dish=names), allow_nan=False))
        if args.pilot or seen % 320 == 0 or seen == len(order):
            print(json.dumps(report), flush=True)
        if seen % 1600 == 0 or seen == len(order):
            save(model_path, dict(net=net.state_dict(), opt=opt.state_dict(), classes=classes, seen=seen, mode=args.mode, rng=torch.cuda.get_rng_state()))
    if seen != len(order):
        raise RuntimeError("partial epoch")
    reloaded = torch.load(model_path, map_location="cpu", weights_only=True)
    if any(not torch.equal(v.cpu(), reloaded["net"][k]) for k, v in net.state_dict().items()):
        raise RuntimeError("checkpoint mismatch")
    print("checkpoint verified", seen, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["probe", "E1a", "E1b", "E2", "E3", "E4", "E5", "E6"])
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--root", type=Path, default=Path("parquet"))
    parser.add_argument("--base", type=Path, default=Path("../nndl-foodlens-vit/runs/baseline_ep15"))
    parser.add_argument("--output", type=Path, default=Path("runs/grpo"))
    args = parser.parse_args()
    seed_everything()
    torch.set_num_threads(4)
    enc, dec, cfg, meta = load_model_from_checkpoint(args.base / "epoch_13.pt", device="cuda")
    rec, train, val, classes, tok = datasets(args.root, cfg)
    valid = FoodCaptionDataset(rec, tok, "val", val, cfg)
    base = list(map(json.loads, (args.base / "eval/epoch_13/predictions.jsonl").read_text().splitlines()))
    if [r["index"] for r in base] != val or any(rec.captions[r["index"]] != r["ground_truth"] or rec.cats[r["index"]] != r["category"] for r in base):
        raise RuntimeError("E0 alignment")
    rules = Names(classes, {"apple_strudel": ["apple strudels"]})
    rules.screen((rec.captions[i], rec.cats[i]) for i in train)
    print("neutral pairs",len(rules.ambiguous),flush=True)
    if args.mode == "probe":
        check = FoodCaptionDataset(rec, tok, "val", val[:32], cfg)
        rows, _ = generate_dataset_predictions(enc, dec, check, tok, cfg, device="cuda", batch_size=32)
        matches = sum(a["prediction"] == b["prediction"] for a, b in zip(rows, base))
        print("matching predictions", matches, "of 32")
        if matches != 32:
            raise RuntimeError("E0 mismatch")
        return
    folder = args.output / ("pilot" if args.pilot else "full") / args.mode
    folder.mkdir(exist_ok=True, parents=True)
    refs = {i:rec.captions[i] for i in train}
    tokenized, _ = tokenize_for_eval(refs, {i:"a" for i in train})
    scorer = Cider({i:v[0] for i,v in tokenized.items()})
    model = Policy(enc, dec, len(classes) if args.mode in ("E2","E6") else 0).cuda().eval()
    fit(args, folder, model, cfg, rec, train, classes, tok, rules, scorer)
    if not args.pilot:
        torch.cuda.empty_cache()
        result = evaluate_model_on_dataset(enc, dec, valid, tok, config=cfg, device="cuda", batch_size=32, num_workers=2, output_dir=folder)
        if [r["index"] for r in result["predictions"]] != val:
            raise RuntimeError("validation alignment")
        print(result["summary"]["scaled_scores"])


if __name__ == "__main__":
    main()

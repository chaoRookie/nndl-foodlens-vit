import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from task2.data import atomic_write_json, load_jsonl_records

SAM_MODEL_ID = "facebook/sam-vit-base"
DA2_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
ACTIVE_H = 288
ACTIVE_W = 384


def compute_sam_channels_from_masks(masks_bool, iou_scores, out_h=ACTIVE_H, out_w=ACTIVE_W):
    import torch
    import torch.nn.functional as F

    if masks_bool.size == 0:
        zeros = np.zeros((4, out_h, out_w), dtype=np.float32)
        return zeros, [0.0, 0.0, 0.0, 0.0, 0.0]

    h, w = masks_bool.shape[1], masks_bool.shape[2]
    total_px = float(h * w)
    order = np.argsort(-iou_scores)
    kept = []
    kept_areas = []

    for idx in order:
        if float(iou_scores[idx]) < 0.72:
            continue
        m = masks_bool[idx]
        area = float(m.sum()) / total_px
        if area < 0.002 or area > 0.82:
            continue
        duplicate = False
        for prev in kept:
            inter = float(np.logical_and(m, prev).sum())
            union = float(np.logical_or(m, prev).sum())
            if union > 0 and (inter / union) > 0.80:
                duplicate = True
                break
        if not duplicate:
            kept.append(m)
            kept_areas.append(area)
        if len(kept) >= 24:
            break

    if not kept:
        zeros = np.zeros((4, out_h, out_w), dtype=np.float32)
        return zeros, [0.0, 0.0, 0.0, 0.0, 0.0]

    fg_mask = np.zeros((h, w), dtype=np.float32)
    boundary = np.zeros((h, w), dtype=np.float32)
    area_map = np.ones((h, w), dtype=np.float32) * 2.0
    density = np.zeros((h, w), dtype=np.float32)

    for m, area in zip(kept, kept_areas):
        mf = m.astype(np.float32)
        fg_mask = np.maximum(fg_mask, mf)
        density += mf
        gx = np.abs(np.diff(mf, axis=1, prepend=mf[:, :1]))
        gy = np.abs(np.diff(mf, axis=0, prepend=mf[:1, :]))
        edge = np.clip(gx + gy, 0.0, 1.0)
        boundary = np.maximum(boundary, edge)
        area_map = np.where(m & (area < area_map), area, area_map)

    area_map = np.where(area_map > 1.5, 0.0, area_map).astype(np.float32)
    density_norm = np.clip(density / 6.0, 0.0, 1.0).astype(np.float32)

    stacked = np.stack([fg_mask, boundary, area_map, density_norm], axis=0)
    tensor = torch.from_numpy(stacked).unsqueeze(0)
    resized = F.interpolate(tensor, size=(out_h, out_w), mode="bilinear", align_corners=False).squeeze(0).numpy()
    resized = np.clip(resized, 0.0, 1.0).astype(np.float32)

    fg_frac = float(resized[0].mean())
    bd_frac = float(resized[1].mean())
    n_seg_norm = min(len(kept), 20) / 20.0
    max_area = float(max(kept_areas))
    fg_pixels = resized[0] > 0.5
    mean_fg_area = float(resized[2][fg_pixels].mean()) if fg_pixels.any() else 0.0
    stats = [fg_frac, bd_frac, n_seg_norm, max_area, mean_fg_area]
    return resized, stats


def compute_da2_channels_from_depth(depth_2d, out_h=ACTIVE_H, out_w=ACTIVE_W):
    import torch
    import torch.nn.functional as F

    d = depth_2d.astype(np.float32)
    d_min = float(np.percentile(d, 1.0))
    d_max = float(np.percentile(d, 99.0))
    denom = max(d_max - d_min, 1e-6)
    d_norm = np.clip((d - d_min) / denom, 0.0, 1.0)

    h, w = d_norm.shape
    bh = max(1, int(round(h * 0.08)))
    bw = max(1, int(round(w * 0.08)))
    border_vals = np.concatenate(
        [
            d_norm[:bh, :].ravel(),
            d_norm[-bh:, :].ravel(),
            d_norm[:, :bw].ravel(),
            d_norm[:, -bw:].ravel(),
        ]
    )
    plate_median = float(np.median(border_vals))
    rel_height = np.clip(d_norm - plate_median, 0.0, 1.0)

    gx = np.diff(d_norm, axis=1, prepend=d_norm[:, :1])
    gy = np.diff(d_norm, axis=0, prepend=d_norm[:1, :])
    grad = np.sqrt(gx * gx + gy * gy)
    g99 = max(float(np.percentile(grad, 99.0)), 1e-6)
    grad_norm = np.clip(grad / g99, 0.0, 1.0)

    stacked = np.stack([d_norm, rel_height, grad_norm], axis=0).astype(np.float32)
    tensor = torch.from_numpy(stacked).unsqueeze(0)
    resized = F.interpolate(tensor, size=(out_h, out_w), mode="bilinear", align_corners=False).squeeze(0).numpy()
    resized = np.clip(resized, 0.0, 1.0).astype(np.float32)

    mean_rh = float(resized[1].mean())
    p95_rh = float(np.percentile(resized[1], 95.0))
    std_rh = float(resized[1].std())
    return resized, [mean_rh, p95_rh, std_rh]


def compute_cross_modal_stats(sam_channels, da2_channels):
    fg = sam_channels[0]
    rh = da2_channels[1]
    grad = da2_channels[2]
    vol_integral = float((fg * rh).mean())
    fg_sum = float(fg.sum())
    fg_grad = float((fg * grad).sum() / (fg_sum + 1e-6))
    return [vol_integral, fg_grad]


def build_regular_grid_points(width, height, grid_n=8, margin=0.08):
    xs = np.linspace(width * margin, width * (1.0 - margin), grid_n)
    ys = np.linspace(height * margin, height * (1.0 - margin), grid_n)
    pts = []
    for y in ys:
        for x in xs:
            pts.append([[float(x), float(y)]])
    return pts


def extract_all_geo_features(
    data_root,
    output_dir,
    splits=("train", "val", "test"),
    sam_model_id=SAM_MODEL_ID,
    da2_model_id=DA2_MODEL_ID,
    grid_n=8,
    da2_batch_size=32,
    device=None,
    limit=None,
):
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation, SamModel, SamProcessor

    dev = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(data_root)
    out_root = Path(output_dir)
    sam_dir = out_root / "sam"
    da2_dir = out_root / "da2"
    sam_dir.mkdir(parents=True, exist_ok=True)
    da2_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for sp in splits:
        records.extend(load_jsonl_records(root, sp))
    if limit is not None:
        records = records[: int(limit)]

    global_geo_path = out_root / "global_geo.json"
    global_geo = json.loads(global_geo_path.read_text(encoding="utf-8")) if global_geo_path.exists() else {}
    sam_stats_cache = {}
    da2_stats_cache = {}

    t0 = time.perf_counter()
    need_da2 = [rec for rec in records if not (da2_dir / f"{rec['dish_id']}.npy").exists()]
    if need_da2:
        da2_proc = AutoImageProcessor.from_pretrained(da2_model_id)
        da2_model = AutoModelForDepthEstimation.from_pretrained(da2_model_id).to(dev)
        da2_model.eval()
        for start in range(0, len(need_da2), da2_batch_size):
            chunk = need_da2[start : start + da2_batch_size]
            pil_imgs = []
            for rec in chunk:
                with Image.open(root / rec["image"]) as img:
                    pil_imgs.append(img.convert("RGB"))
            inputs = da2_proc(images=pil_imgs, return_tensors="pt").to(dev)
            with torch.no_grad():
                if dev.type == "cuda":
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        pred_depth = da2_model(**inputs).predicted_depth
                else:
                    pred_depth = da2_model(**inputs).predicted_depth
            depths = pred_depth.float().cpu().numpy()
            for rec, d2d in zip(chunk, depths):
                did = rec["dish_id"]
                ch, st = compute_da2_channels_from_depth(d2d)
                np.save(da2_dir / f"{did}.npy", ch.astype(np.float16))
                da2_stats_cache[did] = st
            if (start // da2_batch_size) % 20 == 0 or start + da2_batch_size >= len(need_da2):
                print(
                    f"[DA2] {min(start + da2_batch_size, len(need_da2))}/{len(need_da2)} "
                    f"elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
        del da2_model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    t_da2 = time.perf_counter() - t0

    t1 = time.perf_counter()
    need_sam = [rec for rec in records if not (sam_dir / f"{rec['dish_id']}.npy").exists()]
    if need_sam:
        sam_proc = SamProcessor.from_pretrained(sam_model_id)
        sam_model = SamModel.from_pretrained(sam_model_id).to(dev)
        sam_model.eval()
        grid_pts_cache = {}
        for idx, rec in enumerate(need_sam, start=1):
            did = rec["dish_id"]
            with Image.open(root / rec["image"]) as img:
                pil_img = img.convert("RGB")
            w, h = pil_img.size
            if (w, h) not in grid_pts_cache:
                pts = build_regular_grid_points(w, h, grid_n=grid_n)
                labels = [[1] for _ in pts]
                grid_pts_cache[(w, h)] = (pts, labels)
            pts, labels = grid_pts_cache[(w, h)]
            inputs = sam_proc(
                images=pil_img,
                input_points=[pts],
                input_labels=[labels],
                return_tensors="pt",
            ).to(dev)
            with torch.no_grad():
                if dev.type == "cuda":
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        outputs = sam_model(**inputs, multimask_output=True)
                else:
                    outputs = sam_model(**inputs, multimask_output=True)
            pred_masks = outputs.pred_masks[0].float().cpu().numpy()
            iou_scores = outputs.iou_scores[0].float().cpu().numpy()
            best_idx = np.argmax(iou_scores, axis=-1)
            n_pts = pred_masks.shape[0]
            chosen_masks = pred_masks[np.arange(n_pts), best_idx]
            chosen_ious = iou_scores[np.arange(n_pts), best_idx]

            mask_h, mask_w = chosen_masks.shape[1], chosen_masks.shape[2]
            scale = max(mask_w, mask_h) / float(max(w, h))
            valid_w = max(1, min(mask_w, int(round(w * scale))))
            valid_h = max(1, min(mask_h, int(round(h * scale))))
            cropped = chosen_masks[:, :valid_h, :valid_w] > 0.0

            ch, st = compute_sam_channels_from_masks(cropped, chosen_ious)
            np.save(sam_dir / f"{did}.npy", np.round(ch * 255.0).clip(0, 255).astype(np.uint8))
            sam_stats_cache[did] = st
            if idx % 200 == 0 or idx == len(need_sam):
                print(
                    f"[SAM] {idx}/{len(need_sam)} elapsed={time.perf_counter() - t1:.1f}s",
                    flush=True,
                )
        del sam_model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    t_sam = time.perf_counter() - t1

    for rec in records:
        did = rec["dish_id"]
        if did in global_geo and len(global_geo[did]) == 10:
            continue
        sam_ch = np.load(sam_dir / f"{did}.npy").astype(np.float32) / 255.0
        da2_ch = np.load(da2_dir / f"{did}.npy").astype(np.float32)
        if did in sam_stats_cache:
            s_st = sam_stats_cache[did]
        else:
            fg_px = sam_ch[0] > 0.5
            s_st = [
                float(sam_ch[0].mean()),
                float(sam_ch[1].mean()),
                float(min(sam_ch[3].max() * 6.0, 20.0) / 20.0),
                float(sam_ch[2].max()),
                float(sam_ch[2][fg_px].mean()) if fg_px.any() else 0.0,
            ]
        if did in da2_stats_cache:
            d_st = da2_stats_cache[did]
        else:
            d_st = [
                float(da2_ch[1].mean()),
                float(np.percentile(da2_ch[1], 95.0)),
                float(da2_ch[1].std()),
            ]
        cross_st = compute_cross_modal_stats(sam_ch, da2_ch)
        global_geo[did] = [round(float(x), 6) for x in (s_st + d_st + cross_st)]

    atomic_write_json(global_geo_path, global_geo)
    meta = {
        "sam_model_id": sam_model_id,
        "da2_model_id": da2_model_id,
        "grid_n": grid_n,
        "active_hw": [ACTIVE_H, ACTIVE_W],
        "num_records": len(records),
        "da2_sec": round(t_da2, 2),
        "sam_sec": round(t_sam, 2),
    }
    atomic_write_json(out_root / "geo_extract_meta.json", meta)
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description="Extract label-free SAM + DA2 features from RGB")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sam-model", default=SAM_MODEL_ID)
    parser.add_argument("--da2-model", default=DA2_MODEL_ID)
    parser.add_argument("--grid-n", type=int, default=8)
    parser.add_argument("--da2-batch-size", type=int, default=32)
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    meta = extract_all_geo_features(
        data_root=args.data_root,
        output_dir=args.output_dir,
        sam_model_id=args.sam_model,
        da2_model_id=args.da2_model,
        grid_n=args.grid_n,
        da2_batch_size=args.da2_batch_size,
        device=args.device,
        limit=args.limit,
    )
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()

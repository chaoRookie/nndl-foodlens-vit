import json

import numpy as np

from task2.data import GeoFeatureStore
from task2.extract_geo_features import (
    ACTIVE_H,
    ACTIVE_W,
    compute_cross_modal_stats,
    compute_da2_channels_from_depth,
    compute_sam_channels_from_masks,
)


def test_sam_and_da2_channel_builders():
    masks = np.zeros((3, 96, 128), dtype=bool)
    masks[0, 20:60, 30:70] = True
    masks[1, 20:60, 30:70] = True
    masks[2, 50:80, 70:110] = True
    ious = np.array([0.92, 0.85, 0.88], dtype=np.float32)

    sam_ch, sam_st = compute_sam_channels_from_masks(masks, ious)
    assert sam_ch.shape == (4, ACTIVE_H, ACTIVE_W)
    assert sam_ch.min() >= 0.0 and sam_ch.max() <= 1.0
    assert len(sam_st) == 5
    assert sam_st[0] > 0.0

    empty_ch, empty_st = compute_sam_channels_from_masks(np.zeros((0, 96, 128), dtype=bool), np.zeros((0,), dtype=np.float32))
    assert empty_ch.shape == (4, ACTIVE_H, ACTIVE_W)
    assert empty_st == [0.0, 0.0, 0.0, 0.0, 0.0]

    depth = np.full((96, 128), 10.0, dtype=np.float32)
    depth[30:70, 40:90] = 25.0
    da2_ch, da2_st = compute_da2_channels_from_depth(depth)
    assert da2_ch.shape == (3, ACTIVE_H, ACTIVE_W)
    assert da2_ch.min() >= 0.0 and da2_ch.max() <= 1.0
    assert len(da2_st) == 3
    assert da2_ch[1].max() > 0.5

    cross_st = compute_cross_modal_stats(sam_ch, da2_ch)
    assert len(cross_st) == 2 and cross_st[0] >= 0.0


def test_geo_feature_store_modal_switches(tmp_path):
    (tmp_path / "sam").mkdir(parents=True)
    (tmp_path / "da2").mkdir(parents=True)
    np.save(tmp_path / "sam" / "d1.npy", np.full((4, ACTIVE_H, ACTIVE_W), 128, dtype=np.uint8))
    np.save(tmp_path / "da2" / "d1.npy", np.full((3, ACTIVE_H, ACTIVE_W), 0.5, dtype=np.float16))
    (tmp_path / "global_geo.json").write_text(
        json.dumps({"d1": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]}),
        encoding="utf-8",
    )

    st_sam = GeoFeatureStore(tmp_path, use_sam=True, use_da2=False)
    aux_s, glob_s = st_sam.load_item("d1")
    assert aux_s.shape == (4, ACTIVE_H, ACTIVE_W)
    assert glob_s.shape == (10,) and glob_s[5:].abs().sum().item() == 0.0

    st_da2 = GeoFeatureStore(tmp_path, use_sam=False, use_da2=True)
    aux_d, glob_d = st_da2.load_item("d1")
    assert aux_d.shape == (3, ACTIVE_H, ACTIVE_W)
    assert glob_d[:5].abs().sum().item() == 0.0 and glob_d[8:].abs().sum().item() == 0.0

    st_both = GeoFeatureStore(tmp_path, use_sam=True, use_da2=True)
    aux_b, glob_b = st_both.load_item("d1")
    assert aux_b.shape == (7, ACTIVE_H, ACTIVE_W)
    assert glob_b[8].item() > 0.0

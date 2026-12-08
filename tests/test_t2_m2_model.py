import json

import torch

from task2.config import Task2Config
from task2.data import BOS_ID, EOS_ID, IngredientVocab, PAD_ID, SPECIAL_TOKENS, TOP_JSON_KEYS
from task2.model import FoodLensTask2B2Model, FoodLensTask2Seq2SeqModel
from task2.train import compute_b2_loss


def _tiny_config(**overrides):
    base = dict(
        image_size=64,
        patch_size=16,
        embed_dim=64,
        enc_num_layers=2,
        enc_num_heads=4,
        dec_num_layers=2,
        dec_num_heads=4,
        dec_ffn_dim=128,
        item_head_hidden=32,
        global_head_hidden=64,
        vit_pretrained=False,
        enc_embed_drop=0.0,
        enc_attn_drop=0.0,
        enc_proj_drop=0.0,
        dec_dropout=0.0,
        head_dropout=0.0,
    )
    base.update(overrides)
    return Task2Config(**base)


def test_b2_forward_shapes_and_causal_mask():
    torch.manual_seed(0)
    cfg = _tiny_config()
    model = FoodLensTask2B2Model(cfg, vocab_size=20)
    model.eval()

    images = torch.randn(2, 3, 64, 64)
    dec_in_a = torch.tensor([[BOS_ID, 5, 7, 9], [BOS_ID, 4, PAD_ID, PAD_ID]], dtype=torch.long)
    dec_in_b = torch.tensor([[BOS_ID, 5, 7, 12], [BOS_ID, 4, PAD_ID, PAD_ID]], dtype=torch.long)

    out_a = model(images, dec_in_a)
    out_b = model(images, dec_in_b)

    assert out_a["name_logits"].shape == (2, 4, 20)
    assert out_a["item_weight_log"].shape == (2, 4)
    assert out_a["global_log"].shape == (2, 5)
    assert torch.allclose(out_a["name_logits"][:, :3, :], out_b["name_logits"][:, :3, :], atol=1e-5)
    assert torch.allclose(out_a["item_weight_log"][:, :3], out_b["item_weight_log"][:, :3], atol=1e-5)


def test_f2_zero_init_strict_equivalence_and_gradient_flow():
    torch.manual_seed(7)
    cfg_rgb = _tiny_config(use_sam=False, use_da2=False)
    cfg_f2 = _tiny_config(use_sam=True, use_da2=True)
    m_rgb = FoodLensTask2B2Model(cfg_rgb, vocab_size=15)
    m_f2 = FoodLensTask2B2Model(cfg_f2, vocab_size=15)

    m_f2.encoder.load_state_dict(m_rgb.encoder.state_dict())
    m_f2.decoder.load_state_dict(m_rgb.decoder.state_dict())
    m_f2.item_weight_head.load_state_dict(m_rgb.item_weight_head.state_dict())
    m_f2.global_head.load_state_dict(m_rgb.global_head.state_dict())
    m_rgb.eval()
    m_f2.eval()

    images = torch.randn(2, 3, 64, 64)
    dec_in = torch.tensor([[BOS_ID, 4, 6], [BOS_ID, 5, PAD_ID]], dtype=torch.long)
    aux_map = torch.randn(2, 7, 64, 64) * 5.0
    global_geo = torch.randn(2, 10) * 5.0

    out_rgb = m_rgb(images, dec_in)
    out_f2 = m_f2(images, dec_in, aux_map=aux_map, global_geo=global_geo)

    assert torch.allclose(out_rgb["name_logits"], out_f2["name_logits"], atol=1e-6)
    assert torch.allclose(out_rgb["item_weight_log"], out_f2["item_weight_log"], atol=1e-6)
    assert torch.allclose(out_rgb["global_log"], out_f2["global_log"], atol=1e-6)

    m_f2.train()
    token_ids = torch.tensor([[BOS_ID, 4, 6, EOS_ID], [BOS_ID, 5, EOS_ID, PAD_ID]], dtype=torch.long)
    batch = {
        "token_ids": token_ids,
        "item_weight_targets": torch.tensor([[0.0, 50.0, 20.0], [0.0, 30.0, 0.0]], dtype=torch.float32),
        "item_weight_mask": torch.tensor([[False, True, True], [False, True, False]], dtype=torch.bool),
        "global_targets": torch.tensor([[80.0, 120.0, 10.0, 5.0, 12.0], [30.0, 40.0, 2.0, 1.0, 6.0]], dtype=torch.float32),
    }
    outputs = m_f2(images, token_ids[:, :-1], aux_map=aux_map, global_geo=global_geo)
    losses = compute_b2_loss(outputs, batch, cfg_f2)
    losses["loss"].backward()

    assert m_f2.fusion.spatial_gate.grad is not None and m_f2.fusion.spatial_gate.grad.abs().sum() > 0
    assert m_f2.fusion.global_gate.grad is not None and m_f2.fusion.global_gate.grad.abs().sum() > 0
    assert m_f2.encoder.cls_token.grad is not None and m_f2.encoder.cls_token.grad.abs().sum() > 0
    assert m_f2.item_weight_head[-1].weight.grad is not None
    assert m_f2.global_head[-1].weight.grad is not None


def test_b2_predict_deterministic_100pct_valid_json():
    torch.manual_seed(42)
    vocab = IngredientVocab(list(SPECIAL_TOKENS) + [f"food_{i}" for i in range(16)])
    cfg = _tiny_config(min_items=1, max_items=8)
    model = FoodLensTask2B2Model(cfg, vocab_size=len(vocab))
    images = torch.randn(4, 3, 64, 64)
    preds = model.predict(images, vocab)
    assert len(preds) == 4
    for pred in preds:
        parsed = json.loads(pred["prediction_text"])
        assert tuple(parsed.keys()) == TOP_JSON_KEYS
        assert 1 <= len(parsed["items"]) <= 8
        names = [it["name"] for it in parsed["items"]]
        assert len(names) == len(set(names))
        weights = [it["weight_g"] for it in parsed["items"]]
        assert all(w >= 0.0 for w in weights)
        assert weights == sorted(weights, reverse=True)


def test_seq2seq_model_forward_and_predict():
    torch.manual_seed(11)
    cfg = _tiny_config(arch="seq2seq", seq2seq_max_len=16)
    model = FoodLensTask2Seq2SeqModel(cfg, vocab_size=32)

    class DummyTok:
        def decode(self, ids):
            return "tok_" + "_".join(str(i) for i in ids)

    images = torch.randn(2, 3, 64, 64)
    dec_in = torch.tensor([[BOS_ID, 5, 6], [BOS_ID, 7, PAD_ID]], dtype=torch.long)
    out = model(images, dec_in)
    assert out["name_logits"].shape == (2, 3, 32)
    preds = model.predict(images, DummyTok(), max_len=12)
    assert len(preds) == 2
    assert all("prediction_text" in p for p in preds)

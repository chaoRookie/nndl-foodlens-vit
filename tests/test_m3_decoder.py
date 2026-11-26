import ast
import copy
import math
import sys
import tokenize
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO_ROOT))

import decoder as decoder_module
from config import Config
from decoder import (
    DecoderLayer,
    MultiHeadAttention,
    SinusoidalPositionEncoding,
    TransformerDecoder,
    beam_search_decode,
    build_decoder,
    build_self_attention_mask,
    generate,
    greedy_decode,
    no_repeat_ngram_banned_tokens,
    sinusoidal_table,
)
from encoder import build_encoder

M3_FILES = [REPO_ROOT / "decoder.py", Path(__file__).resolve()]
BLACK_BOX_ATTRIBUTES = {
    "MultiheadAttention", "TransformerDecoder", "TransformerDecoderLayer", "TransformerEncoder",
    "TransformerEncoderLayer", "Transformer", "scaled_dot_product_attention", "multi_head_attention_forward",
}
BLACK_BOX_TYPES = (nn.MultiheadAttention, nn.TransformerDecoder, nn.TransformerDecoderLayer, nn.Transformer)
NEG_INF = float("-inf")


def small_decoder(**changes):
    options = {"vocab_size": 40, "embed_dim": 32, "num_layers": 2, "num_heads": 4, "ffn_dim": 64}
    options.update(changes)
    return TransformerDecoder(**options)


def log_distribution(probabilities, vocab_size):
    probs = torch.zeros(vocab_size, dtype=torch.float64)
    for token, value in probabilities.items():
        probs[token] = value
    rest = [token for token in range(vocab_size) if token not in probabilities]
    remaining = 1.0 - sum(probabilities.values())
    if rest and remaining > 1e-12:
        probs[rest] = remaining / len(rest)
    return torch.log(probs).to(torch.float32)


class ScriptedScorer:
    def __init__(self, rule, vocab_size=10):
        self.rule = rule
        self.vocab_size = vocab_size
        self.calls = 0

    def __call__(self, token_ids, memory):
        self.calls += 1
        batch, length = token_ids.shape
        logits = torch.zeros(batch, length, self.vocab_size)
        for row in range(batch):
            body = tuple(token_ids[row, 1:].tolist())
            assert int(token_ids[row, 0]) == 2
            logits[row, -1] = log_distribution(self.rule(body, int(memory[row, 0, 0])), self.vocab_size)
        return logits


def one_image():
    return torch.zeros(1, 1, 1)


def trigram_counts(tokens):
    counts = {}
    for start in range(len(tokens) - 2):
        key = tuple(tokens[start : start + 3])
        counts[key] = counts.get(key, 0) + 1
    return counts


@pytest.fixture(scope="module")
def full():
    torch.manual_seed(2026)
    decoder = build_decoder()
    memory = torch.randn(2, 576, 768)
    return decoder, memory


def test_config_holds_locked_m3_values():
    config = Config()
    assert (config.dec_num_layers, config.dec_num_heads, config.embed_dim, config.dec_ffn_dim) == (4, 12, 768, 3072)
    assert (config.dec_pre_norm, config.dec_dropout, config.dec_layer_norm_eps) == (True, 0.1, 1e-5)
    assert (config.tie_weights, config.out_bias) == (True, False)
    assert (config.decode_strategy, config.beam_size, config.length_penalty_alpha) == ("beam", 3, 0.6)
    assert (config.min_len, config.max_len, config.no_repeat_ngram_size) == (5, 50, 0)
    decoder = build_decoder(config)
    assert decoder.vocab_size == 1750 and len(decoder.layers) == 4 and decoder.pre_norm is True
    for layer in decoder.layers:
        assert isinstance(layer, DecoderLayer) and layer.pre_norm is True
        assert layer.self_attn.num_heads == 12 and layer.cross_attn.num_heads == 12
        assert (layer.ffn.fc1.out_features, layer.ffn.fc2.in_features) == (3072, 3072)
        assert isinstance(layer.ffn.act, nn.GELU)
    assert build_decoder(config, vocab_size=1234).vocab_size == 1234
    assert sum(parameter.numel() for parameter in decoder.parameters()) == 39_152_640


def test_forward_shape_long_sentence_and_entry_gate(full):
    decoder, memory = full
    decoder.eval()
    token_ids = torch.randint(4, 1750, (2, 9), generator=torch.Generator().manual_seed(1))
    token_ids[:, 0] = 2
    with torch.no_grad():
        logits = decoder(token_ids, memory)
        long_ids = torch.randint(4, 1750, (1, 65), generator=torch.Generator().manual_seed(2))
        long_logits = decoder(long_ids, memory[:1])
        longer_logits = decoder(torch.randint(4, 1750, (1, 130)), memory[:1])
        embedded = decoder.embed(token_ids)
    assert tuple(logits.shape) == (2, 9, 1750) and logits.dtype == torch.float32
    assert tuple(long_logits.shape) == (1, 65, 1750) and tuple(longer_logits.shape) == (1, 130, 1750)
    assert bool(torch.isfinite(long_logits).all()) and bool(torch.isfinite(longer_logits).all())
    assert decoder.position_encoding.table.size(0) >= 130
    assert "position_encoding.table" not in decoder.state_dict()
    assert decoder.embed_scale == math.sqrt(768) and isinstance(decoder.token_embedding, nn.Embedding)
    assert decoder.token_embedding.padding_idx == 0 and decoder.token_embedding.embedding_dim == 768
    table = sinusoidal_table(130, 768)
    expected = decoder.token_embedding(token_ids) * math.sqrt(768) + table[:9]
    assert torch.allclose(embedded, expected, atol=1e-6)
    assert torch.equal(decoder.position_encoding(9), table[:9])
    assert table[0, 0::2].abs().max() == 0 and bool((table[0, 1::2] == 1).all())
    for position, pair in ((1, 0), (7, 3), (64, 100), (129, 383)):
        angle = position / (10000 ** (2 * pair / 768))
        assert float(table[position, 2 * pair]) == pytest.approx(math.sin(angle), abs=1e-6)
        assert float(table[position, 2 * pair + 1]) == pytest.approx(math.cos(angle), abs=1e-6)
    grower = SinusoidalPositionEncoding(16, initial_length=4)
    first = grower(4).clone()
    assert tuple(grower(11).shape) == (11, 16) and torch.equal(grower(4), first)
    with pytest.raises(ValueError):
        sinusoidal_table(4, 7)


@torch.no_grad()
def test_tie_weights_padding_row_and_initialisation(full):
    decoder, _ = full
    assert decoder.output_proj.weight is decoder.token_embedding.weight and decoder.output_proj.bias is None
    assert decoder.output_proj.weight.data_ptr() == decoder.token_embedding.weight.data_ptr()
    embedding = decoder.token_embedding.weight.detach()
    assert tuple(embedding.shape) == (1750, 768) and float(embedding[0].abs().max()) == 0.0
    assert float(embedding[1:].std()) == pytest.approx(0.02, rel=0.02)
    assert abs(float(embedding[1:].mean())) < 2e-4
    names = [name for name, _ in decoder.named_parameters()]
    assert "token_embedding.weight" in names and "output_proj.weight" not in names
    state = decoder.state_dict()
    assert torch.equal(state["output_proj.weight"], state["token_embedding.weight"])
    linears = [(name, module) for name, module in decoder.named_modules() if isinstance(module, nn.Linear)]
    assert len(linears) == 4 * (4 + 4 + 2) + 1
    for name, module in linears:
        if module is decoder.output_proj:
            continue
        bound = math.sqrt(6.0 / (module.in_features + module.out_features))
        assert module.bias is not None and float(module.bias.abs().max()) == 0.0, name
        assert float(module.weight.abs().max()) <= bound + 1e-7, name
        assert float(module.weight.std()) == pytest.approx(bound / math.sqrt(3.0), rel=0.03), name
    norms = [module for module in decoder.modules() if isinstance(module, nn.LayerNorm)]
    assert len(norms) == 4 * 3 + 1 and decoder.final_norm is norms[-1]
    for norm in norms:
        assert norm.eps == 1e-5 and bool((norm.weight == 1).all()) and bool((norm.bias == 0).all())
    dropouts = [module for module in decoder.modules() if isinstance(module, nn.Dropout)]
    assert len(dropouts) == 1 + 4 * 6 and all(module.p == 0.1 for module in dropouts)
    assert decoder.embed_dropout.p == 0.1
    for layer in decoder.layers:
        assert layer.self_attn.attn_dropout.p == 0.1 and layer.cross_attn.attn_dropout.p == 0.1
        assert layer.residual_dropout1.p == layer.residual_dropout2.p == layer.residual_dropout3.p == 0.1
        assert layer.ffn.act_dropout.p == 0.1
    quiet = build_decoder(Config().override(dec_dropout=0.0), vocab_size=30)
    assert all(module.p == 0.0 for module in quiet.modules() if isinstance(module, nn.Dropout))
    torch.manual_seed(3)
    tied = small_decoder()
    tied.reset_parameters()
    assert tied.output_proj.weight is tied.token_embedding.weight and float(tied.token_embedding.weight[0].abs().max()) == 0.0
    clone = small_decoder()
    clone.load_state_dict(tied.state_dict())
    assert clone.output_proj.weight is clone.token_embedding.weight
    assert torch.equal(clone.token_embedding.weight, tied.token_embedding.weight)
    untied = small_decoder(tie_weights=False, out_bias=True)
    assert untied.output_proj.weight is not untied.token_embedding.weight
    assert untied.output_proj.bias is not None and float(untied.output_proj.bias.abs().max()) == 0.0
    assert "output_proj.weight" in [name for name, _ in untied.named_parameters()]
    assert build_decoder(Config().override(tie_weights=False, out_bias=True), vocab_size=30).output_proj.bias is not None


def test_padding_row_stays_zero_through_training_steps():
    for optimizer_type, options in ((torch.optim.SGD, {"lr": 0.5}), (torch.optim.Adam, {"lr": 0.01})):
        torch.manual_seed(5)
        decoder = small_decoder()
        decoder.train()
        optimizer = optimizer_type(decoder.parameters(), **options)
        before = decoder.token_embedding.weight.detach().clone()
        memory = torch.randn(3, 7, 32)
        token_ids = torch.tensor([[2, 9, 8, 7, 3, 0, 0], [2, 5, 6, 3, 0, 0, 0], [2, 11, 12, 13, 14, 15, 3]])
        for _ in range(3):
            optimizer.zero_grad()
            logits = decoder(token_ids[:, :-1], memory)
            assert float(logits.detach()[..., 0].abs().max()) == 0.0
            loss = F.cross_entropy(logits.reshape(-1, 40), token_ids[:, 1:].reshape(-1))
            loss.backward()
            assert float(decoder.token_embedding.weight.grad[0].abs().max()) == 0.0
            assert float(decoder.token_embedding.weight.grad[1:].abs().sum()) > 0
            optimizer.step()
        after = decoder.token_embedding.weight.detach()
        assert float(after[0].abs().max()) == 0.0
        assert not torch.equal(after[1:], before[1:])
        assert decoder.output_proj.weight is decoder.token_embedding.weight


def test_pre_norm_and_post_norm_switch():
    torch.manual_seed(7)
    pre = small_decoder()
    post = small_decoder(pre_norm=False)
    assert isinstance(pre.final_norm, nn.LayerNorm) and pre.final_norm.eps == 1e-5 and post.final_norm is None
    assert "final_norm.weight" in pre.state_dict() and "final_norm.weight" not in post.state_dict()
    assert all(layer.pre_norm for layer in pre.layers) and not any(layer.pre_norm for layer in post.layers)
    result = post.load_state_dict(pre.state_dict(), strict=False)
    assert list(result.missing_keys) == [] and sorted(result.unexpected_keys) == ["final_norm.bias", "final_norm.weight"]
    pre.eval()
    post.eval()
    token_ids = torch.tensor([[2, 9, 8, 7, 6, 5], [2, 4, 4, 3, 0, 0]])
    memory = torch.randn(2, 5, 32)
    with torch.no_grad():
        pre_logits, post_logits = pre(token_ids, memory), post(token_ids, memory)
        blocked = build_self_attention_mask(token_ids)
        pre_hidden, post_hidden = pre.embed(token_ids), post.embed(token_ids)
        for pre_layer, post_layer in zip(pre.layers, post.layers):
            pre_hidden = pre_layer(pre_hidden, memory, blocked)
            post_hidden = post_layer(post_hidden, memory, blocked)
    assert tuple(pre_logits.shape) == tuple(post_logits.shape) == (2, 6, 40)
    assert float((pre_logits - post_logits).abs().max()) > 1e-3
    assert float(post_hidden.mean(dim=-1).abs().max()) < 1e-5
    assert float((post_hidden.var(dim=-1, unbiased=False) - 1).abs().max()) < 1e-3
    assert float((pre_hidden.var(dim=-1, unbiased=False) - 1).abs().max()) > 1e-2
    normed = pre.final_norm(pre_hidden).detach()
    assert float(normed.mean(dim=-1).abs().max()) < 1e-5
    assert torch.allclose(pre.project(normed).detach(), pre_logits, atol=1e-6)
    assert build_decoder(Config().override(dec_pre_norm=False), vocab_size=30).final_norm is None
    for model in (pre, post):
        model.train()
        torch.manual_seed(1)
        first = model(token_ids, memory)
        second = model(token_ids, memory)
        assert not torch.equal(first, second)
        model.eval()
        assert torch.equal(model(token_ids, memory), model(token_ids, memory))


def test_future_token_perturbation_leaves_past_outputs_unchanged(full, capsys):
    decoder, memory = full
    decoder.eval()
    generator = torch.Generator().manual_seed(11)
    token_ids = torch.randint(4, 1750, (2, 12), generator=generator)
    token_ids[:, 0] = 2
    worst = 0.0
    with torch.no_grad():
        base = decoder(token_ids, memory)
        for cut in (0, 3, 7, 10):
            changed = token_ids.clone()
            changed[:, cut + 1 :] = torch.randint(4, 1750, (2, 12 - cut - 1), generator=generator)
            assert not torch.equal(changed, token_ids)
            other = decoder(changed, memory)
            past = float((other[:, : cut + 1] - base[:, : cut + 1]).abs().max())
            future = float((other[:, cut + 1 :] - base[:, cut + 1 :]).abs().max())
            worst = max(worst, past)
            assert past < 1e-6 and future > 1e-3
    with capsys.disabled():
        print(f"\n[M3 future-token perturbation] max_abs_error_on_positions_0..t={worst:.3e}")


def test_padding_perturbation_and_all_pad_rows(full, capsys):
    decoder, memory = full
    decoder.eval()
    generator = torch.Generator().manual_seed(13)
    token_ids = torch.randint(4, 1750, (2, 10), generator=generator)
    token_ids[:, 0] = 2
    token_ids[1, 6:] = 0
    padded = torch.cat([token_ids, torch.zeros(2, 5, dtype=torch.long)], dim=1)
    real = token_ids != 0
    with torch.no_grad():
        base = decoder(token_ids, memory)
        wide = decoder(padded, memory)
        masked = decoder(token_ids, memory, attention_mask=real)
        hole = real.clone()
        hole[:, 2] = False
        swapped = token_ids.clone()
        swapped[:, 2] = torch.randint(4, 1750, (2,), generator=generator)
        hidden_a = decoder(token_ids, memory, attention_mask=hole)
        hidden_b = decoder(swapped, memory, attention_mask=hole)
        open_b = decoder(swapped, memory)
        empty = torch.zeros(2, 6, dtype=torch.long)
        empty[1] = torch.tensor([2, 9, 8, 3, 0, 0])
        empty_logits = decoder(empty, memory)
        decoder64 = copy.deepcopy(decoder).double()
        base64 = decoder64(token_ids, memory.double())
        wide64 = decoder64(padded, memory.double())
        del decoder64
    error = float((wide64[:, :10][real] - base64[real]).abs().max())
    error32 = float((wide[:, :10][real] - base[real]).abs().max())
    hole_error = float((hidden_a[:, 3:] - hidden_b[:, 3:]).abs().max())
    with capsys.disabled():
        print(
            f"\n[M3 padding perturbation] real_token_max_abs_error_fp64={error:.3e} "
            f"real_token_max_abs_error_fp32={error32:.3e} logits_abs_max={float(base.abs().max()):.3f} "
            f"masked_key_max_abs_error={hole_error:.3e} nan_count={int(torch.isnan(wide).sum() + torch.isnan(empty_logits).sum())}"
        )
    assert tuple(wide.shape) == (2, 15, 1750) and error < 1e-6 and error32 < 1e-4
    assert torch.equal(masked, base)
    assert hole_error < 1e-6 and float((open_b[:, 3:] - base[:, 3:]).abs().max()) > 1e-3
    assert bool(torch.isfinite(wide).all()) and bool(torch.isfinite(empty_logits).all())
    blocked = build_self_attention_mask(torch.tensor([[2, 5, 3, 0, 0]]))
    expected = torch.tensor([[column > row or column >= 3 for column in range(5)] for row in range(5)])
    assert blocked.dtype == torch.bool and torch.equal(blocked[0], expected)
    by_mask = build_self_attention_mask(torch.tensor([[2, 5, 3, 7, 7]]), attention_mask=torch.tensor([[1, 1, 1, 0, 0]]))
    assert torch.equal(by_mask, blocked)
    assert bool(build_self_attention_mask(torch.zeros(1, 4, dtype=torch.long)).all())
    torch.manual_seed(17)
    attention = MultiHeadAttention(32, 4, dropout=0.0)
    nn.init.normal_(attention.out_proj.bias)
    states = torch.randn(2, 4, 32)
    sealed = torch.zeros(2, 4, 4, dtype=torch.bool)
    sealed[0] = True
    sealed[1, 2] = True
    out = attention(states, states, states, sealed)
    assert bool(torch.isfinite(out).all())
    assert torch.allclose(out[0], attention.out_proj.bias.expand(4, 32)) and torch.allclose(out[1, 2], attention.out_proj.bias)
    assert not torch.allclose(out[1, 0], attention.out_proj.bias)
    torch.manual_seed(19)
    trainee = small_decoder()
    trainee.train()
    ids = torch.tensor([[0, 0, 0, 0], [2, 9, 3, 0]])
    logits = trainee(ids, torch.randn(2, 3, 32))
    logits.pow(2).mean().backward()
    assert bool(torch.isfinite(logits).all())
    assert all(bool(torch.isfinite(parameter.grad).all()) for parameter in trainee.parameters())


def test_decoding_bans_pad_unk_bos():
    def rule(body, tag):
        return {0: 0.3, 1: 0.25, 2: 0.2, 7: 0.15, 3: 0.05}

    greedy = greedy_decode(ScriptedScorer(rule), one_image(), max_len=8)[0]
    beam = beam_search_decode(ScriptedScorer(rule), one_image(), beam_size=3, max_len=8)[0]
    assert greedy["token_ids"] == [7] * 8 and greedy["finished"] is False
    assert set(beam["token_ids"]) == {7} and len(beam["beams"]) == 3
    for candidate in beam["beams"]:
        assert not {0, 1, 2} & set(candidate["token_ids"])
    unbanned = greedy_decode(ScriptedScorer(rule), one_image(), max_len=8, banned_ids=())[0]
    assert unbanned["token_ids"] == [0] * 8
    assert greedy["logprob_sum"] == pytest.approx(8 * math.log(0.15), rel=1e-5)


def test_decoding_min_len_blocks_early_eos_and_stops_when_all_beams_end():
    def rule(body, tag):
        return {3: 0.9, 4: 0.06, 5: 0.04}

    scorer = ScriptedScorer(rule)
    greedy = greedy_decode(scorer, one_image())[0]
    total = 5 * math.log(0.06) + math.log(0.9)
    assert greedy["token_ids"] == [4] * 5 and greedy["finished"] is True and scorer.calls == 6
    assert greedy["logprob_sum"] == pytest.approx(total, rel=1e-5) and greedy["length"] == 6
    assert greedy["score"] == pytest.approx(total / 6**0.6, rel=1e-5)
    body_only = greedy_decode(ScriptedScorer(rule), one_image(), count_eos_in_length=False)[0]
    assert body_only["length"] == 5 and body_only["score"] == pytest.approx(total / 5**0.6, rel=1e-5)
    assert greedy_decode(ScriptedScorer(rule), one_image(), min_len=2)[0]["token_ids"] == [4, 4]
    empty = greedy_decode(ScriptedScorer(rule), one_image(), min_len=0)[0]
    assert empty["token_ids"] == [] and empty["finished"] is True and empty["length"] == 1
    scorer = ScriptedScorer(rule)
    beam = beam_search_decode(scorer, one_image(), beam_size=3)[0]
    assert scorer.calls == 6 and beam["token_ids"] == [4] * 5 and beam["finished"] is True
    assert beam["score"] == pytest.approx(total / 6**0.6, rel=1e-5)
    assert len(beam["beams"]) == 3
    assert all(candidate["finished"] and len(candidate["token_ids"]) == 5 for candidate in beam["beams"])
    for min_len in (1, 3, 7):
        result = beam_search_decode(ScriptedScorer(rule), one_image(), beam_size=3, min_len=min_len)[0]
        assert all(len(candidate["token_ids"]) >= min_len for candidate in result["beams"])
        assert len(result["token_ids"]) == min_len


def test_decoding_max_len_is_a_hard_cap():
    def never_ends(body, tag):
        return {4: 0.5, 5: 0.3, 6: 0.2}

    scorer = ScriptedScorer(never_ends)
    greedy = greedy_decode(scorer, one_image(), max_len=7)[0]
    assert greedy["token_ids"] == [4] * 7 and greedy["finished"] is False and scorer.calls == 7
    assert greedy["length"] == 7 and greedy["score"] == pytest.approx(7 * math.log(0.5) / 7**0.6, rel=1e-5)
    assert len(greedy_decode(ScriptedScorer(never_ends), one_image())[0]["token_ids"]) == 50
    scorer = ScriptedScorer(never_ends)
    beam = beam_search_decode(scorer, one_image(), beam_size=3, max_len=7)[0]
    assert scorer.calls == 7 and beam["token_ids"] == [4] * 7 and beam["finished"] is False
    assert all(len(candidate["token_ids"]) == 7 and not candidate["finished"] for candidate in beam["beams"])
    assert [candidate["score"] for candidate in beam["beams"]] == sorted(
        (candidate["score"] for candidate in beam["beams"]), reverse=True
    )
    default = beam_search_decode(ScriptedScorer(never_ends), one_image(), beam_size=3)[0]
    assert len(default["token_ids"]) == 50 and all(len(candidate["token_ids"]) == 50 for candidate in default["beams"])

    def mixed(body, tag):
        if not body:
            return {4: 0.6, 5: 0.4}
        if body[0] == 5:
            return {5: 0.99, 4: 0.01} if len(body) < 5 else {3: 0.99, 5: 0.01}
        return {4: 0.999, 6: 0.001}

    capped = beam_search_decode(ScriptedScorer(mixed), one_image(), beam_size=3, max_len=8)[0]
    alive = [candidate for candidate in capped["beams"] if not candidate["finished"]]
    assert capped["token_ids"] == [5] * 5 and capped["finished"] is True
    assert alive and alive[0]["token_ids"] == [4] * 8 and alive[0]["score"] > capped["score"]


def test_length_penalty_alpha_changes_the_preferred_length():
    def rule(body, tag):
        if not body:
            return {5: 0.55, 6: 0.45}
        if body[0] == 5:
            return {5: 0.98, 7: 0.02} if len(body) < 5 else {3: 0.98, 7: 0.02}
        return {6: 0.99, 7: 0.01} if len(body) < 10 else {3: 0.99, 7: 0.01}

    short_sum = math.log(0.55) + 5 * math.log(0.98)
    long_sum = math.log(0.45) + 10 * math.log(0.99)
    assert short_sum > long_sum and short_sum / 6**0.6 < long_sum / 11**0.6
    flat = beam_search_decode(ScriptedScorer(rule), one_image(), beam_size=3, length_penalty_alpha=0.0)[0]
    default = beam_search_decode(ScriptedScorer(rule), one_image(), beam_size=3)[0]
    full_norm = beam_search_decode(ScriptedScorer(rule), one_image(), beam_size=3, length_penalty_alpha=1.0)[0]
    assert flat["token_ids"] == [5] * 5 and flat["score"] == pytest.approx(short_sum, rel=1e-5)
    assert default["token_ids"] == [6] * 10 and default["score"] == pytest.approx(long_sum / 11**0.6, rel=1e-5)
    assert full_norm["token_ids"] == [6] * 10 and full_norm["score"] == pytest.approx(long_sum / 11, rel=1e-5)
    assert default["length"] == 11 and default["logprob_sum"] == pytest.approx(long_sum, rel=1e-5)
    bodies = [candidate["token_ids"] for candidate in default["beams"]]
    assert [5] * 5 in bodies and [6] * 10 in bodies and all(candidate["finished"] for candidate in default["beams"])
    assert greedy_decode(ScriptedScorer(rule), one_image())[0]["token_ids"] == [5] * 5
    via_config = generate(ScriptedScorer(rule), one_image(), Config())[0]
    assert via_config["token_ids"] == [6] * 10
    assert generate(ScriptedScorer(rule), one_image(), Config().override(length_penalty_alpha=0.0))[0]["token_ids"] == [5] * 5
    assert generate(ScriptedScorer(rule), one_image(), Config(), strategy="greedy")[0]["token_ids"] == [5] * 5
    assert generate(ScriptedScorer(rule), one_image(), Config().override(decode_strategy="greedy"))[0]["token_ids"] == [5] * 5
    assert generate(ScriptedScorer(rule), one_image(), Config(), beam_size=1)[0]["token_ids"] == [5] * 5
    with pytest.raises(ValueError):
        generate(ScriptedScorer(rule), one_image(), Config(), strategy="sampling")
    with pytest.raises(ValueError):
        beam_search_decode(ScriptedScorer(rule), one_image(), beam_size=0)


def test_no_repeat_ngram_switch():
    assert no_repeat_ngram_banned_tokens([4, 5, 6, 4, 5], 3) == {6}
    assert no_repeat_ngram_banned_tokens([4, 5, 6, 4, 5], 0) == set()
    assert no_repeat_ngram_banned_tokens([4, 5, 6], 1) == {4, 5, 6}
    assert no_repeat_ngram_banned_tokens([4, 5, 4], 2) == {5}
    assert no_repeat_ngram_banned_tokens([4, 5, 4, 6, 4], 2) == {5, 6}
    assert no_repeat_ngram_banned_tokens([4], 3) == set() and no_repeat_ngram_banned_tokens([], 2) == set()

    def loop(body, tag):
        if len(body) < 9:
            return {(4, 5, 6)[len(body) % 3]: 0.9, 7: 0.06, 8: 0.04}
        return {3: 0.9, 7: 0.1}

    free = greedy_decode(ScriptedScorer(loop), one_image())[0]
    assert free["token_ids"] == [4, 5, 6] * 3 and trigram_counts(free["token_ids"])[(4, 5, 6)] == 3
    strict = greedy_decode(ScriptedScorer(loop), one_image(), no_repeat_ngram_size=3)[0]
    assert strict["token_ids"] == [4, 5, 6, 4, 5, 7, 4, 5, 8] and strict["finished"] is True
    assert max(trigram_counts(strict["token_ids"]).values()) == 1
    free_beam = beam_search_decode(ScriptedScorer(loop), one_image(), beam_size=3)[0]
    assert free_beam["token_ids"] == [4, 5, 6] * 3
    strict_beam = beam_search_decode(ScriptedScorer(loop), one_image(), beam_size=3, no_repeat_ngram_size=3)[0]
    assert strict_beam["finished"] is True and len(strict_beam["token_ids"]) == 9
    assert strict_beam["token_ids"] != free_beam["token_ids"]
    for candidate in strict_beam["beams"]:
        assert max(trigram_counts(candidate["token_ids"]).values()) == 1
    unique = greedy_decode(ScriptedScorer(loop), one_image(), no_repeat_ngram_size=1)[0]
    assert unique["token_ids"] == [4, 5, 6, 7, 8] and unique["finished"] is True
    switched = generate(ScriptedScorer(loop), one_image(), Config().override(no_repeat_ngram_size=3), strategy="greedy")
    assert switched[0]["token_ids"] == strict["token_ids"]


def test_ties_break_deterministically_and_batches_stay_separate():
    def uniform(body, tag):
        return {}

    greedy = greedy_decode(ScriptedScorer(uniform), one_image(), max_len=8)[0]
    assert greedy["token_ids"] == [4] * 5 and greedy["finished"] is True
    runs = [beam_search_decode(ScriptedScorer(uniform), one_image(), beam_size=3, max_len=8)[0] for _ in range(3)]
    assert runs[0] == runs[1] == runs[2]
    assert [candidate["token_ids"] for candidate in runs[0]["beams"]] == [[4] * 5, [4] * 6, [4] * 7]
    assert runs[0]["token_ids"] == [4] * 5 and all(candidate["finished"] for candidate in runs[0]["beams"])

    def twins(body, tag):
        if not body:
            return {4: 0.5, 5: 0.5}
        return {body[0]: 1.0} if len(body) < 5 else {3: 1.0}

    pair = beam_search_decode(ScriptedScorer(twins), one_image(), beam_size=2)[0]
    assert [candidate["token_ids"] for candidate in pair["beams"]] == [[4] * 5, [5] * 5]
    assert pair["beams"][0]["score"] == pair["beams"][1]["score"] and pair["token_ids"] == [4] * 5
    assert greedy_decode(ScriptedScorer(twins), one_image())[0]["token_ids"] == [4] * 5

    def tagged(body, tag):
        if len(body) < 5 + 2 * tag:
            return {4 + tag: 0.9, 8: 0.1}
        return {3: 0.9, 8: 0.1}

    images = torch.tensor([[[0.0]], [[1.0]], [[0.0]]])
    batch_beam = beam_search_decode(ScriptedScorer(tagged), images, beam_size=3)
    batch_greedy = greedy_decode(ScriptedScorer(tagged), images)
    assert [result["token_ids"] for result in batch_beam] == [[4] * 5, [5] * 7, [4] * 5]
    assert [result["token_ids"] for result in batch_greedy] == [[4] * 5, [5] * 7, [4] * 5]
    for index in range(3):
        alone = beam_search_decode(ScriptedScorer(tagged), images[index : index + 1], beam_size=3)[0]
        assert alone == batch_beam[index]
    torch.manual_seed(23)
    decoder = small_decoder()
    decoder.train()
    memory = torch.randn(3, 6, 32)
    narrow = beam_search_decode(decoder, memory, beam_size=1, max_len=12)
    greedy_real = greedy_decode(decoder, memory, max_len=12)
    assert decoder.training is True
    assert [result["token_ids"] for result in narrow] == [result["token_ids"] for result in greedy_real]
    assert beam_search_decode(decoder, memory, beam_size=3, max_len=12) == beam_search_decode(decoder, memory, beam_size=3, max_len=12)
    for result in beam_search_decode(decoder, memory, beam_size=3, max_len=12):
        sums = [candidate["logprob_sum"] for candidate in result["beams"]]
        assert sums == sorted(sums, reverse=True) and not {0, 1, 2, 3} & set(result["token_ids"])
        assert 5 <= len(result["token_ids"]) <= 12


def test_end_to_end_encoder_decoder_forward_backward_and_generation(capsys):
    torch.manual_seed(2026)
    config = Config()
    encoder = build_encoder(config)
    decoder = build_decoder(config)
    encoder.train()
    decoder.train()
    images = torch.randn(2, 3, 384, 384)
    token_ids = torch.randint(4, 1750, (2, 12))
    token_ids[:, 0] = 2
    token_ids[0, 11] = 3
    token_ids[1, 7] = 3
    token_ids[1, 8:] = 0
    memory = encoder(images)
    logits = decoder(token_ids[:, :-1], memory, attention_mask=token_ids[:, :-1] != 0)
    assert tuple(memory.shape) == (2, 576, 768) and tuple(logits.shape) == (2, 11, 1750)
    loss = F.cross_entropy(logits.reshape(-1, 1750), token_ids[:, 1:].reshape(-1), ignore_index=0)
    loss.backward()
    assert bool(torch.isfinite(loss))
    for model in (encoder, decoder):
        for name, parameter in model.named_parameters():
            assert parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()), name
            if not name.endswith("k_proj.bias"):
                assert float(parameter.grad.abs().sum()) > 0, name
    assert float(decoder.token_embedding.weight.grad[0].abs().max()) == 0.0
    memory = memory.detach()
    beam = generate(decoder, memory, config)
    greedy = generate(decoder, memory, config, strategy="greedy")
    direct = beam_search_decode(decoder, memory, beam_size=3)
    assert decoder.training is True and beam == direct
    assert greedy == greedy_decode(decoder, memory)
    for results in (beam, greedy):
        assert len(results) == 2
        for result in results:
            assert 5 <= len(result["token_ids"]) <= 50
            assert all(4 <= token < 1750 for token in result["token_ids"])
            assert math.isfinite(result["score"]) and math.isfinite(result["logprob_sum"])
    assert all(len(result["beams"]) == 3 for result in beam)
    with capsys.disabled():
        print(
            f"\n[M3 end-to-end smoke] loss={loss.item():.4f} "
            f"beam_lengths={[len(result['token_ids']) for result in beam]} "
            f"greedy_lengths={[len(result['token_ids']) for result in greedy]}"
        )


def test_kv_cache_matches_uncached_step_by_step_and_generation(capsys):
    for pre_norm in (True, False):
        torch.manual_seed(31 if pre_norm else 37)
        decoder = build_decoder(
            Config().override(embed_dim=32, dec_num_layers=2, dec_num_heads=4, dec_ffn_dim=64, dec_dropout=0.0, dec_pre_norm=pre_norm),
            vocab_size=30,
        ).double().eval()
        memory = torch.randn(3, 8, 32, dtype=torch.float64)
        token_ids = torch.randint(4, 30, (3, 10))
        token_ids[:, 0] = 2
        with torch.no_grad():
            full_logits, full_attns = decoder(token_ids, memory, return_cross_attn=True)
            cross_kv = decoder.prepare_cache(memory)
            past_self = None
            step_logits = []
            step_attns = []
            for offset in range(token_ids.size(1)):
                logits, past_self, attns = decoder.decode_step(
                    token_ids[:, offset : offset + 1],
                    cross_kv,
                    past_self_kv=past_self,
                    offset=offset,
                    return_cross_attn=True,
                )
                step_logits.append(logits)
                step_attns.append(attns[-1])
            cached_logits = torch.cat(step_logits, dim=1)
            cached_last_attn = torch.cat(step_attns, dim=2)
        logits_err = float((cached_logits - full_logits).abs().max())
        attn_err = float((cached_last_attn - full_attns[-1]).abs().max())
        assert logits_err < 1e-12 and attn_err < 1e-12
    torch.manual_seed(41)
    decoder = small_decoder().eval()
    memory = torch.randn(3, 8, 32)
    cross_k_calls = []
    original_k = decoder.layers[0].cross_attn.k_proj.forward

    def counted_k(x):
        cross_k_calls.append(tuple(x.shape))
        return original_k(x)

    decoder.layers[0].cross_attn.k_proj.forward = counted_k
    cached_greedy = greedy_decode(decoder, memory, max_len=12, use_cache=True)
    assert len(cross_k_calls) == 1
    cross_k_calls.clear()
    cached_beam = beam_search_decode(decoder, memory, beam_size=3, max_len=12, use_cache=True)
    assert len(cross_k_calls) == 1
    decoder.layers[0].cross_attn.k_proj.forward = original_k
    uncached_greedy = greedy_decode(decoder, memory, max_len=12, use_cache=False)
    uncached_beam = beam_search_decode(decoder, memory, beam_size=3, max_len=12, use_cache=False)
    for a, b in zip(cached_greedy, uncached_greedy):
        assert a["token_ids"] == b["token_ids"] and a["finished"] == b["finished"]
        assert abs(a["logprob_sum"] - b["logprob_sum"]) < 1e-5
    for a, b in zip(cached_beam, uncached_beam):
        assert a["token_ids"] == b["token_ids"] and a["finished"] == b["finished"]
        assert abs(a["score"] - b["score"]) < 1e-5
        assert [c["token_ids"] for c in a["beams"]] == [c["token_ids"] for c in b["beams"]]
    with capsys.disabled():
        print(f"\n[M3 KV cache] fp64_logits_err={logits_err:.3e} fp64_cross_attn_err={attn_err:.3e} cross_k_calls=1")


def test_m3_files_have_no_comments_no_docstrings_and_no_black_box_decoder(full):
    triple_quotes = ('"' * 3, "'" * 3)
    for path in M3_FILES:
        source = path.read_text(encoding="utf-8")
        with open(path, "rb") as handle:
            tokens = list(tokenize.tokenize(handle.readline))
        assert [token.start for token in tokens if token.type == tokenize.COMMENT] == [], path.name
        string_types = {tokenize.STRING, getattr(tokenize, "FSTRING_START", tokenize.STRING)}
        for token in tokens:
            if token.type in string_types:
                assert not token.string.lstrip("rbfuRBFU").startswith(triple_quotes), (path.name, token.start)
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                assert ast.get_docstring(node) is None, (path.name, getattr(node, "name", "module"))
    tree = ast.parse((REPO_ROOT / "decoder.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in BLACK_BOX_ATTRIBUTES, node.attr
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "timm" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "timm"
            assert not {alias.name for alias in node.names} & BLACK_BOX_ATTRIBUTES
    decoder, _ = full
    allowed = (nn.Embedding, nn.Linear, nn.LayerNorm, nn.Dropout, nn.GELU, nn.ModuleList)
    for module in decoder.modules():
        assert not isinstance(module, BLACK_BOX_TYPES), type(module)
        assert type(module).__module__ == "decoder" or isinstance(module, allowed), type(module)
    assert isinstance(decoder.layers[0].self_attn, MultiHeadAttention)
    assert type(decoder.layers[0].self_attn).__module__ == "decoder"
    assert Path(decoder_module.__file__).resolve().parent == REPO_ROOT

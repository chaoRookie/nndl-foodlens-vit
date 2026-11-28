"""手写 4 层 Transformer 解码器与自回归解码模块（含跨模态 K/V 预投影与束重排手写 KV Cache）。"""

import math
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


def sinusoidal_table(length, embed_dim, base=10000.0):
    if embed_dim % 2:
        raise ValueError("embed_dim must be even for sinusoidal position encoding")
    position = torch.arange(length, dtype=torch.float64).unsqueeze(1)
    index = torch.arange(0, embed_dim, 2, dtype=torch.float64)
    angle = position * torch.exp(-math.log(base) * index / embed_dim)
    table = torch.zeros(length, embed_dim, dtype=torch.float64)
    table[:, 0::2] = torch.sin(angle)
    table[:, 1::2] = torch.cos(angle)
    return table.to(torch.float32)


class SinusoidalPositionEncoding(nn.Module):
    def __init__(self, embed_dim=768, base=10000.0, initial_length=64):
        super().__init__()
        self.embed_dim = embed_dim
        self.base = base
        self.register_buffer("table", sinusoidal_table(initial_length, embed_dim, base), persistent=False)

    def forward(self, length, offset=0):
        end = offset + length
        if end > self.table.size(0):
            grown = sinusoidal_table(max(end, 2 * self.table.size(0)), self.embed_dim, self.base)
            self.table = grown.to(device=self.table.device, dtype=self.table.dtype)
        return self.table[offset:end]


def build_self_attention_mask(token_ids, pad_id=0, attention_mask=None):
    """构造联合布尔掩码（True=屏蔽）：上三角因果掩码防偷看未来词，同时屏蔽右填充 <pad>。"""
    length = token_ids.size(1)
    padding = token_ids.eq(pad_id)
    if attention_mask is not None:
        padding = padding | ~attention_mask.to(torch.bool)
    causal = torch.ones(length, length, dtype=torch.bool, device=token_ids.device).triu(1)
    return causal.unsqueeze(0) | padding.unsqueeze(1)


class MultiHeadAttention(nn.Module):
    """统一手写多头注意力：支持自注意力增量 past_kv 缓存与跨模态预投影 cached_kv 复用。"""

    def __init__(self, embed_dim=768, num_heads=12, dropout=0.1):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.attn_dropout = nn.Dropout(dropout)

    def split_heads(self, x):
        batch, tokens, _ = x.shape
        return x.view(batch, tokens, self.num_heads, self.head_dim).transpose(1, 2)

    def project_kv(self, key, value):
        return self.split_heads(self.k_proj(key)), self.split_heads(self.v_proj(value))

    def forward(
        self,
        query,
        key=None,
        value=None,
        blocked=None,
        return_attn=False,
        past_kv=None,
        use_cache=False,
        cached_kv=None,
    ):
        batch, tokens, dim = query.shape
        q = self.split_heads(self.q_proj(query))
        if cached_kv is not None:
            k, v = cached_kv
        else:
            k, v = self.project_kv(key, value)
            if past_kv is not None:
                k = torch.cat([past_kv[0], k], dim=2)
                v = torch.cat([past_kv[1], v], dim=2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if blocked is None:
            attn = torch.softmax(scores, dim=-1)
        else:
            blocked = blocked.unsqueeze(1)
            # 整行全屏蔽时跳过 -inf 填充以防 NaN，softmax 后将该行权重置零
            empty_rows = blocked.all(dim=-1, keepdim=True)
            scores = scores.masked_fill(blocked & ~empty_rows, float("-inf"))
            attn = torch.softmax(scores, dim=-1).masked_fill(empty_rows, 0.0)
        weights = self.attn_dropout(attn)
        mixed = torch.matmul(weights, v).transpose(1, 2).reshape(batch, tokens, dim)
        output = self.out_proj(mixed)
        if return_attn and use_cache:
            return output, attn, (k, v)
        if return_attn:
            return output, attn
        if use_cache:
            return output, (k, v)
        return output


class FeedForward(nn.Module):
    def __init__(self, embed_dim=768, ffn_dim=3072, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, ffn_dim, bias=True)
        self.act = nn.GELU()
        self.act_dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(ffn_dim, embed_dim, bias=True)

    def forward(self, x):
        return self.fc2(self.act_dropout(self.act(self.fc1(x))))


class DecoderLayer(nn.Module):
    def __init__(self, embed_dim=768, num_heads=12, ffn_dim=3072, dropout=0.1, pre_norm=True, layer_norm_eps=1e-5):
        super().__init__()
        self.pre_norm = pre_norm
        self.norm1 = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.self_attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.residual_dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.cross_attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.residual_dropout2 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.ffn = FeedForward(embed_dim, ffn_dim, dropout)
        self.residual_dropout3 = nn.Dropout(dropout)

    def project_cross_kv(self, memory):
        return self.cross_attn.project_kv(memory, memory)

    def forward(
        self,
        x,
        memory=None,
        blocked=None,
        return_cross_attn=False,
        past_self_kv=None,
        cross_kv=None,
        use_cache=False,
    ):
        cross_attn = None
        if self.pre_norm:
            normed = self.norm1(x)
            self_out = self.self_attn(
                normed, normed, normed, blocked, past_kv=past_self_kv, use_cache=use_cache
            )
            if use_cache:
                self_out, present_self_kv = self_out
            x = x + self.residual_dropout1(self_out)
            crossed = self.cross_attn(
                self.norm2(x), memory, memory, return_attn=return_cross_attn, cached_kv=cross_kv
            )
            if return_cross_attn:
                crossed, cross_attn = crossed
            x = x + self.residual_dropout2(crossed)
            x = x + self.residual_dropout3(self.ffn(self.norm3(x)))
        else:
            self_out = self.self_attn(
                x, x, x, blocked, past_kv=past_self_kv, use_cache=use_cache
            )
            if use_cache:
                self_out, present_self_kv = self_out
            x = self.norm1(x + self.residual_dropout1(self_out))
            crossed = self.cross_attn(
                x, memory, memory, return_attn=return_cross_attn, cached_kv=cross_kv
            )
            if return_cross_attn:
                crossed, cross_attn = crossed
            x = self.norm2(x + self.residual_dropout2(crossed))
            x = self.norm3(x + self.residual_dropout3(self.ffn(x)))
        if return_cross_attn and use_cache:
            return x, cross_attn, present_self_kv
        if return_cross_attn:
            return x, cross_attn
        if use_cache:
            return x, present_self_kv
        return x


class TransformerDecoder(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=768,
        num_layers=4,
        num_heads=12,
        ffn_dim=3072,
        dropout=0.1,
        pre_norm=True,
        layer_norm_eps=1e-5,
        tie_weights=True,
        out_bias=False,
        pad_id=0,
        pos_base=10000.0,
        embed_init_std=0.02,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.pad_id = pad_id
        self.pre_norm = pre_norm
        self.tie_weights = tie_weights
        self.embed_init_std = embed_init_std
        self.embed_scale = math.sqrt(embed_dim)
        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.position_encoding = SinusoidalPositionEncoding(embed_dim, pos_base)
        self.embed_dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [
                DecoderLayer(embed_dim, num_heads, ffn_dim, dropout, pre_norm, layer_norm_eps)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(embed_dim, eps=layer_norm_eps) if pre_norm else None
        self.output_proj = nn.Linear(embed_dim, vocab_size, bias=out_bias)
        if tie_weights:
            self.output_proj.weight = self.token_embedding.weight
        pad_row = torch.zeros(vocab_size, 1, dtype=torch.bool)
        pad_row[pad_id] = True
        self.register_buffer("pad_row", pad_row, persistent=False)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                if not (module is self.output_proj and self.tie_weights):
                    nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=self.embed_init_std)
        with torch.no_grad():
            self.token_embedding.weight[self.pad_id].zero_()

    def embed(self, token_ids, offset=0):
        positions = self.position_encoding(token_ids.size(1), offset=offset)
        embedded = self.token_embedding(token_ids) * self.embed_scale
        return self.embed_dropout(embedded + positions.to(embedded.dtype))

    def project(self, hidden):
        weight = self.output_proj.weight
        if self.tie_weights:
            weight = weight.masked_fill(self.pad_row, 0.0)
        return F.linear(hidden, weight, self.output_proj.bias)

    def prepare_cache(self, memory):
        """推理开始前一次性将 576 块图像特征投影为 4 层跨模态 (K, V)，避免解码每步重复投影。"""
        return [layer.project_cross_kv(memory) for layer in self.layers]

    def decode_step(
        self,
        token_ids,
        cross_kv,
        past_self_kv=None,
        offset=0,
        return_cross_attn=False,
    ):
        """增量单步解码：仅输入当前 1 个新 token，复用历史自注意力与预投影图像 K/V 缓存。"""
        hidden = self.embed(token_ids, offset=offset)
        next_self_kv = []
        cross_attns = []
        for index, layer in enumerate(self.layers):
            past = None if past_self_kv is None else past_self_kv[index]
            layer_out = layer(
                hidden,
                memory=None,
                blocked=None,
                return_cross_attn=return_cross_attn,
                past_self_kv=past,
                cross_kv=cross_kv[index],
                use_cache=True,
            )
            if return_cross_attn:
                hidden, cross_attn, present = layer_out
                cross_attns.append(cross_attn)
            else:
                hidden, present = layer_out
            next_self_kv.append(present)
        if self.final_norm is not None:
            hidden = self.final_norm(hidden)
        logits = self.project(hidden)
        if return_cross_attn:
            return logits, next_self_kv, cross_attns
        return logits, next_self_kv

    def forward(self, token_ids, memory, attention_mask=None, return_cross_attn=False):
        blocked = build_self_attention_mask(token_ids, self.pad_id, attention_mask)
        hidden = self.embed(token_ids)
        cross_attns = []
        for layer in self.layers:
            if return_cross_attn:
                hidden, cross_attn = layer(hidden, memory, blocked, return_cross_attn=True)
                cross_attns.append(cross_attn)
            else:
                hidden = layer(hidden, memory, blocked)
        if self.final_norm is not None:
            hidden = self.final_norm(hidden)
        if return_cross_attn:
            return self.project(hidden), cross_attns
        return self.project(hidden)


def build_decoder(config=None, vocab_size=None):
    config = config or Config()
    return TransformerDecoder(
        vocab_size=config.vocab_size if vocab_size is None else vocab_size,
        embed_dim=config.embed_dim,
        num_layers=config.dec_num_layers,
        num_heads=config.dec_num_heads,
        ffn_dim=config.dec_ffn_dim,
        dropout=config.dec_dropout,
        pre_norm=config.dec_pre_norm,
        layer_norm_eps=config.dec_layer_norm_eps,
        tie_weights=config.tie_weights,
        out_bias=config.out_bias,
        pad_id=config.pad_id,
    )


def no_repeat_ngram_banned_tokens(tokens, ngram_size):
    if ngram_size < 1 or len(tokens) < ngram_size - 1:
        return set()
    prefix = tuple(tokens[len(tokens) - ngram_size + 1 :])
    banned = set()
    for start in range(len(tokens) - ngram_size + 1):
        if tuple(tokens[start : start + ngram_size - 1]) == prefix:
            banned.add(tokens[start + ngram_size - 1])
    return banned


def normalized_score(logprob_sum, length, length_penalty_alpha):
    return logprob_sum / (max(length, 1) ** length_penalty_alpha)


def make_hypothesis(body, logprob_sum, finished, length_penalty_alpha, count_eos_in_length):
    length = max(len(body) + (1 if finished and count_eos_in_length else 0), 1)
    return {
        "token_ids": list(body),
        "score": normalized_score(logprob_sum, length, length_penalty_alpha),
        "logprob_sum": logprob_sum,
        "length": length,
        "finished": finished,
    }


@contextmanager
def inference_mode(decoder):
    was_training = bool(getattr(decoder, "training", False))
    if was_training:
        decoder.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        if was_training:
            decoder.train()


def select_kv_cache(kv_cache, indices):
    """按束搜索父分支索引重排各层 KV Cache 行顺序，确保存活候选与历史上下文严格对齐。"""
    return [(key.index_select(0, indices), value.index_select(0, indices)) for key, value in kv_cache]


def mask_step_scores(logits, bodies, eos_id, banned_ids, min_len, no_repeat_ngram_size):
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    scores = log_probs.clone()
    if banned_ids:
        scores[:, list(banned_ids)] = float("-inf")
    for row, body in enumerate(bodies):
        if len(body) < min_len:
            scores[row, eos_id] = float("-inf")
        for token in no_repeat_ngram_banned_tokens(body, no_repeat_ngram_size):
            scores[row, token] = float("-inf")
    dead = torch.isneginf(scores).all(dim=-1)
    if bool(dead.any()):
        scores[dead, eos_id] = torch.nan_to_num(log_probs[dead, eos_id], neginf=torch.finfo(scores.dtype).min)
    return scores


def next_token_scores(decoder, memory, owners, bodies, bos_id, eos_id, banned_ids, min_len, no_repeat_ngram_size):
    device = memory.device
    token_ids = torch.tensor([[bos_id] + list(body) for body in bodies], dtype=torch.long, device=device)
    rows = memory.index_select(0, torch.tensor(owners, dtype=torch.long, device=device))
    logits = decoder(token_ids, rows)[:, -1, :]
    return mask_step_scores(logits, bodies, eos_id, banned_ids, min_len, no_repeat_ngram_size)


def greedy_decode(
    decoder,
    memory,
    bos_id=2,
    eos_id=3,
    banned_ids=(0, 1, 2),
    min_len=5,
    max_len=50,
    no_repeat_ngram_size=0,
    length_penalty_alpha=0.6,
    count_eos_in_length=True,
    use_cache=True,
):
    batch = memory.size(0)
    bodies = [[] for _ in range(batch)]
    totals = [0.0] * batch
    finished = [False] * batch
    cached = use_cache and hasattr(decoder, "prepare_cache") and hasattr(decoder, "decode_step")
    with inference_mode(decoder):
        cross_kv_base = decoder.prepare_cache(memory) if cached else None
        self_kv = None
        prev_alive = None
        for step in range(max_len):
            alive = [index for index in range(batch) if not finished[index]]
            if not alive:
                break
            alive_bodies = [bodies[index] for index in alive]
            if cached:
                device = memory.device
                if len(alive) == batch:
                    cross_kv_step = cross_kv_base
                else:
                    owner_idx = torch.tensor(alive, dtype=torch.long, device=device)
                    cross_kv_step = select_kv_cache(cross_kv_base, owner_idx)
                if self_kv is None:
                    past_self = None
                elif len(alive) == len(prev_alive):
                    past_self = self_kv
                else:
                    row_map = {image: pos for pos, image in enumerate(prev_alive)}
                    parent_idx = torch.tensor([row_map[image] for image in alive], dtype=torch.long, device=device)
                    past_self = select_kv_cache(self_kv, parent_idx)
                step_tokens = torch.tensor(
                    [[bos_id if step == 0 else body[-1]] for body in alive_bodies],
                    dtype=torch.long,
                    device=device,
                )
                logits, self_kv = decoder.decode_step(step_tokens, cross_kv_step, past_self_kv=past_self, offset=step)
                prev_alive = alive
                scores = mask_step_scores(logits[:, -1, :], alive_bodies, eos_id, banned_ids, min_len, no_repeat_ngram_size)
            else:
                scores = next_token_scores(
                    decoder, memory, alive, alive_bodies,
                    bos_id, eos_id, banned_ids, min_len, no_repeat_ngram_size,
                )
            ranked = torch.sort(scores, dim=-1, descending=True, stable=True)
            best_values = ranked.values[:, 0].tolist()
            best_tokens = ranked.indices[:, 0].tolist()
            for row, index in enumerate(alive):
                totals[index] += best_values[row]
                if best_tokens[row] == eos_id:
                    finished[index] = True
                else:
                    bodies[index].append(best_tokens[row])
    return [
        make_hypothesis(bodies[index], totals[index], finished[index], length_penalty_alpha, count_eos_in_length)
        for index in range(batch)
    ]


def beam_search_decode(
    decoder,
    memory,
    beam_size=3,
    bos_id=2,
    eos_id=3,
    banned_ids=(0, 1, 2),
    min_len=5,
    max_len=50,
    no_repeat_ngram_size=0,
    length_penalty_alpha=0.6,
    count_eos_in_length=True,
    use_cache=True,
):
    """批量束搜索解码：每步保留累计对数概率最高的 beam_size 条路径，终局按 length^alpha 归一化排序。"""
    if beam_size < 1:
        raise ValueError("beam_size must be at least 1")
    batch = memory.size(0)
    beams = [[([], 0.0, False, None)] for _ in range(batch)]
    cached = use_cache and hasattr(decoder, "prepare_cache") and hasattr(decoder, "decode_step")
    with inference_mode(decoder):
        cross_kv_base = decoder.prepare_cache(memory) if cached else None
        self_kv = None
        for step in range(max_len):
            alive = [
                (image, slot)
                for image in range(batch)
                for slot, candidate in enumerate(beams[image])
                if not candidate[2]
            ]
            if not alive:
                break
            alive_bodies = [beams[image][slot][0] for image, slot in alive]
            if cached:
                device = memory.device
                if step == 0:
                    cross_kv_step = cross_kv_base
                else:
                    owner_idx = torch.tensor([image for image, _ in alive], dtype=torch.long, device=device)
                    cross_kv_step = select_kv_cache(cross_kv_base, owner_idx)
                if self_kv is None:
                    past_self = None
                else:
                    parent_idx = torch.tensor(
                        [beams[image][slot][3] for image, slot in alive],
                        dtype=torch.long,
                        device=device,
                    )
                    past_self = select_kv_cache(self_kv, parent_idx)
                step_tokens = torch.tensor(
                    [[bos_id if step == 0 else body[-1]] for body in alive_bodies],
                    dtype=torch.long,
                    device=device,
                )
                logits, self_kv = decoder.decode_step(step_tokens, cross_kv_step, past_self_kv=past_self, offset=step)
                scores = mask_step_scores(logits[:, -1, :], alive_bodies, eos_id, banned_ids, min_len, no_repeat_ngram_size)
            else:
                scores = next_token_scores(
                    decoder, memory, [image for image, _ in alive], alive_bodies,
                    bos_id, eos_id, banned_ids, min_len, no_repeat_ngram_size,
                )
            ranked = torch.sort(scores, dim=-1, descending=True, stable=True)
            width = min(beam_size, scores.size(-1))
            values = ranked.values[:, :width].tolist()
            tokens = ranked.indices[:, :width].tolist()
            row_of = {pair: row for row, pair in enumerate(alive)}
            for image in range(batch):
                pool = []
                for slot, (body, total, done, _) in enumerate(beams[image]):
                    if done:
                        pool.append((body, total, True, None))
                        continue
                    row = row_of[(image, slot)]
                    for value, token in zip(values[row], tokens[row]):
                        if value == float("-inf"):
                            continue
                        if token == eos_id:
                            pool.append((body, total + value, True, None))
                        else:
                            pool.append((body + [token], total + value, False, row))
                pool.sort(key=lambda candidate: -candidate[1])
                beams[image] = pool[:beam_size]
    results = []
    for candidates in beams:
        ranked = [
            make_hypothesis(body, total, done, length_penalty_alpha, count_eos_in_length)
            for body, total, done, _ in candidates
        ]
        ended = [hypothesis for hypothesis in ranked if hypothesis["finished"]]
        best = sorted(ended or ranked, key=lambda hypothesis: -hypothesis["score"])[0]
        results.append({**best, "beams": ranked})
    return results


def generate(decoder, memory, config=None, strategy=None, **overrides):
    config = config or Config()
    options = {
        "bos_id": config.bos_id,
        "eos_id": config.eos_id,
        "banned_ids": (config.pad_id, config.unk_id, config.bos_id),
        "min_len": config.min_len,
        "max_len": config.max_len,
        "no_repeat_ngram_size": config.no_repeat_ngram_size,
        "length_penalty_alpha": config.length_penalty_alpha,
    }
    beam_size = overrides.pop("beam_size", config.beam_size)
    options.update(overrides)
    strategy = config.decode_strategy if strategy is None else strategy
    if strategy == "greedy":
        return greedy_decode(decoder, memory, **options)
    if strategy == "beam":
        return beam_search_decode(decoder, memory, beam_size=beam_size, **options)
    raise ValueError(f"unknown decode strategy {strategy!r}")

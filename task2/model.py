from pathlib import Path

import torch
import torch.nn as nn

from decoder import TransformerDecoder, build_self_attention_mask, greedy_decode
from encoder import ViTEncoder, load_timm_vit_weights
from task2.data import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    TOP_NUMERIC_KEYS,
    UNK_ID,
    canonicalize_target_dict,
    round1_nonneg,
    serialize_canonical_json,
)
from task2.fusion import SpatialGeoFusion


def build_task2_encoder(config):
    return ViTEncoder(
        img_size=config.image_size,
        patch_size=config.patch_size,
        embed_dim=config.embed_dim,
        num_layers=config.enc_num_layers,
        num_heads=config.enc_num_heads,
        mlp_ratio=config.enc_mlp_ratio,
        layer_norm_eps=config.enc_layer_norm_eps,
        embed_drop=config.enc_embed_drop,
        attn_drop=config.enc_attn_drop,
        proj_drop=config.enc_proj_drop,
        drop_path=config.enc_drop_path,
        keep_cls_token=True,
    )


def load_task1_encoder_weights(encoder, checkpoint_path):
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    if "encoder" in ckpt and isinstance(ckpt["encoder"], dict):
        state = ckpt["encoder"]
    elif "encoder_state_dict" in ckpt and isinstance(ckpt["encoder_state_dict"], dict):
        state = ckpt["encoder_state_dict"]
    elif "model" in ckpt and isinstance(ckpt["model"], dict):
        state = {
            k[len("encoder.") :]: v
            for k, v in ckpt["model"].items()
            if k.startswith("encoder.")
        }
    else:
        raise KeyError(f"encoder state dict not found in {checkpoint_path}; keys={list(ckpt.keys())}")
    missing, unexpected = encoder.load_state_dict(state, strict=True)
    return {"source": str(checkpoint_path), "missing": list(missing), "unexpected": list(unexpected)}


def initialize_task2_encoder(encoder, config):
    if config.task1_checkpoint:
        return load_task1_encoder_weights(encoder, config.task1_checkpoint)
    if config.vit_pretrained:
        return load_timm_vit_weights(encoder, model_name=config.vit_model_name, pretrained=True)
    return {"source": "random_init"}


class FoodLensTask2B2Model(nn.Module):
    def __init__(self, config, vocab_size):
        super().__init__()
        self.config = config
        self.vocab_size = int(vocab_size)
        self.encoder = build_task2_encoder(config)
        self.decoder = TransformerDecoder(
            vocab_size=self.vocab_size,
            embed_dim=config.embed_dim,
            num_layers=config.dec_num_layers,
            num_heads=config.dec_num_heads,
            ffn_dim=config.dec_ffn_dim,
            dropout=config.dec_dropout,
            pre_norm=config.dec_pre_norm,
            layer_norm_eps=config.dec_layer_norm_eps,
            tie_weights=config.dec_tie_weights,
            out_bias=config.dec_out_bias,
            pad_id=PAD_ID,
            pos_base=config.dec_pos_base,
            embed_init_std=config.dec_embed_init_std,
        )
        self.fusion = (
            SpatialGeoFusion(
                in_channels=config.aux_channels(),
                embed_dim=config.embed_dim,
                global_geo_dim=config.global_geo_dim,
                global_feat_dim=config.embed_dim * 2,
            )
            if config.use_fusion()
            else None
        )
        self.item_weight_head = nn.Sequential(
            nn.LayerNorm(config.embed_dim),
            nn.Linear(config.embed_dim, config.item_head_hidden),
            nn.GELU(),
            nn.Dropout(config.head_dropout),
            nn.Linear(config.item_head_hidden, 1),
        )
        self.global_head = nn.Sequential(
            nn.LayerNorm(config.embed_dim * 2),
            nn.Linear(config.embed_dim * 2, config.global_head_hidden),
            nn.GELU(),
            nn.Dropout(config.head_dropout),
            nn.Linear(config.global_head_hidden, len(TOP_NUMERIC_KEYS)),
        )

    def encode_visual(self, images, aux_map=None, global_geo=None):
        enc_out = self.encoder(images, keep_cls_token=True)
        v_cls = enc_out[:, 0, :]
        memory = enc_out[:, 1:, :]
        gate_stats = {"spatial_gate_abs_mean": 0.0, "global_gate_abs_mean": 0.0}
        if self.fusion is not None:
            memory = self.fusion.fuse_spatial(memory, aux_map)
        global_feat = torch.cat([v_cls, memory.mean(dim=1)], dim=-1)
        if self.fusion is not None:
            global_feat = self.fusion.fuse_global(global_feat, global_geo)
            gate_stats = self.fusion.gate_stats()
        return v_cls, memory, global_feat, gate_stats

    def decode_hidden(self, token_ids, memory, attention_mask=None):
        blocked = build_self_attention_mask(token_ids, self.decoder.pad_id, attention_mask)
        hidden = self.decoder.embed(token_ids)
        for layer in self.decoder.layers:
            hidden = layer(hidden, memory, blocked)
        if self.decoder.final_norm is not None:
            hidden = self.decoder.final_norm(hidden)
        return hidden

    def decode_step_hidden(self, token_ids, cross_kv, past_self_kv=None, offset=0):
        hidden = self.decoder.embed(token_ids, offset=offset)
        next_self_kv = []
        for index, layer in enumerate(self.decoder.layers):
            past = None if past_self_kv is None else past_self_kv[index]
            hidden, present = layer(
                hidden,
                memory=None,
                blocked=None,
                return_cross_attn=False,
                past_self_kv=past,
                cross_kv=cross_kv[index],
                use_cache=True,
            )
            next_self_kv.append(present)
        if self.decoder.final_norm is not None:
            hidden = self.decoder.final_norm(hidden)
        logits = self.decoder.project(hidden)
        return hidden, logits, next_self_kv

    def forward(self, images, dec_in_ids, aux_map=None, global_geo=None, attention_mask=None):
        _, memory, global_feat, gate_stats = self.encode_visual(images, aux_map=aux_map, global_geo=global_geo)
        hidden = self.decode_hidden(dec_in_ids, memory, attention_mask=attention_mask)
        name_logits = self.decoder.project(hidden)
        item_weight_log = self.item_weight_head(hidden).squeeze(-1)
        global_log = self.global_head(global_feat)
        return {
            "name_logits": name_logits,
            "item_weight_log": item_weight_log,
            "global_log": global_log,
            "gate_stats": gate_stats,
        }

    @torch.no_grad()
    def predict(
        self,
        images,
        vocab,
        aux_map=None,
        global_geo=None,
        min_items=None,
        max_items=None,
    ):
        was_training = self.training
        self.eval()
        try:
            min_k = self.config.min_items if min_items is None else int(min_items)
            max_k = self.config.max_items if max_items is None else int(max_items)
            device = images.device
            bsz = images.shape[0]
            _, memory, global_feat, gate_stats = self.encode_visual(
                images, aux_map=aux_map, global_geo=global_geo
            )
            global_log = self.global_head(global_feat)
            global_vals = torch.expm1(global_log.float().clamp(max=10.0)).clamp(min=0.0).cpu().tolist()

            cross_kv = self.decoder.prepare_cache(memory)
            cur_tokens = torch.full((bsz, 1), BOS_ID, dtype=torch.long, device=device)
            _, logits, self_kv = self.decode_step_hidden(cur_tokens, cross_kv, past_self_kv=None, offset=0)

            banned_base = {PAD_ID, UNK_ID, BOS_ID}
            generated_ids = [[] for _ in range(bsz)]
            generated_weights = [[] for _ in range(bsz)]
            finished = [False] * bsz

            next_tokens = []
            step0_logits = logits[:, 0, :].float().clone()
            for b in range(bsz):
                row = step0_logits[b]
                for bid in banned_base:
                    row[bid] = float("-inf")
                if min_k > 0:
                    row[EOS_ID] = float("-inf")
                chosen = int(torch.argmax(row).item())
                if chosen == EOS_ID:
                    finished[b] = True
                    next_tokens.append(EOS_ID)
                else:
                    next_tokens.append(chosen)

            for step in range(1, max_k + 1):
                if all(finished):
                    break
                cur_tokens = torch.tensor(next_tokens, dtype=torch.long, device=device).unsqueeze(1)
                hidden_k, logits_k, self_kv = self.decode_step_hidden(
                    cur_tokens, cross_kv, past_self_kv=self_kv, offset=step
                )
                w_log = self.item_weight_head(hidden_k[:, 0, :]).squeeze(-1)
                w_vals = torch.expm1(w_log.float().clamp(max=10.0)).clamp(min=0.0).cpu().tolist()

                step_logits = logits_k[:, 0, :].float().clone()
                next_tokens = []
                for b in range(bsz):
                    if finished[b]:
                        next_tokens.append(EOS_ID)
                        continue
                    tid = int(cur_tokens[b, 0].item())
                    generated_ids[b].append(tid)
                    generated_weights[b].append(float(w_vals[b]))
                    if step >= max_k:
                        finished[b] = True
                        next_tokens.append(EOS_ID)
                        continue
                    row = step_logits[b]
                    for bid in banned_base:
                        row[bid] = float("-inf")
                    for prev_id in generated_ids[b]:
                        row[prev_id] = float("-inf")
                    if step < min_k:
                        row[EOS_ID] = float("-inf")
                    chosen = int(torch.argmax(row).item())
                    if chosen == EOS_ID:
                        finished[b] = True
                        next_tokens.append(EOS_ID)
                    else:
                        next_tokens.append(chosen)

            outputs = []
            for b in range(bsz):
                items = [
                    {"name": vocab.decode_id(tid), "weight_g": round1_nonneg(w)}
                    for tid, w in zip(generated_ids[b], generated_weights[b])
                ]
                raw_dict = {"items": items}
                for i, key in enumerate(TOP_NUMERIC_KEYS):
                    raw_dict[key] = round1_nonneg(global_vals[b][i])
                canon_dict = canonicalize_target_dict(raw_dict, sort_items=True, dedup_items=True)
                canon_text = serialize_canonical_json(canon_dict, sort_items=True, dedup_items=True)
                outputs.append(
                    {
                        "prediction_json": canon_dict,
                        "prediction_text": canon_text,
                        "gate_stats": dict(gate_stats),
                    }
                )
            return outputs
        finally:
            if was_training:
                self.train()


class FoodLensTask2Seq2SeqModel(nn.Module):
    def __init__(self, config, vocab_size):
        super().__init__()
        self.config = config
        self.vocab_size = int(vocab_size)
        self.encoder = build_task2_encoder(config)
        self.decoder = TransformerDecoder(
            vocab_size=self.vocab_size,
            embed_dim=config.embed_dim,
            num_layers=config.dec_num_layers,
            num_heads=config.dec_num_heads,
            ffn_dim=config.dec_ffn_dim,
            dropout=config.dec_dropout,
            pre_norm=config.dec_pre_norm,
            layer_norm_eps=config.dec_layer_norm_eps,
            tie_weights=config.dec_tie_weights,
            out_bias=config.dec_out_bias,
            pad_id=PAD_ID,
            pos_base=config.dec_pos_base,
            embed_init_std=config.dec_embed_init_std,
        )

    def forward(self, images, dec_in_ids, aux_map=None, global_geo=None, attention_mask=None):
        enc_out = self.encoder(images, keep_cls_token=True)
        memory = enc_out[:, 1:, :]
        logits = self.decoder(dec_in_ids, memory, attention_mask=attention_mask)
        return {"name_logits": logits}

    @torch.no_grad()
    def predict(self, images, seq2seq_tokenizer, aux_map=None, global_geo=None, max_len=None):
        was_training = self.training
        self.eval()
        try:
            enc_out = self.encoder(images, keep_cls_token=True)
            memory = enc_out[:, 1:, :]
            limit = self.config.seq2seq_max_len if max_len is None else int(max_len)
            hyps = greedy_decode(
                self.decoder,
                memory,
                bos_id=BOS_ID,
                eos_id=EOS_ID,
                banned_ids=(PAD_ID, UNK_ID, BOS_ID),
                max_len=limit,
                min_len=1,
                no_repeat_ngram_size=0,
            )
            outputs = []
            for hyp in hyps:
                text = seq2seq_tokenizer.decode(hyp["token_ids"])
                outputs.append({"prediction_text": text})
            return outputs
        finally:
            if was_training:
                self.train()


def build_task2_model(config, vocab_size, initialize_weights=True):
    if config.arch == "seq2seq":
        model = FoodLensTask2Seq2SeqModel(config, vocab_size=vocab_size)
    elif config.arch == "b2":
        model = FoodLensTask2B2Model(config, vocab_size=vocab_size)
    else:
        raise ValueError(f"unknown task2 arch {config.arch!r}")
    init_report = None
    if initialize_weights:
        init_report = initialize_task2_encoder(model.encoder, config)
    return model, init_report

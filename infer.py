"""FoodLens 推理与注意力追踪模块：加载权重、单图/批量生成描述及提取 24x24 跨模态注意力热图。"""

import os
from contextlib import contextmanager

import torch

from config import Config
from data import build_transform, load_image
from decoder import build_decoder, generate
from encoder import build_encoder

CHECKPOINT_META_KEYS = (
    "kind",
    "epoch",
    "global_step",
    "train_loss",
    "val_loss",
    "primary_metric",
    "metrics",
    "best_score",
    "best_metric_name",
    "steps_per_epoch",
    "total_steps",
)
TRACE_DECIMALS = 4
SUM_DECIMALS = 6


def resolve_device(device=None):
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@contextmanager
def eval_mode(*modules):
    states = [module.training for module in modules]
    for module in modules:
        module.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        for module, state in zip(modules, states):
            module.train(state)


def round_nested(tensor, decimals=TRACE_DECIMALS):
    return torch.round(tensor.detach().cpu().double(), decimals=decimals).tolist()


def patch_energy_grid(memory, grid_size):
    patches = memory[:, -grid_size * grid_size :, :].float()
    return patches.norm(dim=-1).reshape(memory.size(0), grid_size, grid_size)


def cross_attention_grid(decoder, memory, token_ids, grid_size):
    """提取解码器最后一层交叉注意力，按头求均值并还原为 (grid_size, grid_size) 空间网格。"""
    ids = torch.tensor([[int(token) for token in token_ids]], dtype=torch.long, device=memory.device)
    _, cross_attns = decoder(ids, memory, return_cross_attn=True)
    averaged = cross_attns[-1][0].float().mean(dim=0)
    return averaged[:, -grid_size * grid_size :].reshape(-1, grid_size, grid_size)


def describe_hypothesis(hypothesis, tokenizer):
    token_ids = [int(token) for token in hypothesis["token_ids"]]
    return {
        "caption": tokenizer.decode(token_ids),
        "tokens": [tokenizer.tokenizer.id_to_token(token) for token in token_ids],
        "token_ids": token_ids,
        "score": float(hypothesis["score"]),
        "logprob_sum": float(hypothesis["logprob_sum"]),
        "finished": bool(hypothesis["finished"]),
    }


def load_model_from_checkpoint(checkpoint_path, config=None, device=None):
    device = resolve_device(device)
    payload = torch.load(os.fspath(checkpoint_path), map_location="cpu", weights_only=True)
    if config is None:
        config = Config.from_dict(payload["config"])
    encoder = build_encoder(config)
    decoder = build_decoder(config, vocab_size=payload["decoder"]["token_embedding.weight"].shape[0])
    encoder.load_state_dict(payload["encoder"])
    decoder.load_state_dict(payload["decoder"])
    encoder.to(device).eval()
    decoder.to(device).eval()
    meta = {key: payload[key] for key in CHECKPOINT_META_KEYS if key in payload}
    return encoder, decoder, config, meta


def caption_images(
    image_sources,
    encoder,
    decoder,
    tokenizer,
    config=None,
    strategy=None,
    device=None,
    return_trace=False,
    batch_size=None,
):
    config = config or Config()
    if device is None:
        device = next(encoder.parameters()).device
    else:
        device = torch.device(device)
        encoder.to(device)
        decoder.to(device)
    strategy = config.decode_strategy if strategy is None else strategy
    transform = build_transform(False, config)
    sources = list(image_sources)
    chunk = config.batch_size if batch_size is None else batch_size
    grid_size = encoder.grid_size
    results = []
    with eval_mode(encoder, decoder):
        for start in range(0, len(sources), chunk):
            images = torch.stack([transform(load_image(source)) for source in sources[start : start + chunk]])
            memory = encoder(images.to(device))
            energy = patch_energy_grid(memory, grid_size)
            for row, hypothesis in enumerate(generate(decoder, memory, config, strategy=strategy)):
                described = describe_hypothesis(hypothesis, tokenizer)
                if not return_trace:
                    results.append(described["caption"])
                    continue
                attn = cross_attention_grid(
                    decoder, memory[row : row + 1], [config.bos_id] + described["token_ids"], grid_size
                )
                results.append(
                    {
                        **described,
                        "strategy": strategy,
                        "beams": [describe_hypothesis(beam, tokenizer) for beam in hypothesis.get("beams", [])],
                        "grid_size": grid_size,
                        "patch_energy": round_nested(energy[row]),
                        "cross_attn_tokens": described["tokens"] + [config.eos_token],
                        "cross_attn_grid": round_nested(attn),
                        "cross_attn_sums": round_nested(attn.sum(dim=(1, 2)), SUM_DECIMALS),
                    }
                )
    return results


def caption_image(
    image_source,
    encoder,
    decoder,
    tokenizer,
    config=None,
    strategy=None,
    device=None,
    return_trace=False,
):
    return caption_images([image_source], encoder, decoder, tokenizer, config, strategy, device, return_trace)[0]

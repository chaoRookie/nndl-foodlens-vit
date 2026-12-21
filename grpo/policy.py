import torch
from torch import nn
from torch.nn import functional as F


def advantages(scores):
    delta = scores - scores.mean(-1, keepdim=True)
    std = scores.std(-1, keepdim=True, unbiased=False)
    return torch.where(std > 1e-7, delta / std.clamp_min(1e-7), 0.)


def distribution(logits, cfg, offset=0):
    scores = logits.float().clone()
    scores[..., [cfg.pad_id, cfg.unk_id, cfg.bos_id]] = -torch.inf
    scores[:, :max(0, cfg.min_len - offset), cfg.eos_id] = -torch.inf
    return scores.log_softmax(-1)


@torch.no_grad()
def sample(dec, memory, cfg, group=8):
    n = memory.size(0) * group
    kv = [(k.repeat_interleave(group, 0), v.repeat_interleave(group, 0)) for k, v in dec.prepare_cache(memory)]
    token = torch.full((n, 1), cfg.bos_id, device=memory.device, dtype=torch.long)
    past = None
    active = torch.ones_like(token, dtype=torch.bool)
    ids, probs, valid = [], [], []
    for pos in range(cfg.max_len):
        logits, past = dec.decode_step(token, kv, past, offset=pos)
        logs = distribution(logits, cfg, pos).squeeze(1)
        token = (logs - torch.empty_like(logs).exponential_().log()).argmax(-1, keepdim=True)
        valid.append(active)
        ids.append(token)
        probs.append(logs.gather(1, token))
        active = active & token.ne(cfg.eos_id)
        if pos % 8 == 7 and not active.any():
            break
    mask = torch.cat(valid, 1)
    return torch.cat(ids, 1).masked_fill(~mask, cfg.pad_id), torch.cat(probs, 1).masked_fill(~mask, 0), mask


def logp(dec, memory, ids, mask, cfg):
    inputs = F.pad(ids[:, :-1], (1, 0), value=cfg.bos_id)
    logits = dec(inputs, memory.repeat_interleave(ids.size(0) // memory.size(0), 0))
    chosen = ids.masked_fill(~mask, cfg.eos_id)
    return distribution(logits, cfg).gather(2, chosen.unsqueeze(-1)).squeeze(-1).masked_fill(~mask, 0)


def objective(current, old, ref, mask, adv):
    ratio = (current - old).exp()
    advantage = adv.reshape(-1, 1)
    gain = torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage)
    diff = ref - current
    kl = diff.expm1() - diff
    loss = ((.01 * kl - gain) * mask).sum(1) / mask.sum(1)
    return loss.mean(), kl.detach()[mask].mean()


class Policy(nn.Module):
    def __init__(self, enc, dec, classes=0, dim=768):
        super().__init__()
        self.enc = enc
        self.dec = dec
        self.head = nn.Linear(dim, classes) if classes else None

    def optimizer(self):
        groups = [{"params": self.enc.parameters(), "lr": 1e-6}, {"params": self.dec.parameters(), "lr": 5e-6}]
        if self.head is not None:
            groups.append({"params": self.head.parameters(), "lr": 1e-4})
        return torch.optim.AdamW(groups, weight_decay=.01)

    def forward(self, images, ids, mask, cfg, labels):
        features = self.enc(images, keep_cls_token=True)
        cls = F.cross_entropy(self.head(features[:, 0]).float(), labels) if self.head is not None else features.new_zeros(())
        return logp(self.dec, features[:, 1:], ids, mask, cfg), cls

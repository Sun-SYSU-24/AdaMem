from dataclasses import dataclass
from types import SimpleNamespace

import torch


@dataclass
class Rollout:
    actions: torch.Tensor
    step_valid: torch.Tensor
    old_log_probs: torch.Tensor
    legal_masks: torch.Tensor
    support: torch.Tensor


def logdist(z, mask):
    if (~mask.any(-1)).any():
        raise ValueError("No available action")
    return torch.log_softmax(z.masked_fill(~mask, -torch.inf), dim=-1)


def nucleus(z, mask, cutoff):
    if cutoff == 1:
        return mask.clone()
    p = logdist(z, mask).exp()
    probs, ids = p.sort(dim=-1, descending=True, stable=True)
    included = (probs.cumsum(-1) - probs) < cutoff
    return torch.zeros_like(mask).scatter(-1, ids, included) & mask


def encoded(policy, batch, g):
    h = policy.encode(batch[0], batch[1])
    return h.repeat_interleave(g, dim=0)


@torch.no_grad()
def sample_groups(policy, batch, group_size, max_items, generator):
    b, n, _ = batch[1].shape
    g, k = group_size, max_items
    if g < 2 or not 1 <= k <= n:
        raise ValueError("Need G >= 2 and 1 <= K <= N")
    h = encoded(policy, batch, g)
    ids = torch.empty((b * g, 0), dtype=torch.long, device=h.device)
    logps, legal, support = [], [], []
    for _ in range(k):
        z, allowed = policy.logits(h, ids)
        z, allowed = z[:, -1] / policy.temperature, allowed[:, -1]
        keep = nucleus(z, allowed, policy.top_p)
        lp = logdist(z, keep)
        a = torch.multinomial(lp.exp(), 1, generator=generator)
        logps.append(lp.gather(-1, a))
        ids = torch.cat((ids, a), dim=1)
        legal.append(allowed)
        support.append(keep)
    return Rollout(
        ids.reshape(b, g, k),
        torch.ones(b, g, k, dtype=torch.bool, device=h.device),
        torch.cat(logps, 1).reshape(b, g, k),
        torch.stack(legal, 1).reshape(b, g, k, n),
        torch.stack(support, 1).reshape(b, g, k, n),
    )


def recompute_steps(policy, batch, sampled):
    b, g, k = sampled.actions.shape
    h = encoded(policy, batch, g)
    prefix = sampled.actions.reshape(b * g, k)[:, :-1]
    z, legal = policy.logits(h, prefix)
    z = z.reshape(b, g, k, -1) / policy.temperature
    legal = legal.reshape_as(z)
    if not torch.equal(legal, sampled.legal_masks) or (sampled.support & ~legal).any():
        raise ValueError("The legal action space changed")
    full = logdist(z, legal)
    behaviour = logdist(z, sampled.support)
    picked = behaviour.gather(-1, sampled.actions.unsqueeze(-1)).squeeze(-1)
    if not torch.isfinite(picked).all():
        raise ValueError("Invalid action on the rollout support")
    return SimpleNamespace(
        log_probs=picked, distribution_log_probs=full, legal_masks=legal
    )

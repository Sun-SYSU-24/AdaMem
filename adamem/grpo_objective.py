import torch


def grpo_loss(
    new,
    old,
    valid,
    advantages,
    groups,
    *,
    clip_epsilon,
    kl_coef,
    entropy_coef,
    new_distribution_log_probs,
    ref_distribution_log_probs,
    legal_masks,
    clip_upper=None,
):
    clip_upper = clip_epsilon if clip_upper is None else clip_upper
    lp = new_distribution_log_probs.double().masked_fill(~legal_masks, 0)
    rp = ref_distribution_log_probs.detach().double().masked_fill(~legal_masks, 0)
    lp = lp - torch.logsumexp(
        lp.masked_fill(~legal_masks, -torch.inf), -1, keepdim=True
    )
    rp = rp - torch.logsumexp(
        rp.masked_fill(~legal_masks, -torch.inf), -1, keepdim=True
    )
    prob = lp.exp().masked_fill(~legal_masks, 0)
    kl = (prob * (lp - rp)).sum(-1)
    entropy = -(prob * lp).sum(-1)
    ratio = (new - old.detach()).exp()
    a = advantages.detach().unsqueeze(-1)
    gain = torch.minimum(ratio * a, ratio.clamp(1 - clip_epsilon, 1 + clip_upper) * a)

    def mean(v):
        traj = v.masked_fill(~valid, 0).sum(-1) / valid.sum(-1).clamp_min(1)
        return traj[groups].mean() if groups.any() else new.sum() * 0

    pg, kl, ent = mean(gain), mean(kl), mean(entropy)
    return {
        "pg": pg,
        "kl": kl,
        "entropy": ent,
        "loss": -pg + kl_coef * kl - entropy_coef * ent,
    }

import math

import torch


def group_advantages(rows, epsilon=1e-6):
    if not rows or len(rows[0]) < 2 or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("Need a rectangular grouped reward matrix")
    if (
        any(v is not None and not math.isfinite(v) for r in rows for v in r)
        or epsilon <= 0
    ):
        raise ValueError("Invalid reward or epsilon")
    valid = torch.tensor(
        [all(v is not None for v in r) for r in rows], dtype=torch.bool
    )
    y = torch.tensor(
        [[0 if v is None else float(v) for v in r] for r in rows], dtype=torch.float64
    )
    y[~valid] = 0
    mu = y.mean(1)
    std = y.std(1, correction=0)
    return {
        "advantages": (y - mu[:, None]) / (std[:, None] + epsilon),
        "group_valid": valid,
        "zero_variance": valid & (std == 0),
        "reward_mean": mu,
        "reward_std": std,
    }


@torch.no_grad()
def diversity(pool, actions, epsilon=0.1):

    if not epsilon > 0 or actions.shape[2] < 1:
        raise ValueError("Invalid diversity settings")
    h = pool[
        torch.arange(len(pool), device=pool.device)[:, None, None], actions
    ].double()
    if (h.norm(dim=-1) == 0).any():
        raise ValueError("Zero vector in diversity calculation")
    h = torch.nn.functional.normalize(h, dim=-1)
    k = actions.size(2)
    sign, value = torch.linalg.slogdet(
        torch.eye(k, dtype=h.dtype, device=h.device)
        + (h @ h.transpose(-1, -2)) / epsilon
    )
    if (sign <= 0).any():
        raise FloatingPointError("Invalid Gram matrix")
    return (value / (k * math.log1p(1 / epsilon))).clamp(0.0, 1.0)

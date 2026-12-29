from __future__ import annotations

import math
from copy import deepcopy
from numbers import Real

import torch

from adamem.grpo_rewards import group_advantages

DEFAULT_SV_OPTIONS = {
    "tau": 1.0,
    "ema_rate": 0.1,
    "difficulty_epsilon": 1e-4,
    "gamma": 1.0,
    "base_weights": {
        "task": 1.0,
        "self_verification": 1.0,
    },
}


def _number(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{name}: finite real number required")
    return float(value)


def validate_sv_config(config):

    if config is None:
        return None
    if not isinstance(config, dict):
        raise TypeError("sv_grpo must be None or a dict")

    unknown = set(config) - set(DEFAULT_SV_OPTIONS)
    if unknown:
        raise ValueError(f"unknown SV-GRPO fields: {sorted(unknown)}")

    c = {**deepcopy(DEFAULT_SV_OPTIONS), **deepcopy(config)}

    for key in ("tau", "ema_rate", "difficulty_epsilon", "gamma"):
        c[key] = _number(c[key], f"sv_grpo.{key}")

    if c["tau"] <= 0 or c["difficulty_epsilon"] <= 0:
        raise ValueError("SV tau and difficulty_epsilon must be positive")
    if not 0 < c["ema_rate"] <= 1:
        raise ValueError("SV ema_rate must be in (0, 1]")
    if c["gamma"] < 0:
        raise ValueError("SV gamma must be nonnegative")

    weights = c["base_weights"]
    if not isinstance(weights, dict):
        raise TypeError("SV base_weights must be a dict")
    if any(
        not isinstance(key, str) or not key or key.strip() != key for key in weights
    ):
        raise ValueError("SV component names must be nonempty trimmed strings")
    if not {"task", "self_verification"} <= set(weights):
        raise ValueError("SV base_weights must include task and self_verification")

    weights = {
        key: _number(weights[key], f"sv_grpo.base_weights.{key}")
        for key in sorted(weights)
    }
    if any(value < 0 for value in weights.values()):
        raise ValueError("SV base weights must be nonnegative")

    try:
        total = math.fsum(weights.values())
    except OverflowError as exc:
        raise ValueError("SV total base weight overflow") from exc
    if not math.isfinite(total) or total <= 0:
        raise ValueError("at least one SV base weight must be positive")

    c["base_weights"] = weights
    return c


def initial_sv_state():
    return {
        "version": 1,
        "statistics_updates": 0,
        "ema": None,
    }


def validate_sv_state(state, config):

    if not isinstance(state, dict) or set(state) != {
        "version",
        "statistics_updates",
        "ema",
    }:
        raise ValueError("invalid SV state schema")
    if type(state["version"]) is not int or state["version"] != 1:
        raise ValueError("invalid SV state version")

    n = state["statistics_updates"]
    if type(n) is not int or n < 0:
        raise ValueError("invalid SV statistics cursor")

    ema = state["ema"]
    if n == 0:
        if ema is not None:
            raise ValueError("uninitialized SV state must have ema=None")
        return

    if config is None:
        raise ValueError("disabled SV must not have statistics updates")
    if not isinstance(ema, dict) or set(ema) != set(config["base_weights"]):
        raise ValueError("SV EMA components differ from configuration")

    for key, value in ema.items():
        value = _number(value, f"sv_state.ema.{key}")

        if not 0 <= value <= 1 / 3 + 1e-12:
            raise ValueError("SV EMA outside the [0, 1/3] range")


def _matrix(rows, batch, group, *, accuracy=False, name):

    if (
        not isinstance(rows, (list, tuple))
        or len(rows) != batch
        or any(not isinstance(row, (list, tuple)) or len(row) != group for row in rows)
    ):
        raise ValueError(f"{name} must have shape [B,G]")

    values = torch.zeros((batch, group), dtype=torch.float64)
    group_valid = torch.ones(batch, dtype=torch.bool)

    for b, row in enumerate(rows):
        for g, value in enumerate(row):
            if value is None:
                group_valid[b] = False
                continue

            if accuracy:
                if type(value) not in (int, bool) or value not in (0, 1):
                    raise ValueError(f"{name}[{b}][{g}] must be 0, 1, or None")
                values[b, g] = float(value)
            else:
                value = _number(value, f"{name}[{b}][{g}]")
                if not 0 <= value <= 1:
                    raise ValueError(
                        f"{name} must be mapped to [0,1] before SV aggregation"
                    )
                values[b, g] = value

    return values, group_valid


def _effective_weights(config, ema):

    names = list(config["base_weights"])
    base = torch.tensor(
        [config["base_weights"][key] for key in names],
        dtype=torch.float64,
    )

    if config["gamma"] == 0:
        return base

    logs = []
    for key in names:
        w0 = config["base_weights"][key]
        if w0 == 0:
            logs.append(-math.inf)
            continue

        value = math.log(w0) + config["gamma"] * math.log(
            ema[key] + config["difficulty_epsilon"]
        )
        if not math.isfinite(value):
            raise ValueError("SV adaptive log-weight overflow")
        logs.append(value)

    weights = torch.softmax(torch.tensor(logs, dtype=torch.float64), dim=0) * math.fsum(
        config["base_weights"].values()
    )

    if not torch.isfinite(weights).all() or (weights[base > 0] <= 0).any():
        raise ValueError("SV adaptive weights overflow/underflow; reduce gamma")
    return weights


def _json_rows(values, group_valid):

    data = values.detach().cpu().tolist()
    return [
        row if bool(group_valid[b]) else [None] * len(row) for b, row in enumerate(data)
    ]


@torch.no_grad()
def sv_group_advantages(
    old_log_probs,
    step_valid,
    rewards,
    accuracy_labels,
    *,
    config,
    state,
    extra_rewards=None,
    epsilon=1e-6,
    filter_constant_success=False,
    success_gate=True,
    aggregation="component",
):

    config = validate_sv_config(config)
    if config is None:
        raise ValueError("sv_group_advantages requires enabled SV")
    validate_sv_state(state, config)

    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("advantage epsilon must be positive")
    if (
        old_log_probs.ndim != 3
        or not old_log_probs.is_floating_point()
        or step_valid.dtype != torch.bool
        or step_valid.shape != old_log_probs.shape
    ):
        raise ValueError("SV log_probs/step_valid must have shape [B,G,T]")

    batch, group, _ = old_log_probs.shape
    if batch < 1 or group < 2:
        raise ValueError("SV requires B>=1 and G>=2")

    lp = old_log_probs.detach().to(device="cpu", dtype=torch.float64)
    mask = step_valid.detach().cpu()
    if not torch.isfinite(lp[mask]).all():
        raise ValueError("non-finite SV log probability on a valid action")

    task_stats = group_advantages(rewards, epsilon)
    task_values, task_valid = _matrix(rewards, batch, group, name="task")
    accuracy, accuracy_valid = _matrix(
        accuracy_labels,
        batch,
        group,
        accuracy=True,
        name="accuracy_labels",
    )

    extras = {} if extra_rewards is None else extra_rewards
    if not isinstance(extras, dict):
        raise TypeError("extra_rewards must be a dict")

    expected_extras = set(config["base_weights"]) - {"task", "self_verification"}
    if set(extras) != expected_extras:
        raise ValueError(
            f"extra_rewards must contain exactly {sorted(expected_extras)}"
        )

    component_values = {"task": task_values}
    component_valid = {"task": task_valid}

    for key in sorted(expected_extras):
        values, valid = _matrix(extras[key], batch, group, name=key)
        component_values[key] = values
        component_valid[key] = valid

    lengths = mask.sum(dim=-1)
    valid = task_valid & accuracy_valid & (lengths > 0).all(dim=-1)
    for component_mask in component_valid.values():
        valid &= component_mask

    if filter_constant_success:
        valid &= (accuracy != accuracy[:, :1]).any(dim=1)

    scores = torch.zeros((batch, group), dtype=torch.float64)
    verification = torch.zeros_like(scores)
    endogenous = torch.zeros_like(scores)

    if valid.any():
        selected_lp = lp[valid].masked_fill(~mask[valid], 0)

        scores[valid] = (selected_lp / lengths[valid, :, None]).sum(dim=-1)
        if not torch.isfinite(scores[valid]).all():
            raise ValueError("non-finite SV mean trajectory score")

        pairwise = (scores[valid, :, None] - scores[valid, None, :]) / config["tau"]

        verification[valid] = torch.sigmoid(pairwise).mean(dim=-1)

        endogenous[valid] = (accuracy[valid] if success_gate else 1.0) * (
            1 - verification[valid]
        )
        if not torch.isfinite(endogenous[valid]).all():
            raise ValueError("non-finite endogenous SV reward")

    component_values["self_verification"] = endogenous
    names = list(config["base_weights"])

    stacked = torch.stack([component_values[key] for key in names], dim=-1)
    component_advantages = torch.zeros_like(stacked)
    component_zero_variance = torch.zeros((batch, len(names)), dtype=torch.bool)
    advantages = torch.zeros((batch, group), dtype=torch.float64)

    next_state = deepcopy(state)
    batch_std = difficulty = weights = None

    if valid.any():
        r = stacked[valid]
        means = r.mean(dim=1, keepdim=True)
        stds = r.std(dim=1, correction=0, keepdim=True)
        same = (r == r[:, :1, :]).all(dim=1)

        normalized = (r - means) / (stds + epsilon)

        normalized = normalized.masked_fill(same[:, None, :], 0)

        component_advantages[valid] = normalized
        component_zero_variance[valid] = same

        batch_std = stds.squeeze(1).mean(dim=0)
        difficulty = 1 - 1 / (1 + batch_std)

        observed = {key: float(difficulty[k]) for k, key in enumerate(names)}

        if state["ema"] is None:
            ema = observed
        else:
            m = config["ema_rate"]
            ema = {
                key: (1 - m) * state["ema"][key] + m * observed[key] for key in names
            }

        next_state = {
            "version": 1,
            "statistics_updates": state["statistics_updates"] + 1,
            "ema": ema,
        }
        validate_sv_state(next_state, config)

        weights = _effective_weights(config, ema)
        advantages[valid] = (normalized * weights[None, None, :]).sum(dim=-1)

        if aggregation == "scalar":
            score = (r * weights[None, None, :]).sum(-1)
            advantages[valid] = (score - score.mean(1, keepdim=True)) / (
                score.std(1, correction=0, keepdim=True) + epsilon
            )
        elif aggregation == "gdpo":
            weights = torch.ones_like(weights) / len(names)
            score = normalized.mean(-1)
            advantages[valid] = (score - score.mean()) / (
                score.std(correction=0) + epsilon
            )
        elif aggregation != "component":
            raise ValueError("Unknown advantage aggregation")
        if not torch.isfinite(advantages[valid]).all():
            raise ValueError("non-finite aggregated SV advantage")

    report = {
        "method": "sv_grpo_group_std",
        "trajectory_unit": "memory_selection_action",
        "success_gate": success_gate,
        "aggregation": aggregation,
        "reward_stop_gradient": True,
        "group_valid": valid.tolist(),
        "task_group_valid": task_valid.tolist(),
        "accuracy_group_valid": accuracy_valid.tolist(),
        "nonempty_sequences": (lengths > 0).tolist(),
        "extra_component_group_valid": {
            key: component_valid[key].tolist() for key in sorted(expected_extras)
        },
        "scores": _json_rows(scores, valid),
        "verification": _json_rows(verification, valid),
        "endogenous_rewards": _json_rows(endogenous, valid),
        "component_rewards": {
            key: _json_rows(component_values[key], valid) for key in names
        },
        "component_advantages": {
            key: _json_rows(component_advantages[..., k], valid)
            for k, key in enumerate(names)
        },
        "component_group_zero_variance": {
            key: [
                bool(component_zero_variance[b, k]) if bool(valid[b]) else None
                for b in range(batch)
            ]
            for k, key in enumerate(names)
        },
        "batch_reward_std": (
            {key: float(batch_std[k]) for k, key in enumerate(names)}
            if batch_std is not None
            else None
        ),
        "difficulty": (
            {key: float(difficulty[k]) for k, key in enumerate(names)}
            if difficulty is not None
            else None
        ),
        "base_weights": deepcopy(config["base_weights"]),
        "effective_weights": (
            {key: float(weights[k]) for k, key in enumerate(names)}
            if weights is not None
            else None
        ),
        "group_zero_aggregated_advantage": [
            bool((advantages[b] == 0).all()) if bool(valid[b]) else None
            for b in range(batch)
        ],
        "state_before": deepcopy(state),
        "state_after": deepcopy(next_state),
        "final_batch_normalization": aggregation == "gdpo",
    }

    return {
        "advantages": advantages.detach(),
        "group_valid": valid.detach(),
        "zero_variance": (task_stats["zero_variance"] & valid).detach(),
        "reward_mean": task_stats["reward_mean"].masked_fill(~valid, 0).detach(),
        "reward_std": task_stats["reward_std"].masked_fill(~valid, 0).detach(),
        "sv_report": report,
        "next_state": next_state,
    }

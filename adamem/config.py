import json
import math

from score_runs import METRICS

from .data import require
from .f_grpo_sv_rewards import validate_sv_config


def resolve(path, variant):
    x = json.loads(path.read_text(encoding="utf-8"))
    require(
        x["format_version"] == 1 and variant in x["variants"],
        "Unknown configuration format or variant",
    )
    cfg = x["selector"]
    for name, val in x["variants"][variant].items():
        node = cfg
        *parents, leaf = name.split(".")
        for k in parents:
            node = node[k]
        require(leaf in node, "Unsupported variant setting")
        node[leaf] = val
    g = cfg["grpo"]
    require(
        all(
            type(cfg[k]) is bool
            for k in ("encoder", "sequential", "success_gate", "shuffle_order")
        )
        and type(g["filter_constant_success"]) is bool,
        "Invalid switch",
    )
    sizes = [
        cfg[k]
        for k in ("pool_size", "heads", "batch_size", "updates", "checkpoint_interval")
    ] + [g[k] for k in ("group_size", "max_items", "updates_per_rollout")]
    require(
        all(type(v) is int and v >= 1 for v in sizes) and g["group_size"] >= 2,
        "Invalid dimensions",
    )
    require(
        cfg["retrieval"] == "full" or cfg["pool_size"] >= g["max_items"],
        "Pool too small",
    )
    require(
        cfg["retrieval"] in ("hnsw", "full", "exact")
        and cfg["aggregation"] in ("component", "scalar", "gdpo"),
        "Unknown mode",
    )
    require(
        0 < cfg["top_p"] <= 1 and 0 <= g["clip_epsilon"] < 1,
        "Invalid sampling cutoff or clipping",
    )
    require(
        all(
            0 < v < math.inf
            for v in (
                cfg["epsilon_div"],
                g["temperature"],
                g["advantage_epsilon"],
                g["learning_rate"],
                g["clip_upper"],
            )
        )
        and 0 <= g["kl_coef"] < math.inf,
        "Invalid optimization settings",
    )
    g["sv_grpo"] = validate_sv_config(g["sv_grpo"])
    require(
        g["sv_grpo"]
        and set(g["sv_grpo"]["base_weights"])
        == {"task", "diversity", "self_verification"},
        "Need three reward settings",
    )
    a = x["agent"]
    require(
        0 < a["temperature"] < math.inf
        and 0 < a["top_p"] <= 1
        and all(
            type(a[k]) is int and a[k] > 0
            for k in ("max_tokens", "episode_max_tokens", "episode_max_rounds")
        ),
        "Invalid agent settings",
    )
    allowed = {
        "AIME-24": "integer",
        "AIME-25": "integer",
        "MMLU-Pro": "choice",
        "ZebraLogic": "grid",
        "ALFWorld": "environment",
        "BREAK": "qdmr",
        "LiveCodeBench": "sandbox",
    }
    require(set(x["benchmarks"]) == set(METRICS), "Check dataset names")
    for ds, p in x["benchmarks"].items():
        require(
            p["grader"] == allowed[ds]
            and p["metric"] == METRICS[ds]
            and p["draws"] == (64 if METRICS[ds] == "avg@64" else 1),
            "Metric or grader differs",
        )
    return {
        "selector": cfg,
        "agent": a,
        "benchmarks": x["benchmarks"],
        "variant": variant,
    }

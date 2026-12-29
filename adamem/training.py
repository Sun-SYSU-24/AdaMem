from copy import deepcopy

import torch

from .data import require
from .f_grpo_sv_rewards import initial_sv_state, sv_group_advantages, validate_sv_state
from .grpo_objective import grpo_loss
from .grpo_rewards import diversity
from .policy import Pointer
from .sampling import recompute_steps, sample_groups


class Trainer:
    def __init__(self, cfg, dim, device, seed):
        self.cfg = deepcopy(cfg)
        self.g = self.cfg["grpo"]
        self.device = torch.device(device)
        self.policy = Pointer(
            dim,
            heads=cfg["heads"],
            temperature=self.g["temperature"],
            top_p=cfg["top_p"],
            encoder=cfg["encoder"],
            sequential=cfg["sequential"],
        ).to(device)
        self.ref = deepcopy(self.policy).eval().requires_grad_(False)
        self.opt = torch.optim.AdamW(
            self.policy.parameters(), lr=self.g["learning_rate"]
        )
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.state = initial_sv_state()
        self.updates = 0
        self.batches = 0

    def fit_batch(self, keys, batch, mapping, verify):
        self.policy.train()
        g = self.g
        require(
            len(keys) == len(mapping) == len(batch[0]) and len(set(keys)) == len(keys),
            "Invalid query batch",
        )
        require(
            all(len(ids) == batch[1].size(1) == len(set(ids)) for ids in mapping),
            "Bad candidate mapping",
        )
        rollout = sample_groups(
            self.policy, batch, g["group_size"], g["max_items"], self.generator
        )
        outcomes = []
        for q, neighbors, group in zip(
            keys, mapping, rollout.actions.tolist(), strict=True
        ):
            ys = []
            for j, trajectory in enumerate(group):
                ids = [neighbors[k] for k in trajectory]
                result = verify("train", q, ids, j)
                require(
                    type(result) in (int, bool) and result in (0, 1),
                    "Binary success required",
                )
                ys.append(int(result))
            outcomes.append(ys)
        div = diversity(batch[1], rollout.actions, self.cfg["epsilon_div"])
        adv = sv_group_advantages(
            rollout.old_log_probs,
            rollout.step_valid,
            outcomes,
            outcomes,
            config=g["sv_grpo"],
            state=self.state,
            extra_rewards={"diversity": div.tolist()},
            epsilon=g["advantage_epsilon"],
            filter_constant_success=g["filter_constant_success"],
            success_gate=self.cfg["success_gate"],
            aggregation=self.cfg["aggregation"],
        )
        self.batches += 1
        report = {
            "attempt": self.batches,
            "step": self.updates,
            "query_ids": keys,
            "outcomes": outcomes,
            "updated": False,
            "valid_groups": int(adv["group_valid"].sum()),
            "rewards": adv["sv_report"],
            "optimization": [],
        }
        if report["valid_groups"] == 0:
            return report
        with torch.no_grad():
            ref = recompute_steps(self.ref, batch, rollout)
        for i in range(g["updates_per_rollout"]):
            self.opt.zero_grad(set_to_none=True)
            scores = recompute_steps(self.policy, batch, rollout)
            if i == 0:
                require(
                    torch.allclose(
                        scores.log_probs, rollout.old_log_probs, atol=2e-4, rtol=2e-4
                    ),
                    "Rollout probabilities differ",
                )
            metrics = grpo_loss(
                scores.log_probs,
                rollout.old_log_probs,
                rollout.step_valid,
                adv["advantages"].to(self.device),
                adv["group_valid"].to(self.device),
                clip_epsilon=g["clip_epsilon"],
                clip_upper=g["clip_upper"],
                kl_coef=g["kl_coef"],
                entropy_coef=0,
                new_distribution_log_probs=scores.distribution_log_probs,
                ref_distribution_log_probs=ref.distribution_log_probs,
                legal_masks=scores.legal_masks,
            )
            require(torch.isfinite(metrics["loss"]), "Non-finite loss")
            metrics["loss"].backward()
            require(
                all(
                    torch.isfinite(x.grad).all()
                    for x in self.policy.parameters()
                    if x.grad is not None
                ),
                "Non-finite gradient",
            )
            self.opt.step()
            report["optimization"].append(
                {k: float(v.detach()) for k, v in metrics.items()}
            )
        self.updates += 1
        self.state = adv["next_state"]
        report.update(step=self.updates, updated=True)
        return report

    def save(self, path, run, random_state, agent_state):
        payload = {
            "model": self.policy.model_config,
            "contract": run,
            "policy": self.policy.state_dict(),
            "reference": self.ref.state_dict(),
            "optimizer": self.opt.state_dict(),
            "state": self.state,
            "generator": self.generator.get_state(),
            "updates": self.updates,
            "batches": self.batches,
            "random_state": random_state,
            "agent_state": agent_state,
        }
        with path.open("xb") as handle:
            torch.save(payload, handle)

    def restore(self, payload):
        require(payload["model"] == self.policy.model_config, "Model dimensions differ")
        require(
            self.cfg == payload["contract"]["configuration"]["selector"],
            "Settings differ",
        )
        validate_sv_state(payload["state"], self.g["sv_grpo"])
        self.policy.load_state_dict(payload["policy"])
        self.ref.load_state_dict(payload["reference"])
        self.opt.load_state_dict(payload["optimizer"])
        self.state = payload["state"]
        self.updates = payload["updates"]
        self.batches = payload["batches"]
        self.generator.set_state(payload["generator"])
        require(
            self.state["statistics_updates"] == self.updates
            and self.updates <= self.batches,
            "Inconsistent counters",
        )


def ordered(policy, index, ids, cfg, device, shuffle=None):
    policy.eval()
    n = cfg["batch_size"]
    for start in range(0, len(ids), n):
        keys = ids[start : start + n]
        batch, mapping = index.fetch(keys, device)
        positions = policy.greedy(*batch, k=cfg["grpo"]["max_items"]).tolist()
        for q, neighbors, order in zip(keys, mapping, positions, strict=True):
            selected = [neighbors[j] for j in order]
            if shuffle is not None:
                shuffle.shuffle(selected)
            yield q, selected

import csv
import json
import platform
import random
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from audit_runs import EVENT, write_reports
from score_runs import REQUIRED

from .agent import Agent
from .config import resolve
from .data import (
    Retrieval,
    embeddings,
    records,
    require,
    save,
    token,
    write_line,
    write_manifest,
)
from .policy import Pointer
from .training import Trainer, ordered


def now():
    return datetime.now(UTC).isoformat()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def path_for(root, name):
    require(
        token(name) and Path(name).name == name and name.endswith(".pt"),
        "Invalid checkpoint",
    )
    return root / name


def initialize(opt):
    import faiss

    require(0 <= opt.seed < 2**63 and 0 < opt.port < 65536, "Invalid seed or port")
    require(
        all(
            token(v)
            for v in [
                opt.run,
                opt.model,
                opt.revision,
                opt.scope,
                opt.embedder,
                opt.learning_source,
            ]
        ),
        "Provide actual run identifiers and source versions",
    )
    random.seed(opt.seed)
    torch.manual_seed(opt.seed)
    np.random.seed(opt.seed % (2**32))
    folder = opt.out
    data = records(opt.records)
    features = embeddings(opt.features, data)
    fit_ids = [i for i, r in data.items() if r["split"] != "test"]
    require(fit_ids, "Missing learning inputs")
    cfg = resolve(opt.config, opt.variant)
    experiment = {
        "configuration": cfg,
        "dataset": opt.dataset,
        "revision": opt.revision,
        "scope": opt.scope,
        "model": opt.model,
        "embedder": opt.embedder,
        "learning_source": opt.learning_source,
        "adapter": opt.adapter,
        "device": opt.device,
        "seed": opt.seed,
        "run": opt.run,
    }
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / "run.json", experiment)
    save(
        folder / "environment.json",
        {
            "start": now(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "faiss": faiss.__version__,
            "mode": opt.mode,
            "inputs": [p.name for p in opt.records],
            "features": [p.name for p in opt.features],
        },
    )
    return experiment, data, features, fit_ids


def snapshot(root, keys, data, features, mode):
    rows = root / "learning_inputs.jsonl"
    matrix = root / "learning_embeddings.npy"
    if mode == "write":
        with rows.open("x", encoding="utf-8") as f:
            for k in keys:
                write_line(f, data[k])
        with matrix.open("xb") as f:
            np.save(
                f, torch.stack([features[k] for k in keys]).numpy(), allow_pickle=False
            )
    else:
        with rows.open(encoding="utf-8") as f:
            for k, line in zip(keys, f, strict=True):
                require(data[k] == json.loads(line), "Learning inputs or order changed")
        actual = np.load(matrix, allow_pickle=False, mmap_mode="r")
        require(
            len(actual) == len(keys)
            and all(
                np.array_equal(actual[j], features[k].numpy())
                for j, k in enumerate(keys)
            ),
            "Learning embeddings changed",
        )


def train(opt):
    run, data, features, fit_ids = initialize(opt)
    cfg = run["configuration"]["selector"]
    folder = opt.out
    learning = {i: data[i] for i in fit_ids}
    train_ids = [i for i in fit_ids if data[i]["split"] == "train"]
    validation = [i for i in fit_ids if data[i]["split"] == "validation"]
    require(
        len(train_ids) >= cfg["batch_size"] and validation,
        "Insufficient training or validation data",
    )
    index = Retrieval(learning, features, cfg)
    trainer = Trainer(cfg, index.h.size(1), opt.device, opt.seed)
    rng = random.Random(opt.seed)
    best = None
    with (
        (folder / "feedback.jsonl").open("x", encoding="utf-8") as responses,
        (folder / "history.jsonl").open("x", encoding="utf-8") as log,
    ):
        agent = Agent(opt, run["configuration"], learning, responses)
        if opt.resume:
            source = opt.resume.parent
            snapshot(source, fit_ids, data, features, "read")
            state = torch.load(opt.resume, map_location="cpu", weights_only=True)
            require(state["contract"] == run, "Resume the same run and configuration")
            trainer.restore(state)
            require(trainer.updates < cfg["updates"], "Run already complete")
            rng.setstate(state["random_state"])
            agent.rng.setstate(state["agent_state"])
            best = read(opt.resume.with_suffix(".best.json"))
            old = path_for(source, best["checkpoint"])
            require(
                old.is_file() and best["step"] <= trainer.updates,
                "Missing earlier checkpoint",
            )
            shutil.copyfile(old, folder / old.name)
            save(
                folder / "parent.json",
                {"checkpoint": str(opt.resume), "start_step": trainer.updates},
            )
        snapshot(folder, fit_ids, data, features, "write")
        write_manifest(folder / "manifest.csv", learning)
        while trainer.updates < cfg["updates"]:
            require(
                trainer.batches < opt.max_batches,
                "Attempt limit reached. Inspect binary outcomes for constant groups.",
            )
            selected = rng.sample(train_ids, cfg["batch_size"])
            inputs, neighbors = index.fetch(selected, opt.device)
            row = trainer.fit_batch(selected, inputs, neighbors, agent)
            write_line(log, row)
            if not row["updated"]:
                continue
            step = trainer.updates
            if step % cfg["checkpoint_interval"] and step < cfg["updates"]:
                continue
            ck = folder / f"step_{step:05d}.pt"
            values = []
            for q, memories in ordered(
                trainer.policy, index, validation, cfg, opt.device
            ):
                result = agent("validation", q, memories, 0)
                values.append(
                    {"sample_id": q, "ordered_bank_ids": memories, "success": result}
                )
            mean = sum(d["success"] for d in values) / len(values)
            save(
                ck.with_suffix(".validation.json"),
                {"step": step, "mean": mean, "items": values},
            )
            if best is None or mean > best["validation_mean"]:
                best = {"step": step, "checkpoint": ck.name, "validation_mean": mean}
            trainer.save(ck, run, rng.getstate(), agent.rng.getstate())
            save(ck.with_suffix(".best.json"), best)
    save(folder / "best.json", best)
    save(
        folder / "completed.json",
        {"finished": now(), "updates": trainer.updates, "attempts": trainer.batches},
    )
    return best


def evaluate(opt):
    run, data, features, keys = initialize(opt)
    folder = opt.out
    cfg = run["configuration"]["selector"]
    profile = run["configuration"]["benchmarks"][opt.dataset]
    queries = [i for i, r in data.items() if r["split"] == "test"]
    require(queries, "No test set")
    snapshot(opt.fit, keys, data, features, "read")
    best = read(opt.fit / "best.json")
    source = path_for(opt.fit, best["checkpoint"])
    state = torch.load(source, map_location="cpu", weights_only=True)
    saved = state["contract"]
    require(
        saved == read(opt.fit / "run.json") and state["updates"] == best["step"],
        "Selected checkpoint does not match training run",
    )
    for k in (
        "model",
        "embedder",
        "learning_source",
        "dataset",
        "revision",
        "scope",
        "adapter",
    ):
        require(run[k] == saved[k], f"{k} differs from fit")
    fitted = saved["configuration"]
    if opt.variant == "shuffled_order" and fitted["variant"] == "full":
        require(
            run["configuration"]
            == {
                **fitted,
                "variant": "shuffled_order",
                "selector": {**fitted["selector"], "shuffle_order": True},
            },
            "Only memory order may change",
        )
    else:
        require(fitted == run["configuration"], "Evaluation settings differ from fit")
    model = Pointer(**state["model"])
    model.load_state_dict(state["policy"])
    model.to(opt.device).eval()
    index = Retrieval(data, features, cfg)
    write_manifest(folder / "manifest.csv", data)
    with (folder / "evaluation_inputs.jsonl").open("x", encoding="utf-8") as f:
        for q in sorted(queries):
            write_line(f, data[q])
    save(
        folder / "selection.json",
        {
            "checkpoint": source.name,
            "step": state["updates"],
            "training_seed": saved["seed"],
            "training_run": saved["run"],
        },
    )
    rng = random.Random(opt.seed) if cfg["shuffle_order"] else None
    draws = profile["draws"]
    metric = profile["metric"]
    with (
        (folder / "responses.jsonl").open("x", encoding="utf-8") as log,
        (folder / "items.csv").open("x", encoding="utf-8", newline="") as items,
        (folder / "draws.csv").open("x", encoding="utf-8", newline="") as events,
        (folder / "ordered.jsonl").open("x", encoding="utf-8") as order,
    ):
        agent = Agent(
            opt,
            run["configuration"],
            {i: r for i, r in data.items() if r["split"] in ("bank", "test")},
            log,
        )
        results = csv.DictWriter(items, fieldnames=REQUIRED)
        results.writeheader()
        details = csv.writer(events)
        details.writerow(EVENT)
        for q, memories in ordered(model, index, queries, cfg, opt.device, shuffle=rng):
            write_line(order, {"sample_id": q, "ordered_bank_ids": memories})
            total = 0
            for j in range(draws):
                value = agent("test", q, memories, j)
                details.writerow((opt.run, q, j, value))
                events.flush()
                total += value
            results.writerow(
                {
                    "dataset": opt.dataset,
                    "revision": opt.revision,
                    "scope": opt.scope,
                    "method": "AdaMem",
                    "backbone": opt.model,
                    "metric": metric,
                    "setting_id": opt.variant,
                    "run_id": opt.run,
                    "sample_id": q,
                    "numerator": total,
                    "denominator": 100 if metric == "SARI" else draws,
                }
            )
            items.flush()
    report = write_reports([folder], folder / "report", 1)
    report.update(finished=now(), test_items=len(queries))
    save(folder / "completed.json", report)
    return report


def combine(opt):
    require(
        all((folder / "completed.json").is_file() for folder in opt.evaluations),
        "Unfinished evaluation",
    )
    return write_reports(
        opt.evaluations, opt.out, opt.expected_runs, opt.require_distinct_fits
    )

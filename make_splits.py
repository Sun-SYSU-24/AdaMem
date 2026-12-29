import argparse
import csv
import random
from pathlib import Path

RATIO = ("ALFWorld", "BREAK", "ZebraLogic")
POOLS = ("Mixture-of-Thoughts", "OpenCodeReasoning")
EVAL = ("AIME-24", "AIME-25", "MMLU-Pro", "LiveCodeBench")
TARGET = ("bank", "train", "validation", "test")


def partition(dataset, rows, seed, external=(), holdout=None):
    rng = random.Random(seed)
    valid = {"eligible", "test"}
    if dataset == "ALFWorld":
        valid = {"eligible", "valid_seen", "valid_unseen"}
    elif dataset in POOLS:
        valid = {"eligible"}
    elif dataset in EVAL:
        valid = {"test"}
    if dataset not in RATIO + POOLS + EVAL or {t for _, _, t in rows} - valid:
        raise ValueError("Unexpected dataset or role")
    test = [r for r in rows if r[2] != "eligible"]
    if dataset == "ALFWorld" and {r[2] for r in test} != {"valid_seen", "valid_unseen"}:
        raise ValueError("Supply both official ALFWorld validation sets")
    if len({r[1] for r in test}) != len(test):
        raise ValueError(
            "Repeated test content. Resolve ambiguous keys before making a split."
        )
    if holdout is not None and (dataset != "ZebraLogic" or test or holdout <= 0):
        raise ValueError("holdout is only for ZebraLogic without an existing test set")
    if dataset not in POOLS and not test and not holdout:
        raise ValueError("An independent evaluation set is required")
    seen = {r[1] for r in test} | set(external)
    available, removed = [], []
    for row in sorted(rows):
        if row[2] != "eligible":
            continue
        if row[1] in seen:
            removed.append(row)
        else:
            seen.add(row[1])
            available.append(row)
    rng.shuffle(available)
    if holdout:
        if holdout >= len(available):
            raise ValueError("Holdout leaves no training pool")
        test, available = available[:holdout], available[holdout:]
    if dataset in POOLS:
        if len(available) < 10000:
            raise ValueError("Need 10,000 distinct eligible records after exclusions")
        left, middle, right = 5000, 9750, 10000
    elif dataset in RATIO:
        n = len(available)
        a = [n * x // 100 for x in (20, 75, 5)]
        residuals = [n * x % 100 for x in (20, 75, 5)]
        for j in sorted(range(3), key=lambda x: -residuals[x])[: n - sum(a)]:
            a[j] += 1
        if min(a) == 0:
            raise ValueError("Not enough records for a nonempty three-way split")
        left, middle, right = a[0], a[0] + a[1], n
    else:
        left = middle = right = 0
    out = {
        "bank": available[:left],
        "train": available[left:middle],
        "validation": available[middle:right],
        "test": test,
        "unused": available[right:],
        "excluded": removed,
    }
    active = [row for s in TARGET for row in out[s]]
    if len({r[0] for r in active}) != len(active) or len({r[1] for r in active}) != len(
        active
    ):
        raise ValueError("Repeated test or fitting keys")
    if sum(map(len, out.values())) != len(rows):
        raise ValueError("Split accounting failed")
    return out


def create(opt):
    from adamem.data import dump, key, load_rows, require, save, token

    require(
        token(opt.revision) and token(opt.scope),
        "Provide actual dataset revision and scope",
    )
    items = {}
    rows = []
    for row in load_rows([opt.source]):
        i = row["sample_id"]
        require(
            i not in items and "source_role" in row and "split" not in row,
            "Use unique unassigned records",
        )
        items[i] = row
        rows.append((i, key(row), row["source_role"]))
    require(rows, "Empty source")
    excluded = {key(r) for r in load_rows(opt.exclude)}
    split = partition(opt.dataset, rows, opt.seed, excluded, opt.holdout)
    opt.out.mkdir(parents=True, exist_ok=False)
    with (
        (opt.out / "assignments.csv").open("x", encoding="utf-8", newline="") as c,
        (opt.out / "records.jsonl").open("x", encoding="utf-8") as f,
    ):
        writer = csv.writer(c)
        writer.writerow(("sample_id", "source_role", "split"))
        for role, part in split.items():
            for i, _, old in part:
                writer.writerow((i, old, role))
                if role in TARGET:
                    f.write(dump({**items[i], "split": role}) + "\n")
    save(
        opt.out / "split.json",
        {
            "dataset": opt.dataset,
            "revision": opt.revision,
            "scope": opt.scope,
            "seed": opt.seed,
            "holdout": opt.holdout,
            "source": opt.source.name,
            "exclusions": [p.name for p in opt.exclude],
            "counts": {k: len(v) for k, v in split.items()},
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dataset", required=True, choices=RATIO + POOLS + EVAL)
    p.add_argument("--revision", required=True)
    p.add_argument("--scope", required=True)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--exclude", type=Path, action="append", default=[])
    p.add_argument("--holdout", type=int)
    create(p.parse_args())

import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path

from adamem.data import require, save
from score_runs import CONDITIONS, METRICS, REQUIRED, aggregate, read_csv

EVENT = ("run_id", "sample_id", "draw_index", "verdict")


def read(path, keys):
    rows = read_csv(path)
    require(
        rows
        and all(
            set(r) == set(keys) and all(v and v.strip() == v for v in r.values())
            for r in rows
        ),
        f"Malformed input {path}",
    )
    return rows


def check_draws(path, rows):
    run = rows[0]["run_id"]
    metric = rows[0]["metric"]
    n = 64 if metric == "avg@64" else 1
    data = {r["sample_id"]: {} for r in rows}
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        require(tuple(reader.fieldnames or []) == EVENT, "Wrong draw columns")
        for r in reader:
            key = r["sample_id"]
            idx = int(r["draw_index"])
            require(
                run == r["run_id"]
                and key in data
                and 0 <= idx < n
                and idx not in data[key],
                "Unknown or repeated draw",
            )
            value = Decimal(r["verdict"])
            require(
                value.is_finite()
                and (0 <= value <= 100 if metric == "SARI" else value in (0, 1)),
                "Invalid verdict",
            )
            data[key][idx] = value
    for r in rows:
        vals = data[r["sample_id"]]
        require(
            len(vals) == n and sum(vals.values()) == Decimal(r["numerator"]),
            "Incomplete or inconsistent draws",
        )


def combine(folders, expected, distinct=False):
    require(len(folders) == expected >= 1, "One complete directory per run is required")
    records = []
    conditions = []
    training = {}
    seeds = set()
    test_ids = None
    first = folders[0] / "evaluation_inputs.jsonl"
    for folder in folders:

        def load(name, folder=folder):
            return json.loads((folder / name).read_text(encoding="utf-8"))

        run = load("run.json")
        rid = run.pop("run")
        seed = run.pop("seed")
        require(
            seed not in seeds and rid not in training,
            "Repeated run ID or evaluation seed",
        )
        seeds.add(seed)
        training[rid] = load("selection.json")
        run.pop("device")
        conditions.append(run)
        require(run == conditions[0], "Evaluation settings differ")
        with (
            first.open(encoding="utf-8") as f,
            (folder / "evaluation_inputs.jsonl").open(encoding="utf-8") as g,
        ):
            require(
                all(json.loads(a) == json.loads(b) for a, b in zip(f, g, strict=True)),
                "Evaluation inputs differ",
            )
        rows = read(folder / "items.csv", REQUIRED)
        manifest = read(folder / "manifest.csv", ["sample_id", "split"])
        ids = {r["sample_id"] for r in manifest if r["split"] == "test"}
        require(
            len({r["sample_id"] for r in manifest}) == len(manifest) and ids,
            "Invalid manifest",
        )
        if test_ids is None:
            test_ids = ids
        require(ids == test_ids and len(rows) == len(ids), "Item coverage differs")
        condition = (
            run["dataset"],
            run["revision"],
            run["scope"],
            "AdaMem",
            run["model"],
            METRICS[run["dataset"]],
            run["configuration"]["variant"],
        )
        require(
            all(
                r["run_id"] == rid and tuple(r[k] for k in CONDITIONS) == condition
                for r in rows
            ),
            "Condition mismatch",
        )
        check_draws(folder / "draws.csv", rows)
        records.extend(rows)
    if distinct:
        require(
            len({t["training_seed"] for t in training.values()})
            == expected
            == len({t["training_run"] for t in training.values()}),
            "Distinct recorded fits required",
        )
    return aggregate(records, expected, test_ids), training, conditions[0]


def write_reports(folders, out, expected, distinct=False):
    (runs, means), training, settings = combine(folders, expected, distinct)
    out.mkdir(parents=True, exist_ok=False)
    for name, columns, rows in [
        ("runs.csv", ("run_id", "items", "score_pct"), runs),
        ("summary.csv", ("runs", "items_per_run", "mean_pct", "sample_sd_pp"), means),
    ]:
        with (out / name).open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(CONDITIONS + columns)
            writer.writerows(rows)
    save(out / "training_runs.json", training)
    save(out / "settings.json", settings)
    return {"runs": expected, "metric": means[0][5], "percentage": means[0][-2]}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("evaluations", nargs="+", type=Path)
    p.add_argument("--expected-runs", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--require-distinct-fits", action="store_true")
    args = p.parse_args()
    print(
        write_reports(
            args.evaluations, args.out, args.expected_runs, args.require_distinct_fits
        )
    )

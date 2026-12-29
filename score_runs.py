import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

CONDITIONS = (
    "dataset",
    "revision",
    "scope",
    "method",
    "backbone",
    "metric",
    "setting_id",
)
REQUIRED = CONDITIONS + ("run_id", "sample_id", "numerator", "denominator")
METRICS = {
    "ALFWorld": "SR",
    "BREAK": "SARI",
    "ZebraLogic": "avg@64",
    "AIME-24": "avg@64",
    "AIME-25": "avg@64",
    "MMLU-Pro": "avg@64",
    "LiveCodeBench": "pass@1",
}


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def aggregate(records, expected_runs=None, expected_ids=None):
    data = defaultdict(dict)
    for line, row in enumerate(records, 2):
        if any(not (row.get(k) or "").strip() for k in REQUIRED):
            raise ValueError(f"Missing fields at line {line}")
        name = tuple(row[k].strip() for k in CONDITIONS)
        dataset, _revision, _scope, _method, _backbone, metric, _setting = name
        if METRICS.get(dataset) != metric:
            raise ValueError(f"Check dataset and metric on line {line}")
        run = row["run_id"].strip()
        sample = row["sample_id"].strip()
        pair = name + (run,)
        if sample in data[pair]:
            raise ValueError(f"Repeated item for the same run on line {line}")
        num, den = float(row["numerator"]), float(row["denominator"])
        if (
            not math.isfinite(num)
            or not math.isfinite(den)
            or not 0 <= num <= den
            or den <= 0
        ):
            raise ValueError(f"Invalid count or score on line {line}")
        if metric == "avg@64":
            ok = den == 64 and num.is_integer()
        elif metric == "SARI":
            ok = den == 100
        else:
            ok = den == 1 and num in (0.0, 1.0)
        if not ok:
            raise ValueError(f"Wrong units for {metric} on line {line}")
        data[pair][sample] = num / den
    if not data:
        raise ValueError("No observations")
    sets, pooled, by_run = {}, defaultdict(list), []
    for key, vals in sorted(data.items()):
        cond = key[:-1]
        family = key[:3]
        if set(vals) != sets.setdefault(family, set(vals)) or (
            expected_ids is not None and set(vals) != expected_ids
        ):
            raise ValueError(f"Item coverage differs for {key}")
        score = 100 * statistics.fmean(vals.values())
        by_run.append([*key, len(vals), score])
        pooled[cond].append(score)
    summary = []
    for cond, scores in sorted(pooled.items()):
        if expected_runs is not None and len(scores) != expected_runs:
            raise ValueError(
                f"Received {len(scores)} of {expected_runs} runs for {cond}"
            )
        sd = statistics.stdev(scores) if len(scores) > 1 else ""
        summary.append(
            [*cond, len(scores), len(sets[cond[:3]]), statistics.fmean(scores), sd]
        )
    return by_run, summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--expected-runs", type=int)
    p.add_argument(
        "--manifest", type=Path, help="One dataset's test.csv with a sample_id column"
    )
    a = p.parse_args()
    ids = None
    if a.manifest:
        rows = [r for r in read_csv(a.manifest) if r.get("split", "test") == "test"]
        ids = {row["sample_id"].strip() for row in rows}
        if not ids or "" in ids or len(ids) != len(rows):
            raise ValueError("Invalid evaluation manifest")
    by_run, means = aggregate(read_csv(a.input), a.expected_runs, ids)
    a.output.mkdir(parents=True, exist_ok=False)
    for fn, head, rows in [
        ("runs.csv", ("run_id", "items", "score_pct"), by_run),
        ("summary.csv", ("runs", "items_per_run", "mean_pct", "sample_sd_pp"), means),
    ]:
        with (a.output / fn).open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(CONDITIONS + head)
            w.writerows(rows)
    print(f"Read {len(by_run)} run groups and wrote {len(means)} summaries.")


if __name__ == "__main__":
    main()

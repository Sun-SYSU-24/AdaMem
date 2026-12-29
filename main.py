import argparse
from pathlib import Path

from adamem.config import resolve
from adamem.data import dump
from adamem.experiment import combine, evaluate, train
from score_runs import METRICS


def parser():
    cli = argparse.ArgumentParser(prog="main.py")
    modes = cli.add_subparsers(dest="mode", required=True)
    check = modes.add_parser("check")
    fit = modes.add_parser("train")
    fit.add_argument("--max-batches", default=20000, type=int)
    fit.add_argument("--resume", type=Path)
    test = modes.add_parser("evaluate")
    test.add_argument("--fit", type=Path, required=True)
    for cmd in (fit, test, check):
        cmd.add_argument(
            "--config",
            type=Path,
            default=Path(__file__).resolve().with_name("AdaMem_Config.json"),
        )
        cmd.add_argument("--variant", default="full")
    for cmd in (fit, test):
        cmd.add_argument("--records", nargs="+", type=Path, required=True)
        cmd.add_argument("--features", nargs="+", type=Path, required=True)
        cmd.add_argument("--dataset", choices=sorted(METRICS), required=True)
        cmd.add_argument("--seed", type=int, required=True)
        cmd.add_argument("--port", type=int, default=8000)
        cmd.add_argument("--adapter")
        cmd.add_argument("--device", default="cpu")
        for k in ("revision", "scope", "model", "embedder", "learning-source", "run"):
            cmd.add_argument("--" + k, required=True)
    merge = modes.add_parser("report")
    merge.add_argument("evaluations", nargs="+", type=Path)
    merge.add_argument("--require-distinct-fits", action="store_true")
    merge.add_argument("--expected-runs", type=int, required=True)
    for cmd in (fit, test, merge):
        cmd.add_argument("--out", type=Path, required=True)
    return cli


def run(args=None):
    opt = parser().parse_args(args)
    if opt.mode == "check":
        return resolve(opt.config, opt.variant)
    return {"train": train, "evaluate": evaluate, "report": combine}[opt.mode](opt)


if __name__ == "__main__":
    print(dump(run()))

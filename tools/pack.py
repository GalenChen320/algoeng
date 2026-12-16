"""Maintainer utility. Stage dataset files locally without uploading anything."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from algoeng.bundles import export_results, export_tasks  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="kind", required=True)
    results = sub.add_parser("results")
    results.add_argument("--data", type=Path, required=True)
    tasks = sub.add_parser("tasks")
    for arg in ("tasks", "smoke", "catalog", "papers"):
        tasks.add_argument("--" + arg, type=Path, required=True)
    tasks.add_argument("-j", "--jobs", type=int, default=2)
    for cmd in (tasks, results):
        cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.kind == "tasks":
        export_tasks(args.tasks, args.smoke, args.catalog, args.out, args.papers, args.jobs)
    else:
        export_results(args.data, args.out)


if __name__ == "__main__":
    main()

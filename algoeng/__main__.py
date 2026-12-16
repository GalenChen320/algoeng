"""Prepare AlgoEng tasks or reproduce the paper from an external dataset."""

import argparse
import csv
import subprocess
import sys
from pathlib import Path
from zipfile import BadZipFile

from .analysis import reproduce
from .bundles import SMOKE
from .dataset import WORK, Dataset, audit, prepare


def parser():
    root = argparse.ArgumentParser(prog="python -m algoeng", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("list", "Read the external task catalog"),
        ("prepare", "Unpack and verify individual tasks"),
        ("verify", "Check a local task tree against the release"),
        ("reproduce", "Recompute the manuscript tables and figure inputs"),
    ]:
        cmd = commands.add_parser(name, help=help_text, description=help_text)
        source = cmd.add_mutually_exclusive_group(required=True)
        source.add_argument(
            "--source", type=Path, help="Local dataset root containing manifest.json"
        )
        source.add_argument("--repo-id", help="Hugging Face dataset ID (owner/name)")
        cmd.add_argument("--revision", help="Full commit SHA for --repo-id")
        if name in ("prepare", "verify"):
            cmd.add_argument("tasks", nargs="*", help="One or more task IDs")
            cmd.add_argument(
                "--all",
                action="store_true",
                help="All 51 benchmark tasks, excluding the smoke task",
            )
            cmd.add_argument("--tasks-dir", type=Path, default=WORK / "tasks")
        if name == "prepare":
            group = cmd.add_mutually_exclusive_group()
            group.add_argument(
                "--papers-dir", type=Path, help="Local PDF directory with <task_id>.pdf files"
            )
            group.add_argument(
                "--without-papers", action="store_true", help="Inspect task sources only"
            )
        elif name == "reproduce":
            cmd.add_argument("--out", type=Path, default=WORK / "analysis")
            cmd.add_argument(
                "--check-sources",
                type=Path,
                help="Also validate cited files from all unpacked tasks",
            )
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    kind = "results" if args.command == "reproduce" else "tasks"
    try:
        ds = Dataset(kind, source=args.source, repo_id=args.repo_id, revision=args.revision)
        if args.command == "reproduce":
            reproduce(ds, args.out.absolute(), tasks=args.check_sources)
        elif args.command == "list":
            with ds.get("tasks.csv").open(encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    name = row["task_id"]
                    size = ds.index["files"][f"archives/{name}.zip"]["bytes"] / 2**20
                    print(f"{name:<16} {row['language']:<7} {size:7.1f} MiB   {row['paper']}")
        else:
            if args.all == bool(args.tasks):
                raise ValueError("Provide task IDs or --all")
            names = [t for t in ds.index["tasks"] if t != SMOKE] if args.all else args.tasks
            if args.command == "prepare":
                prepare(
                    ds, names, args.tasks_dir, args.papers_dir, without_papers=args.without_papers
                )
            else:
                audit(ds, names, args.tasks_dir)
    except (
        ValueError,
        OSError,
        KeyError,
        RuntimeError,
        BadZipFile,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"algoeng: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Prebuild the Docker image of every task before a measurement run.

A `docker build` runs inside dockerd/BuildKit and is not confined by any container cpuset, so a
build started in the middle of a job would steal CPU from sandboxes that are being timed on their
pinned cores. PinnedDockerEnvironment therefore only uses images built here, tagged
algoeng/<task>:<Harbor content hash of environment/>; a changed environment/ gets a new tag.

usage: python harness/prebuild.py [--tasks-dir DIR] [-j N] [--force] [task ...]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from algoeng_harness.images import image_exists, image_tag  # noqa: E402


def build(task_dir: Path, log_dir: Path, force: bool) -> tuple[str, str, float, str]:
    env_dir = task_dir / "environment"
    tag = image_tag(env_dir)
    if not force and image_exists(tag):
        return task_dir.name, "cached", 0.0, tag
    log = log_dir / f"{task_dir.name}.log"
    t0 = time.monotonic()
    with log.open("w") as f:
        rc = subprocess.run(
            ["docker", "build", "--progress=plain", "-t", tag, str(env_dir)],
            stdout=f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        ).returncode
    return (
        task_dir.name,
        "built" if rc == 0 else f"FAILED (rc={rc}, see {log})",
        time.monotonic() - t0,
        tag,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="*", help="task names (default: all under --tasks-dir)")
    ap.add_argument("--tasks-dir", type=Path, default=HERE.parent / ".algoeng/tasks")
    ap.add_argument("-j", "--jobs", type=int, default=4, help="parallel builds (default 4)")
    ap.add_argument("--force", action="store_true", help="rebuild even if the tag exists")
    ap.add_argument("--log-dir", type=Path, default=HERE.parent / ".algoeng/prebuild-logs")
    args = ap.parse_args()

    if not args.tasks_dir.is_dir() or not 1 <= args.jobs <= 50:
        ap.error("Choose an existing prepared task directory and 1 to 50 build workers")
    all_tasks = sorted(
        p
        for p in args.tasks_dir.iterdir()
        if (p / "task.toml").is_file() and (p / "environment" / "Dockerfile").is_file()
    )
    if args.tasks:
        by_name = {p.name: p for p in all_tasks}
        missing = [t for t in args.tasks if t not in by_name]
        if missing:
            print(f"unknown tasks: {', '.join(missing)}", file=sys.stderr)
            return 2
        all_tasks = [by_name[t] for t in args.tasks]
    if not all_tasks:
        ap.error("No prepared tasks. Run python -m algoeng prepare first")
    for task in all_tasks:
        if (
            "COPY paper.pdf" in (task / "environment/Dockerfile").read_text()
            and not (task / "environment/paper.pdf").is_file()
        ):
            ap.error(f"Missing source paper in {task}. Prepare with --papers-dir.")
    args.log_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"{len(all_tasks)} tasks, {args.jobs} parallel builds, logs in {args.log_dir}", flush=True
    )
    failed = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(build, t, args.log_dir, args.force) for t in all_tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            name, status, sec, tag = fut.result()
            failed += status.startswith("FAILED")
            print(
                f"[{i:2d}/{len(all_tasks)}] {name:16s} {status:8s} {sec:7.0f}s  {tag}", flush=True
            )
    print(f"done: {len(all_tasks) - failed} ok, {failed} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

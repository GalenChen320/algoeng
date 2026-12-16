"""Compute paper metrics on a balanced set of new, single-model Harbor jobs."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

from analyze import load_trial


def observations(directory, tasks):
    # A deferred evaluation has a batch file even if a trial never started.
    batch = directory / "evaluation.json"
    if batch.is_file():
        report = json.loads(batch.read_text())
        if not report.get("finished_at") or not report["results"]:
            raise ValueError(f"Incomplete evaluation batch {directory}")
        for r in report["results"]:
            if r["state"] != "completed":
                raise ValueError(f"Unscored submission in {directory}")
            if Path(r["trial"]).name != r["trial"] or r["trial"] in {"", ".", ".."}:
                raise ValueError("Invalid evaluation trial path")
            path = directory / r["trial"] / "verifier/reward.json"
            reward = json.loads(path.read_text())
            if r["reward"] != reward["reward"] or r["correct"] != reward["correct"]:
                raise ValueError(f"Conflicting reward for {path}")
            yield (
                r["task"].split("/")[-1],
                r["submission_id"],
                reward["reward"],
                reward.get("speedup", {}),
                reward["correct"],
            )
    else:
        summary = directory / "result.json"
        if not summary.is_file() or not json.loads(summary.read_text()).get("finished_at"):
            raise ValueError(f"Incomplete Harbor job {directory}")
        trials = sorted(p for p in directory.iterdir() if p.is_dir() and "__" in p.name)
        if not trials:
            raise ValueError(f"Missing trials in {directory}")
        for trial in trials:
            row = load_trial(trial, tasks)
            if (
                not row
                or row["error"]
                or row["reward"] is None
                or row.get("evaluation_state") in {"pending", "running", "infrastructure_failed"}
                or "verifier bug" in (row.get("failure_detail") or "")
            ):
                raise ValueError(f"Unscored trial or infrastructure failure in {trial}")
            yield (
                row["task"],
                row.get("submission_id") or str(trial.resolve()),
                row["reward"],
                row["speedup"],
                not row.get("incorrect"),
            )


def summarize(rows, cases, attempts=3):
    scores = defaultdict(list)
    seen = set()
    for task, identity, value, speedups, passed in rows:
        if task not in cases or not identity or identity in seen:
            raise ValueError(f"Unexpected task or duplicate submission for {task}")
        seen.add(identity)
        if (
            passed not in (0, 1)
            or not math.isfinite(value)
            or value < 0
            or (value > 0) != bool(passed)
        ):
            raise ValueError(f"Invalid reward for {task}")
        if passed:
            if set(speedups) != cases[task] or not all(
                math.isfinite(x) and x > 0 for x in speedups.values()
            ):
                raise ValueError(f"Incomplete or invalid per-input speedups for {task}")
            if not math.isclose(value, geometric_mean(speedups.values()), rel_tol=1e-8):
                raise ValueError(f"Geometric mean mismatch for {task}")
        scores[task].append((value, min(speedups.values()) if passed else 0.0))

    if not cases or attempts < 1 or any(len(scores[t]) != attempts for t in cases):
        raise ValueError(f"Expected exactly {attempts} attempts for each of {len(cases)} tasks")
    flat = [v for runs in scores.values() for v, _ in runs]
    metrics = dict(
        tasks=len(cases),
        attempts_per_task=attempts,
        passed=sum(x > 0 for x in flat),
        score=geometric_mean(max(1.0, x) for x in flat),
    )
    if attempts == 3:
        for index, key in enumerate(("task_geometric_mean", "every_input")):
            medians = [median(row[index] for row in runs) for runs in scores.values()]
            metrics[key] = {
                "above_1.05": sum(x > 1.05 for x in medians),
                "at_least_2": sum(x >= 2 for x in medians),
                "at_least_10": sum(x >= 10 for x in medians),
            }
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "jobs",
        type=Path,
        nargs="+",
        help="Immediate jobs or deferred evaluation batches for one model",
    )
    parser.add_argument(
        "--tasks-dir", type=Path, default=Path(__file__).resolve().parents[1] / ".algoeng/tasks"
    )
    parser.add_argument(
        "--task", action="append", help="Restrict expected coverage to these task IDs"
    )
    parser.add_argument("--attempts", type=int, default=3)
    args = parser.parse_args()
    if not args.tasks_dir.is_dir():
        parser.error("Prepare the requested tasks before scoring")
    names = args.task or [
        d.name
        for d in args.tasks_dir.iterdir()
        if (d / "task.toml").is_file() and d.name != "smoke_001"
    ]
    if not args.task and len(names) != 51:
        parser.error("The full benchmark needs all 51 tasks. Use --task for a subset.")
    try:
        configs = set()
        for job in args.jobs:
            config = job.with_name(job.name + ".configuration.json")
            if config.exists():
                configs.add(
                    json.dumps(json.loads(config.read_text())["configuration"], sort_keys=True)
                )
        if len(configs) > 1:
            raise ValueError("Job configurations differ")
        cases = {
            name: {p.name for p in (args.tasks_dir / name / "tests/inputs").iterdir()}
            for name in names
        }
        metrics = summarize(
            (r for job in args.jobs for r in observations(job, args.tasks_dir)),
            cases,
            args.attempts,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

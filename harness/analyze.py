#!/usr/bin/env python3
"""Summarise a Harbor job directory of AlgoEng trials.

For every trial: task, reward (= speedup geomean), per-case speedups, rounds, verifier wall time,
peak solver memory (baseline / agent) and whether it passes the noise check
(lo <= speedup <= hi, default 0.95..1.05; meant for jobs run with an unmodified submission).

  python harness/analyze.py <job_dir> [--lo 0.95 --hi 1.05] [--cases]
         [--write-estimates FILE --margin 1.5 --slack-mb 1024]

--write-estimates writes JSON {task: MB} for PinnedDockerEnvironment's `mem_estimates`:
max peak over all runs * margin + slack, never above the task's declared memory_mb.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import tomllib
from datetime import datetime
from pathlib import Path

from algoeng_harness.current_evaluation import load_current_evaluation

HERE = Path(__file__).resolve().parent

# Harbor's error_policy grades these: the agent ran out of budget, which is a normal outcome.
BUDGET_EXHAUSTED = {
    "AgentTimeoutError",
    "OutputTokenExceededError",
    "ContextWindowExceededError",
    "ContextLengthExceededError",
    "OutputLengthExceededError",
}


def _ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def load_trial(d: Path, tasks_dir: Path) -> dict | None:
    rp = d / "result.json"
    if not rp.is_file():
        return None
    r = json.loads(rp.read_text())
    task = d.name.rsplit("__", 1)[0]
    row = {
        "trial": d.name,
        "task": task,
        "error": None,
        "note": None,
        "reward": None,
        "speedup": {},
        "rounds": None,
        "verifier_sec": None,
        "base_mem_mb": None,
        "agent_mem_mb": None,
        "declared_mb": None,
        "base_sec": None,
    }
    toml = tasks_dir / task / "task.toml"
    if toml.is_file():
        row["declared_mb"] = tomllib.loads(toml.read_text())["environment"].get("memory_mb")
    exc = r.get("exception_info")
    if exc:
        kind = exc.get("exception_type") or "?"
        text = f"{kind}: {str(exc.get('exception_message'))[:120]}"
        # Harbor grades these anyway (error_policy: AGENT_EXHAUSTED_BUDGET, grade=True):
        # the agent simply stopped early, which is a normal outcome, not a harness failure.
        row["agent_exception"] = kind
        row["agent_error"] = text
        row["note"] = kind
    status_path = d / "submission-status.json"
    submission = json.loads(status_path.read_text()) if status_path.is_file() else {}
    row["submission_state"] = submission.get("state")
    row["submission_schema"] = submission.get("schema_version")
    row["submission_id"] = submission.get("submission_id")
    row["evaluation_state"] = (
        "pending" if submission.get("state") == "ready" and not r.get("verifier") else None
    )
    if submission.get("state") == "failed":
        row["error"] = "submission freeze failed: " + str(submission.get("error", "unknown"))[:120]
    for cleanup_path in d.glob("cleanup-*.json"):
        cleanup = json.loads(cleanup_path.read_text())
        if cleanup.get("state") != "stopped":
            row["error"] = (
                "container cleanup unconfirmed: " + str(cleanup.get("error", "unknown"))[:120]
            )
            row["evaluation_state"] = "infrastructure_failed"
    evidence = d
    evaluation_result = r
    try:
        current = load_current_evaluation(d)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        row["evaluation_state"] = "infrastructure_failed"
        row["error"] = "invalid current evaluation: " + str(exc)[:160]
        return row
    if current is not None:
        row["evaluation_state"] = current["state"]
        row["evaluation_kind"] = current.get("evaluation_kind")
        row["submission_id"] = current["submission_id"]
        if current["state"] != "completed":
            if current["state"] not in {"pending", "running"}:
                row["error"] = "evaluation: " + current["state"]
            return row
        evidence = d / "evaluation"
        evaluation_result = json.loads((evidence / "result.json").read_text())
    v = evaluation_result.get("verifier") or {}
    if v.get("started_at") and v.get("finished_at"):
        row["verifier_sec"] = (_ts(v["finished_at"]) - _ts(v["started_at"])).total_seconds()
    det = evidence / "verifier" / "details.json"
    rew = evidence / "verifier" / "reward.json"
    if rew.is_file():
        rw = json.loads(rew.read_text())
        row["reward"] = rw.get("reward")
        row["speedup"] = rw.get("speedup") or {}
        if rw.get("correct", 1.0) != 1.0:
            row["incorrect"] = True
    if det.is_file():
        dt = json.loads(det.read_text())
        row["rounds"] = (dt.get("params") or {}).get("rounds")
        if dt.get("failure"):
            row["failure_detail"] = dt["failure"]
            if row["reward"] is None and not row["error"]:
                row["error"] = f"harness: {dt['failure'][:120]}"
        bm, am, bs = [], [], []
        for runs in (dt.get("cases") or {}).values():
            bm += [m["mem_kb"] / 1024 for m in runs.get("baseline", [])]
            am += [m["mem_kb"] / 1024 for m in runs.get("agent", [])]
            bs += [m["wall"] for m in runs.get("baseline", [])]
        row["base_mem_mb"] = max(bm) if bm else None
        row["agent_mem_mb"] = max(am) if am else None
        row["base_sec"] = sum(bs) if bs else None
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("job_dir", type=Path)
    ap.add_argument("--tasks-dir", type=Path, default=HERE.parent / ".algoeng/tasks")
    ap.add_argument("--lo", type=float, default=0.95)
    ap.add_argument("--hi", type=float, default=1.05)
    ap.add_argument("--cases", action="store_true", help="also check every per-case speedup")
    ap.add_argument(
        "--agent",
        action="store_true",
        help="real agent run: classify FASTER/SLOWER/no-change instead of ok/NOISY",
    )
    ap.add_argument("--write-estimates", type=Path)
    ap.add_argument("--margin", type=float, default=1.5)
    ap.add_argument("--slack-mb", type=int, default=1024)
    ap.add_argument("--json", action="store_true", help="print rows as JSON")
    args = ap.parse_args()

    rows = [
        r
        for d in sorted(args.job_dir.iterdir())
        if d.is_dir()
        if (r := load_trial(d, args.tasks_dir))
    ]
    if args.json:
        print(json.dumps(rows, indent=1))
        return 0

    tally: dict[str, int] = {}
    print(
        f"{'task':16s} {'reward':>8s} {'min/max case':>13s} {'rnd':>3s} {'verif':>7s} "
        f"{'base':>7s} {'mem b/a MB':>13s} {'decl':>6s}  verdict"
    )
    for r in rows:
        sp = list(r["speedup"].values())
        rng = f"{min(sp):.3f}/{max(sp):.3f}" if sp else "-"
        if r.get("evaluation_state") == "pending":
            verdict = "PENDING (submission frozen; not evaluated)"
            if r["error"]:
                verdict += f" [agent: {r['error']}]"
        elif r["error"] or r["reward"] is None:
            verdict = f"ERROR {r['error'] or 'no reward (verifier did not finish)'}"
        elif r.get("incorrect") or r["reward"] == 0:
            verdict = "INCORRECT (reward 0)"
        elif args.agent:
            # a real agent run: measure optimisation, not noise
            verdict = (
                "FASTER"
                if r["reward"] > args.hi
                else "SLOWER"
                if r["reward"] < args.lo
                else "no-change"
            )
        else:
            vals = sp if args.cases else [r["reward"]]
            verdict = "ok" if all(args.lo <= x <= args.hi for x in vals) else "NOISY"
        if r["note"]:
            verdict += f" [{r['note']}]"
        tally[verdict.split(" ")[0]] = tally.get(verdict.split(" ")[0], 0) + 1

        def fmt(x, f):
            return (f % x) if x is not None else "-"

        mem = f"{fmt(r['base_mem_mb'], '%.0f')}/{fmt(r['agent_mem_mb'], '%.0f')}"
        print(
            f"{r['task']:16s} {fmt(r['reward'], '%.3f'):>8s} {rng:>13s} {fmt(r['rounds'], '%d'):>3s} "
            f"{fmt(r['verifier_sec'], '%.0f'):>6s}s {fmt(r['base_sec'], '%.0f'):>6s}s {mem:>13s} "
            f"{fmt(r['declared_mb'], '%d'):>6s}  {verdict}"
        )
    print(f"\n{len(rows)} trials: " + ", ".join(f"{v} {k}" for k, v in sorted(tally.items())))
    rewards = [r["reward"] for r in rows if r["reward"] is not None and not r["error"]]
    if rewards:
        scored = [x for x in rewards if x > 0]
        print(
            f"reward: median {statistics.median(rewards):.4f}, min {min(rewards):.4f}, "
            f"max {max(rewards):.4f}"
            + (
                f" | geomean of non-zero {math.exp(sum(map(math.log, scored)) / len(scored)):.4f}"
                if scored
                else ""
            )
        )

    if args.write_estimates:
        est = {}
        for r in rows:
            peaks = [x for x in (r["base_mem_mb"], r["agent_mem_mb"]) if x is not None]
            if not peaks:
                continue
            mb = int(max(peaks) * args.margin + args.slack_mb)
            if r["declared_mb"]:
                mb = min(mb, int(r["declared_mb"]))
            est[r["task"]] = max(est.get(r["task"], 0), mb)
        args.write_estimates.parent.mkdir(parents=True, exist_ok=True)
        args.write_estimates.write_text(json.dumps(dict(sorted(est.items())), indent=1) + "\n")
        print(
            f"wrote {len(est)} estimates to {args.write_estimates} "
            f"(sum {sum(est.values()) / 1024:.1f} GB)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

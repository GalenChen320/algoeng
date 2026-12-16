"""Reproduce the descriptive analyses from the four frozen input CSVs.

Requires Python 3.10+ and NumPy. No raw trajectories or agent execution required.
The evidence snapshot is validated before this script runs.
"""

import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/analysis"
MODELS = [
    "gpt-6.1-sol",
    "claude-opus-5-5",
    "kimi-k3.1-pro",
    "deepseek-v4.1-flash",
    "glm-5.3",
    "grok-4.7",
    "hy4",
    "minimax-m3.1-flash",
]
NAMES = ["GPT", "Claude", "Kimi", "DeepSeek", "GLM", "Grok", "Hy4", "MiniMax"]


def read(name):
    with (D / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (D / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def key(r):
    return f"{r['task']}__{r['model']}__r{r['trial']}"


def pct(x):
    return np.percentile(x, [2.5, 97.5])


def scores(rows, profile):
    tasks = sorted(profile)
    s = np.full((8, 51, 3), np.nan)
    for r in rows:
        at = (MODELS.index(r["model"]), tasks.index(r["task"]), int(r["trial"]) - 1)
        assert np.isnan(s[at])
        s[at] = float(r["speedup"])
    assert np.isfinite(s).all() and (s >= 0).all()
    # Exact agreement between the annotated set and the top three passing runs.
    for tid in tasks:
        pool = sorted((r for r in rows if r["task"] == tid), key=lambda r: -float(r["speedup"]))
        assert float(pool[2]["speedup"]) > max(1.05, float(pool[3]["speedup"]))
        assert [bool(r["primary"]) for r in pool] == [True] * 3 + [False] * 21
    logs = np.log(np.maximum(s, 1)).mean(axis=2)
    score = np.exp(logs.mean(axis=1))
    draws = np.random.default_rng(0).integers(0, 51, (10000, 51))
    boot = logs[:, draws].mean(axis=-1)
    intervals = []
    pairs = []
    for i, m in enumerate(NAMES):
        lo, hi = pct(np.exp(boot[i]))
        intervals.append(
            dict(
                model=m,
                score=score[i],
                lower=lo,
                upper=hi,
                passed=int((s[i] > 0).sum()),
                beat_105=int((s[i] > 1.05).sum()),
            )
        )
    for i, j in combinations(range(8), 2):
        diff = boot[i] - boot[j]
        lo, hi = pct(np.exp(diff))
        pairs.append(
            dict(
                first=NAMES[i],
                second=NAMES[j],
                ratio=score[i] / score[j],
                lower=lo,
                upper=hi,
                fraction_ahead=(diff > 0).mean(),
                wins_by_mean=int((logs[i] > logs[j]).sum()),
            )
        )
    save("intervals", intervals)
    save("pairs", pairs)
    lang = np.array([profile[t]["language"] for t in tasks])
    exact = np.array([profile[t]["problem"] == "exact" for t in tasks])
    compiled = np.isin(lang, ["C++", "Rust"])
    noport = np.array([not profile[t]["replacement"] for t in tasks])
    # One common removal set across all models. The ordering uses observed scores.
    order = np.argsort(-logs.mean(axis=0), kind="stable")
    save(
        "task_order",
        [
            dict(
                rank=i + 1,
                task=tasks[j],
                pooled_speedup=np.exp(logs[:, j].mean()),
                **dict(zip(NAMES, np.exp(logs[:, j]))),
            )
            for i, j in enumerate(order)
        ],
    )
    sets = {
        "All": np.ones(51, bool),
        "C++ or Rust": compiled,
        "C++": lang == "C++",
        "Other languages": ~compiled,
        "Exact": exact,
        "Heuristic": ~exact,
        "No solver substitution": noport,
        "Restricted": compiled & exact & noport,
    }
    for h in (1, 3, 5, 10):
        sets[f"Drop {h}"] = ~np.isin(np.arange(51), order[:h])
    sets["Restricted minus top 5"] = sets["Restricted"] & sets["Drop 5"]
    subset_pairs = []
    for label in ("Restricted", "C++ or Rust", "C++", "No solver substitution", "Exact"):
        selected = logs[:, sets[label]]
        n = selected.shape[1]
        draw = np.random.default_rng(0).integers(0, n, (10000, n))
        delta = selected[0] - selected[1]
        lo, hi = pct(np.exp(delta[draw].mean(axis=1)))
        subset_pairs.append(dict(subset=label, n=n, ratio=np.exp(delta.mean()), lower=lo, upper=hi))
    save("restricted_ratio", subset_pairs)
    patterns = []
    for name, mask in sets.items():
        gm = np.exp(logs[:, mask].mean(axis=1))
        repeat = ((s[:, mask] > 1.05).sum(axis=2) >= 2).sum(axis=1)
        for stat, values in [
            ("Speedup", gm),
            ("Wins in 2+ trials", repeat),
            ("Pass rate", (s[:, mask] > 0).mean(axis=(1, 2))),
        ]:
            patterns.append(
                dict(subset=name, statistic=stat, n=int(mask.sum()), **dict(zip(NAMES, values)))
            )
    save("subsets", patterns)
    loo = np.exp((logs.sum(axis=1, keepdims=True) - logs) / 50)
    save(
        "leave_one_out",
        [dict(omitted=t, **dict(zip(NAMES, loo[:, j]))) for j, t in enumerate(tasks)],
    )
    # Descriptive only. The observed task mix varies across metadata strata.
    groups = []
    for m, name in zip(MODELS, NAMES):
        for g in sorted(set(r["stratum"] for r in rows)):
            runs = [r for r in rows if r["stratum"] == g and r["model"] == m]
            if not runs:
                continue
            a = np.array([float(r["speedup"]) for r in runs])
            groups.append(
                dict(
                    model=name,
                    stratum=g,
                    runs=len(a),
                    tasks=len(set(r["task"] for r in runs)),
                    pass_rate=(a > 0).mean(),
                    run_gm=np.exp(np.log(np.maximum(a, 1)).mean()),
                )
            )
    save("strata", groups)
    return {
        "drop5": [tasks[k] for k in order[:5]],
        "leader_pair_unchanged_loo": int(
            ((np.argsort(-loo, axis=0)[:2] == np.array([[0], [1]])).all(axis=0)).sum()
        ),
        "gpt_loo_range": [float(loo[0].min()), float(loo[0].max())],
    }


def activity(rows):
    tools = {key(r): r for r in read("activity")}
    assert len(tools) == len(rows) == 1224 and all(key(r) in tools for r in rows)
    counts = []
    labelstats = []
    metrics = ["steps", "tools", "bash", "build", "run", "input", "timer"]
    for m, name in list(zip(MODELS, NAMES)) + [("all", "All")]:
        sample = [r for r in rows if m == "all" or r["model"] == m]
        label = [r for r in sample if r["primary"]]
        alg = [a for a in label if a["primary"] == "Algorithmic change"]
        rewrite = [
            a for a in label if "Language rewrite" in [a["primary"]] + a["secondary"].split("|")
        ]
        labelstats.append(
            dict(
                model=name,
                selected=len(label),
                algo_primary=len(alg),
                language_primary=sum(a["primary"] == "Language rewrite" for a in label),
                language_any=len(rewrite),
                algo_plus_language=sum(a in rewrite for a in alg),
                algo_plus_other=sum(bool(a["secondary"]) for a in alg),
                high_confidence=sum(a["confidence"] == "high" for a in label),
                high_algo=sum(a["confidence"] == "high" for a in alg),
            )
        )
        for status in ("All", "Pass", "Fail"):
            sub = [
                r
                for r in sample
                if status == "All" or (float(r["speedup"]) > 0) == (status == "Pass")
            ]
            counts.append(
                dict(
                    model=name,
                    status=status,
                    n=len(sub),
                    **{k: np.median([int(tools[key(r)][k]) for r in sub]) for k in metrics},
                )
            )
    save("labels", labelstats)
    save("events", counts)
    # Within each model and task, compare medians if both pass and fail are observed.
    cells = defaultdict(list)
    for r in rows:
        cells[r["model"], r["task"]].append(r)
    contrast = []
    for (m, t), cell in sorted(cells.items()):
        a = [tools[key(x)] for x in cell if float(x["speedup"]) > 0]
        b = [tools[key(x)] for x in cell if float(x["speedup"]) == 0]
        if not a or not b:
            continue
        contrast.append(
            dict(
                model=m,
                task=t,
                passing=len(a),
                **{
                    k: np.median([int(x[k]) for x in a]) - np.median([int(x[k]) for x in b])
                    for k in metrics
                },
            )
        )
    save("within_cell", contrast)
    return {
        "mixed_cells": len(contrast),
        "pass_minus_fail": {
            k: [
                float(np.median([x[k] for x in contrast])),
                sum(int(x[k] > 0) for x in contrast),
                sum(int(x[k] == 0) for x in contrast),
            ]
            for k in metrics
        },
    }


def reports(rows):
    frozen = {key(x): x for x in rows}
    out = []
    for x in read("report_screen"):
        if not x["reported"]:
            continue
        r = frozen[x["run_id"]]
        own = float(x["reported"])
        obs = float(r["speedup"])
        out.append(
            dict(
                run_id=x["run_id"],
                reported=own,
                passed=int(obs > 0),
                held_out=obs if obs else "",
                ratio=obs / own if obs else "",
            )
        )
    save("reports", out)
    ratio = np.array([r["ratio"] for r in out if r["passed"]])
    return {
        "screened": len(read("report_screen")),
        "retained": len(out),
        "passed": len(ratio),
        "reported_tasks": len(set(frozen[r["run_id"]]["task"] for r in out)),
        "reports_by_model": {
            n: sum(frozen[x["run_id"]]["model"] == m for x in out) for m, n in zip(MODELS, NAMES)
        },
        "quartiles": np.percentile(ratio, [25, 50, 75]).tolist(),
        "outside_factor_two": int(((ratio > 2) | (ratio < 0.5)).sum()),
        "higher": int((ratio > 2).sum()),
        "lower": int((ratio < 0.5).sum()),
    }


if __name__ == "__main__":
    rows = read("runs")
    profile = {r["task"]: r for r in read("profiles")}
    result = {**scores(rows, profile), **activity(rows), **reports(rows)}
    (D / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))

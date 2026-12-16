"""Reproduce task/instance counts and intervals from fixed, anonymized measurements. Standard library only."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean as gm
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "evidence"
MODELS = {
    "gpt-6.1-sol": "GPT",
    "claude-opus-5-5": "Claude",
    "kimi-k3.1-pro": "Kimi",
    "deepseek-v4.1-flash": "DeepSeek",
    "glm-5.3": "GLM",
    "grok-4.7": "Grok",
    "hy4": "Hy4",
    "minimax-m3.1-flash": "MiniMax",
}


def rows(p):
    with p.open() as f:
        yield from csv.DictReader(f)


def csvwrite(n, results):
    with (OUT / (n + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(results)


def task_sets():
    prof = {r["task"]: r for r in rows(DATA / "analysis" / "profiles.csv")}
    strict = sorted(
        t
        for t, row in prof.items()
        if row["problem"] == "exact"
        and row["language"] in ("C++", "Rust")
        and not row["replacement"]
    )
    assert len(strict) == 34 and len(prof) == 51
    return {
        "full": sorted(prof),
        "restricted": strict,
        "without_cython": [t for t in strict if t != "sea2024_022"],
    }


def score(x, k):
    return x > k if k == 1.05 else x >= k


def compute():
    sets = task_sets()
    goals = {r["task_id"]: int(r["heldout_cases"]) for r in rows(DATA / "tasks.csv")}
    S = {
        (r["task"], MODELS[r["model"]], int(r["trial"])): float(r["speedup"])
        for r in rows(DATA / "analysis" / "runs.csv")
    }
    D = defaultdict(lambda: defaultdict(list))
    seen = set()
    for r in rows(OUT / "pairs.csv"):
        t, m, k = r["task"], MODELS[r["model"]], int(r["trial"])
        j = (t, m, k, r["case"], int(r["round"]))
        assert j not in seen
        seen.add(j)
        D[t, m, k][r["case"]].append((float(r["baseline_sec"]), float(r["candidate_sec"])))
    assert len(S) == len(goals) * len(MODELS) * 3
    assert set(D) == {h for h, value in S.items() if value > 0}
    bycase = []
    values = {}
    perrun = []
    per_task = {}
    for h, s in sorted(S.items()):
        t, m, k = h
        flat = []
        for case, rounds in sorted(D.get(h, {}).items()):
            assert len(rounds) in (3, 5, 7, 9, 11)
            x = median(b / a for b, a in rounds)
            flat.append(x)
            bycase.append(dict(task=t, model=m, trial=k, case=case, rounds=len(rounds), speedup=x))
        assert len(flat) == (goals[t] if s > 0 else 0)
        if flat:
            assert per_task.setdefault(t, set(D[h])) == set(D[h])
            assert math.isclose(gm(flat), s, rel_tol=1e-8)
        values[h] = dict(speedup=s, minimum=min(flat, default=0), maximum=max(flat, default=0))
        perrun.append(dict(task=t, model=m, trial=k, **values[h]))
    assert sum(map(len, per_task.values())) == sum(goals.values())
    assert len(bycase) == sum(goals[t] for t, m, k in D)
    csvwrite("cases", bycase)
    csvwrite("trials", perrun)
    counts = []
    cell = []
    both = []
    within = {}
    for name, ts in sets.items():
        for m in MODELS.values():
            for t in ts:
                ss = [values[t, m, j] for j in (1, 2, 3)]
                q = {a: median(s[a] for s in ss) for a in ("speedup", "minimum", "maximum")}
                if name == "full":
                    cell.append(dict(task=t, model=m, **q))
                within[t, m] = q
        for field in ("speedup", "minimum"):
            for cutoff in (1.05, 2, 10):
                group = {
                    m: {t for t in ts if score(within[t, m][field], cutoff)}
                    for m in MODELS.values()
                }
                common = sorted(group["GPT"] & group["Claude"])
                for m, g in group.items():
                    counts.append(
                        dict(
                            subset=name,
                            n=len(ts),
                            stat=field,
                            threshold=cutoff,
                            model=m,
                            tasks=len(g),
                        )
                    )
                both.append(
                    dict(
                        subset=name,
                        n=len(ts),
                        stat=field,
                        threshold=cutoff,
                        intersection=len(common),
                        union=len(group["GPT"] | group["Claude"]),
                        tasks="|".join(common),
                    )
                )
    csvwrite("repeated", counts)
    csvwrite("overlap", both)
    csvwrite("medians", cell)
    print(" ".join(MODELS.values()))
    for r in both:
        print(
            r["subset"],
            r["stat"],
            r["threshold"],
            [
                c["tasks"]
                for c in counts
                if all(c[k] == r[k] for k in ("subset", "stat", "threshold"))
            ],
            r["intersection"],
        )
    for threshold in (1.05, 2, 10):
        gross = [s for s in perrun if score(s["speedup"], threshold)]
        print(
            threshold,
            len(gross),
            "all exceed",
            sum(score(s["minimum"], threshold) for s in gross),
            "any slower by >5%",
            sum(s["minimum"] < 1 / 1.05 for s in gross),
            "any strictly slower",
            sum(s["minimum"] < 1 for s in gross),
        )
    for t in ("alenex2025_002", "alenex2026_013", "alenex2026_010", "esa2026_016", "sea2025_020"):
        for m in ("GPT", "Claude"):
            print(
                t,
                m,
                [
                    (round(q["minimum"], 2), round(q["speedup"], 2), round(q["maximum"], 2))
                    for q in perrun
                    if q["model"] == m and q["task"] == t
                ],
            )
    print("range cases", min(goals.values()), max(goals.values()))
    for name, ts in sets.items():
        print(
            name,
            [
                round(gm(max(1, S[t, m, k]) for k in (1, 2, 3) for t in ts), 2)
                for m in ("GPT", "Claude")
            ],
        )


if __name__ == "__main__":
    compute()

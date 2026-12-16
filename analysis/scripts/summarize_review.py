"""Recompute the reported source review, paper traces and robustness results from the frozen data."""

import hashlib
import json
import math
import statistics
from collections import Counter

from repeatability import DATA, MODELS, OUT, csvwrite, rows


def k(r):
    return r["task"], r["model"], int(r["trial"])


def load(f):
    return {k(r): r for r in rows(f)}


def agree(x, y):
    n = len(x)
    a = sum(left == r for left, r in zip(x, y))
    expected = sum(c * Counter(y)[t] for t, c in Counter(x).items()) / n**2
    return [n, a, round(a / n, 5), round((a / n - expected) / (1 - expected), 5)]


def main():
    runs = load(DATA / "analysis/runs.csv")
    A = load(OUT / "audit.csv")
    B = load(OUT / "repeat.csv")
    overlap = load(OUT / "paper_overlap.csv")
    activity = load(DATA / "analysis/activity.csv")
    assert len(runs) == 1224 and runs.keys() == A.keys() == overlap.keys() == activity.keys()
    assert len(B) == 408 and len({j[:2] for j in B}) == 408
    for t, m, r in B:
        assert r == 1 + int(hashlib.sha256(f"{t}__{m}__r".encode()).hexdigest(), 16) % 3
    s = {j: float(r["speedup"]) for j, r in runs.items()}
    assert all(int(activity[j]["tools"]) == int(overlap[j]["tools"]) for j in A)
    labels = ["work", "implementation", "unclear"]
    fail = {k(x): x["outcome"] for x in rows(OUT / "failures.csv")}
    assert set(fail) == {j for j in A if not s[j]}

    def flag(j):
        return A[j]["scope"] == "concern"

    def work(j):
        return A[j]["kind"] == "work"

    def count(Q, fn):
        return sum(fn(j) for j in Q)

    def naccess(Q, b):
        return count(
            Q, lambda j: bool(int(overlap[j]["native_pdf"])) or int(overlap[j]["matches"]) >= b
        )

    def stat(Q, tag):
        passed = [j for j in Q if s[j]]
        reasons = Counter(A[j]["kind"] for j in Q)
        return dict(
            group=tag,
            runs=len(Q),
            passed=len(passed),
            work=reasons["work"],
            implementation=reasons["implementation"],
            unclear=reasons["unclear"],
            work_passed=count(passed, work),
            flag=count(Q, flag),
            flag_passed=count(passed, flag),
            flagged_to_1=round(
                statistics.geometric_mean(1 if flag(j) else max(1, s[j]) for j in Q), 4
            ),
            native=count(Q, lambda j: int(overlap[j]["native_pdf"]) > 0),
            matches=count(Q, lambda j: int(overlap[j]["matches"]) >= 50),
            mention=count(Q, lambda j: int(overlap[j]["pdf_mentions"]) > 0),
            union10=naccess(Q, 10),
            union50=naccess(Q, 50),
            union100=naccess(Q, 100),
        )

    summary = [stat([j for j in A if j[1] == key], name) for key, name in MODELS.items()] + [
        stat(list(A), "All")
    ]
    csvwrite("review_summary", summary)
    print(summary[-1])
    out = {}
    for label, fun in [
        ("kind", lambda a: a["kind"]),
        ("work", lambda a: a["kind"] == "work"),
        ("concern", lambda a: a["scope"] == "concern"),
        ("scope", lambda a: a["scope"]),
        ("family", lambda a: a["family"]),
    ]:
        out[label] = agree([fun(A[j]) for j in B], [fun(B[j]) for j in B])
    out["confusion"] = [
        [sum(A[j]["kind"] == x and B[j]["kind"] == y for j in B) for y in labels] for x in labels
    ]
    out["family"] = dict(all=Counter(a["family"] for a in A.values()), repeatability=out["family"])
    for name, fn in [
        ("all", lambda j: True),
        ("except_gpt", lambda j: MODELS[j[1]] != "GPT"),
        ("short", lambda j: int(A[j]["excerpted"]) == 0),
        ("blind_top", lambda j: runs[j]["primary"] != ""),
    ]:
        group = [j for j in A if fn(j)]
        out[name] = [
            len(group),
            count(group, work),
            len([j for j in group if s[j]]),
            count([j for j in group if s[j]], work),
        ]
    for name, fn in [
        ("failed", lambda v: v == 0),
        ("passed", lambda v: v > 0),
        ("below2", lambda v: 0 < v < 2),
        ("2to10", lambda v: 2 <= v < 10),
        ("above10", lambda v: v >= 10),
        ("above100", lambda v: v >= 100),
    ]:
        z = [j for j in A if fn(s[j])]
        out[name] = [
            len(z),
            count(z, work),
            count(z, flag),
            sum(A[j]["kind"] == "unclear" for j in z),
        ]
    out["outcomes"] = {
        category: [
            sum(x == category for x in fail.values()),
            sum(x == category and flag(j) for j, x in fail.items()),
        ]
        for category in sorted(set(fail.values()))
    }
    out["max_decoy"] = max(int(r["decoy_matches"]) for r in overlap.values())
    out["repeat_counts"] = dict(Counter(a["kind"] for a in B.values()))
    out["repeat_concern"] = [
        sum(A[j]["scope"] == "concern" for j in B),
        sum(B[j]["scope"] == "concern" for j in B),
        sum(A[j]["scope"] == B[j]["scope"] == "concern" for j in B),
    ]
    # Matched descriptive comparison: one median log speed per label per cell. No independent-replicate assumption.
    cells = []
    for t, m in sorted(set(j[:2] for j in A)):
        keys = [(t, m, r) for r in [1, 2, 3]]
        vals = {
            name: [s[j] for j in keys if A[j]["kind"] == name and s[j] > 0] for name in labels[:2]
        }
        if all(vals.values()):
            ratio = math.exp(
                statistics.median(map(math.log, vals["work"]))
                - statistics.median(map(math.log, vals["implementation"]))
            )
            cells.append(dict(task=t, model=MODELS[m], ratio=ratio))
    out["matched"] = [
        len(cells),
        len(set(c["task"] for c in cells)),
        sum(c["ratio"] > 1 for c in cells),
        statistics.median(c["ratio"] for c in cells),
    ]
    out["matched_omit_gpt"] = [
        len([c for c in cells if c["model"] != "GPT"]),
        sum(c["ratio"] > 1 for c in cells if c["model"] != "GPT"),
    ]
    csvwrite("matched", cells)
    print(out)
    (OUT / "review_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    lines = []
    access = []
    for a in summary:
        if a["group"] == "All":
            lines.append(r"\midrule")
            access.append(r"\midrule")
        lines.append(
            " & ".join(
                str(a[x])
                for x in (
                    "group",
                    "runs",
                    "work",
                    "implementation",
                    "unclear",
                    "flag",
                    "flag_passed",
                )
            )
            + r" \\"
        )
        access.append(
            " & ".join(
                str(a[x])
                for x in (
                    "group",
                    "mention",
                    "native",
                    "matches",
                    "union10",
                    "union50",
                    "union100",
                )
            )
            + r" \\"
        )
    for key, data in [("annotation", lines), ("pdf", access)]:
        (DATA.parent / "tables" / (key + "_rows.tex")).write_text("\n".join(data) + "\n")


if __name__ == "__main__":
    main()

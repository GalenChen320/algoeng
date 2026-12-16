"""Within-submission split of two existing task suites containing both source-derived and synthetic graphs."""

import collections
import statistics

from repeatability import OUT, csvwrite, rows


def main():
    parts = {"esa2026_003": ("real_", 6, 6), "esa2026_013": ("bulgaria_", 2, 8)}
    groups = collections.defaultdict(lambda: [[], []])
    for x in rows(OUT / "cases.csv"):
        t = x["task"]
        if t not in parts:
            continue
        is_source = x["case"].startswith(parts[t][0])
        groups[t, x["model"], x["trial"]][int(not is_source)].append(float(x["speedup"]))
    records = []
    for (t, m, r), v in sorted(groups.items()):
        assert tuple(map(len, v)) == parts[t][1:]
        a, b = map(statistics.geometric_mean, v)
        records.append(dict(task=t, model=m, trial=r, source=a, synthetic=b, ratio=b / a))
    csvwrite("families", records)
    for t in parts:
        sub = [x for x in records if x["task"] == t]
        print(
            t,
            len(sub),
            "median source, synthetic, within-run ratio",
            *(
                round(statistics.median(x[a] for x in sub), 3)
                for a in ("source", "synthetic", "ratio")
            ),
            "common >=2",
            sum(min(x["source"], x["synthetic"]) >= 2 for x in sub),
            "synthetic faster",
            sum(x["ratio"] > 1 for x in sub),
        )


if __name__ == "__main__":
    main()

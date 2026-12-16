#!/usr/bin/env python3
"""Generate the tables of Appendix G (noise calibration and sensitivity analysis).

    python3 scripts/make_sensitivity.py

  tables/noise.tex        G.1  per-model Speedup with the task-bootstrap interval of Table 1 and a
                               round-bootstrap interval that only resamples the timed rounds
  tables/noop.tex         G.2  no-op calibration: the unmodified packaged implementation evaluated as a
                               submission
  tables/tieband.tex      G.3  pairwise comparison (Eq. record) for several tie bands
  tables/aggregation.tex  G.4  model scores under alternative aggregations of the run speedups

It also prints the statistics quoted in the text of Appendix G.
"""

import csv
import itertools
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_h2h import MODELS, MODELS_RUNS, OFFICIAL, K, N, primary, real_speedups  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "evidence"
SEED, N_BOOT, N_ROUND_BOOT = 0, 10000, 1000
TIE_BANDS = (0.0, 0.03, 0.05, 0.10, 0.20)
BAND = (0.95, 1.05)
TABLE_HEAD = [
    r"  \vskip 0.05in",
    r"  \begin{center}",
    r"    \fontsize{7.4}{8.8}\selectfont",
    r"    \setlength{\aboverulesep}{0pt}\setlength{\belowrulesep}{0pt}",
    r"    \renewcommand{\arraystretch}{1.12}",
]
TABLE_FOOT = [r"      \bottomrule", r"    \end{tabular}", r"  \end{center}", r"\end{table}"]


def tasks():
    with (ROOT / "data/tasks.csv").open() as f:
        t = sorted(r["task_id"] for r in csv.DictReader(f))
    assert len(set(t)) == len(t) == N
    return t


def gmean(v):
    return math.exp(sum(map(math.log, v)) / len(v))


def write(name, lines):
    path = ROOT / "tables" / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", path)


# ------------------------------------------------------------------ G.1 measurement noise
def noise(T, S):
    label = {model: lab for lab, _, model in MODELS_RUNS}
    archive = defaultdict(lambda: defaultdict(list))
    with (DATA / "pairs.csv").open() as f:
        for r in csv.DictReader(f):
            key = (label[r["model"]], r["task"], int(r["trial"]))
            pairs = archive[key][r["case"]]
            assert len(pairs) + 1 == int(r["round"])
            pairs.append(float(r["baseline_sec"]) / float(r["candidate_sec"]))
    cases = {key: list(group.values()) for key, group in archive.items()}
    assert set(cases) == {
        (lab, t, j)
        for lab, _ in MODELS
        for t, v in zip(T, S[lab])
        for j, x in enumerate(v, 1)
        if x > 0
    }
    flat = [pr for v in cases.values() for pr in v]
    dev = []
    for pr in flat:
        lg = [math.log(x) for x in pr]
        m = st.median(lg)
        dev.append(math.exp(st.median(abs(x - m) for x in lg)) - 1)

    def q(v, p):
        return float(np.percentile(v, p))

    stats = {
        "runs": len(cases),
        "cases": len(flat),
        "rounds": (min(map(len, flat)), max(map(len, flat))),
        "dev_median": q(dev, 50),
        "dev_p90": q(dev, 90),
    }

    rows = []
    for lab, icon in MODELS:
        rng_t = np.random.default_rng(SEED)  # as in make_main_results.py: one generator per model
        rng_r = np.random.default_rng(SEED)
        logs = np.array([np.mean([math.log(max(s, 1.0)) for s in S[lab][i]]) for i in range(N)])
        boot = np.exp(logs[rng_t.integers(0, N, (N_BOOT, N))].mean(axis=1))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        task_hw = (hi - lo) / 2
        # Consecutive inputs with equal round counts can share a single
        # RNG call without reordering the draws. Failed attempts add zero.
        runs = [cases[(lab, t, k)] for t in T for k in range(1, K + 1) if (lab, t, k) in cases]
        lengths = np.array(list(map(len, runs)))
        offsets = np.cumsum(np.r_[0, lengths[:-1]])
        cases_in_order = list(itertools.chain.from_iterable(runs))
        blocks = [np.array(list(group)) for _, group in itertools.groupby(cases_in_order, len)]
        obs = np.empty((N_ROUND_BOOT, len(cases_in_order)))
        for b in range(N_ROUND_BOOT):
            start = 0
            for block in blocks:
                n = block.shape[1]
                draw = rng_r.integers(0, n, block.shape)
                samples = block[np.arange(len(block))[:, None], draw]
                obs[b, start : start + len(block)] = np.partition(samples, n // 2, axis=1)[
                    :, n // 2
                ]
                start += len(block)
        log_speed = np.add.reduceat(np.log(obs), offsets, axis=1) / lengths
        rb = np.exp(np.maximum(log_speed, 0).sum(axis=1) / (N * K))
        lo, hi = np.percentile(rb, [2.5, 97.5])
        rows.append((lab, icon, primary(S[lab]), task_hw, (hi - lo) / 2))
    stats["round_hw_max_pct"] = max(100 * r[4] / r[2] for r in rows)

    L = (
        [
            r"% Generated by scripts/make_sensitivity.py from frozen measurements -- do not edit by hand.",
            r"\begin{table}[H]",
            r"  \caption{Half-widths of 95\% bootstrap intervals for Speedup. \emph{Tasks} resamples tasks "
            r"as in \cref{tab:main}. \emph{Timing} resamples the paired rounds within "
            rf"each case ({N_ROUND_BOOT:,} resamples), with tasks and runs fixed.}}".replace(
                ",", "{,}"
            ),
            r"  \label{tab:noise}",
        ]
        + TABLE_HEAD
        + [
            r"    \setlength{\tabcolsep}{8pt}",
            r"    \rowcolors{2}{white}{tabStripe}",
            r"    \begin{tabular}{l r r r}",
            r"      \toprule",
            r"      \rowcolor{tabHead}",
            r"      \textbf{Model} & \textbf{Speedup} & \textbf{Tasks} & \textbf{Timing} \\",
            r"      \midrule",
        ]
    )
    for lab, icon, g, thw, rhw in rows:
        L.append(rf"      {icon}\,{lab} & {g:.2f}$\times$ & {thw:.2f} & {rhw:.3f} \\")
    write("noise.tex", L + TABLE_FOOT)
    return stats


# ------------------------------------------------------------------ G.2 no-op calibration
def noop(T):
    meta = {
        r["task_id"]: r for r in csv.DictReader(open(ROOT / "data" / "tasks.csv", encoding="utf-8"))
    }
    results = defaultdict(dict)
    with (DATA / "calibration.csv").open() as f:
        for r in csv.DictReader(f):
            assert r["case"] not in results[r["task"]]
            results[r["task"]][r["case"]] = float(r["speedup"])
    assert set(results) == set(T)
    scores = [st.geometric_mean(results[t].values()) for t in T]
    allsp = [v for t in T for v in results[t].values()]

    def cells(t):
        R, n = meta[t]["rounds"], meta[t]["heldout_cases"]
        sp = list(results[t].values())
        assert len(sp) == int(n), t
        inb = sum(BAND[0] <= s <= BAND[1] for s in sp)
        return [R, n, f"{st.geometric_mean(sp):.3f}", f"{inb}/{n}"]

    cols = 4
    per = (len(T) + cols - 1) // cols
    chunks = [T[i * per : (i + 1) * per] for i in range(cols)]
    L = (
        [
            r"% Generated by scripts/make_sensitivity.py from the no-op calibration run -- do not edit by hand.",
            r"\begin{table}[H]",
            r"  \caption{No-op calibration: the unmodified baseline for each task, evaluated as a submission "
            rf"with the protocol of \cref{{sec:protocol}}. $R$: rounds. \emph{{No-op}}: task speedup (\cref{{eq:speedup}}), "
            rf"ideally 1. \emph{{Band}}: held-out cases whose speedup lies in $[{BAND[0]:.2f},{BAND[1]:.2f}]$.}}",
            r"  \label{tab:noop}",
        ]
        + TABLE_HEAD
        + [
            r"    \setlength{\tabcolsep}{2.4pt}",
            r"    \begin{tabular}{" + r" @{\hspace{9pt}} ".join(["l r r r"] * cols) + "}",
            r"      \toprule",
            r"      \rowcolor{tabHead}",
            "      "
            + " & ".join([r"\textbf{Task} & $R$ & \textbf{No-op} & \textbf{Band}"] * cols)
            + r" \\",
            r"      \midrule",
        ]
    )
    for j in range(per):
        row = []
        for ch in chunks:
            if j < len(ch):
                t = ch[j]
                c = cells(t)
                row += [
                    rf"\texttt{{{t.replace('_', chr(92) + '_')}}}",
                    str(c[0]),
                    str(c[2]),
                    str(c[3]),
                ]
            else:
                row += [""] * 4
        color = r"\rowcolor{tabStripe}" if j % 2 else ""
        L.append("      " + color + " & ".join(row) + r" \\")
    summary = (
        rf"\multicolumn{{16}}{{l}}{{All {len(scores)}/{N} tasks correct; median no-op {st.median(scores):.3f} "
        rf"(range {min(scores):.3f}--{max(scores):.3f}); {sum(BAND[0] <= s <= BAND[1] for s in allsp)}/{len(allsp)} "
        rf"cases in the band, case speedups from {min(allsp):.3f} to {max(allsp):.3f}.}} \\"
    )
    L += [r"      \midrule", "      " + summary]
    write("noop.tex", L + TABLE_FOOT)
    return True


# ------------------------------------------------------------------ G.3 tie band
def wins(S, a, b, d):
    return sum(1 / K**2 for i in range(N) for x in S[a][i] for y in S[b][i] if x > (1 + d) * y)


def tieband(S):
    labs = [lab for lab, _ in MODELS]
    gm = {m: primary(S[m]) for m in labs}
    order = sorted(labs, key=lambda m: -gm[m])
    L = (
        [
            r"% Generated by scripts/make_sensitivity.py from frozen measurements -- do not edit by hand.",
            r"\begin{table}[H]",
            r"  \caption{Pairwise comparison (\cref{eq:record}) for several tie bands $\tie$; the main text uses $\tie=5\%$. "
            r"\emph{Consistent}: model pairs in which the model with the higher Speedup also wins more tasks. "
            r"The other columns give the expected numbers of tasks won by each side.}",
            r"  \label{tab:tieband}",
        ]
        + TABLE_HEAD
        + [
            r"    \setlength{\tabcolsep}{8pt}",
            r"    \rowcolors{2}{white}{tabStripe}",
            r"    \begin{tabular}{r c c c c}",
            r"      \toprule",
            r"      \rowcolor{tabHead}",
            r"      $\tie$ & \textbf{Consistent} & \textbf{GPT : Baseline} & \textbf{MiniMax : Baseline} & \textbf{GPT : Claude} \\",
            r"      \midrule",
        ]
    )
    out = []
    for d in TIE_BANDS:
        bad = [
            (a, b)
            for a, b in itertools.combinations(order, 2)
            if wins(S, a, b, d) <= wins(S, b, a, d)
        ]
        out.append((d, bad))

        def f(a, b):
            return rf"{wins(S, a, b, d):.1f} : {wins(S, b, a, d):.1f}"

        mark = r"\,(main)" if d == 0.05 else ""
        L.append(
            rf"      {100 * d:.0f}\%{mark} & {28 - len(bad)}/28 & {f('GPT', OFFICIAL)} & {f('MiniMax', OFFICIAL)} & {f('GPT', 'Claude')} \\"
        )
    write("tieband.tex", L + TABLE_FOOT)
    return out


# ------------------------------------------------------------------ G.4 aggregation
def aggregation(S):
    labs = [lab for lab, _ in MODELS]
    icon = dict(MODELS)
    gm = {m: primary(S[m]) for m in labs}
    main_order = sorted(labs, key=lambda m: -gm[m])
    variants = [
        (r"Main (\cref{eq:gms})", lambda m: gm[m]),
        (
            r"Slower runs not clipped to $1\times$",
            lambda m: gmean([s if s > 0 else 1.0 for r in S[m] for s in r]),
        ),
        (r"Best of $K$ runs per task", lambda m: gmean([max(max(r), 1.0) for r in S[m]])),
        (r"Passing runs only", lambda m: gmean([s for r in S[m] for s in r if s > 0])),
        (
            r"Speedups capped at $100\times$",
            lambda m: gmean([min(max(s, 1.0), 100) for r in S[m] for s in r]),
        ),
        (
            r"Speedups capped at $10\times$",
            lambda m: gmean([min(max(s, 1.0), 10) for r in S[m] for s in r]),
        ),
        (r"Median over tasks", lambda m: st.median(gmean([max(s, 1.0) for s in r]) for r in S[m])),
    ]

    def tau(v):
        o = sorted(labs, key=lambda m: -v[m])
        pos = {m: i for i, m in enumerate(o)}
        return (
            sum(1 if pos[a] < pos[b] else -1 for a, b in itertools.combinations(main_order, 2)) / 28
        )

    L = (
        [
            r"% Generated by scripts/make_sensitivity.py from frozen measurements -- do not edit by hand.",
            r"\begin{table}[H]",
            r"  \caption{Model scores under alternative aggregations of the run speedups. Columns follow the order of "
            r"\cref{tab:main}; the best and second best score per row are in bold. $\tau$: Kendall rank correlation "
            r"with the main ranking.}",
            r"  \label{tab:aggregation}",
        ]
        + TABLE_HEAD
        + [
            r"    \setlength{\tabcolsep}{4.2pt}",
            r"    \rowcolors{2}{white}{tabStripe}",
            r"    \begin{tabular}{l " + "r " * len(labs) + "r}",
            r"      \toprule",
            r"      \rowcolor{tabHead}",
            r"      \textbf{Aggregation} & "
            + " & ".join(rf"{icon[m]}\,{m}" for m in main_order)
            + r" & $\tau$ \\",
            r"      \midrule",
        ]
    )
    out = []
    for name, f in variants:
        v = {m: f(m) for m in labs}
        top2 = sorted(labs, key=lambda m: -v[m])[:2]

        def fmt(x):
            return f"{x:.2f}" if x < 10 else f"{x:.1f}"

        cells = [(rf"\textbf{{{fmt(v[m])}}}" if m in top2 else fmt(v[m])) for m in main_order]
        t = tau(v)
        out.append((name, top2, t, v))
        L.append(rf"      {name} & " + " & ".join(cells) + rf" & {t:.2f} \\")
    write("aggregation.tex", L + TABLE_FOOT)
    return out


def main():
    T = tasks()
    S = real_speedups()
    if sys.argv[1:] == ["noop"]:
        noop(T)
        return
    s1 = noise(T, S)
    print(
        f"G.1: {s1['runs']} correct runs, {s1['cases']} case measurements, {s1['rounds'][0]}-{s1['rounds'][1]} rounds; "
        f"median abs. deviation of a paired ratio from its case median: median {100 * s1['dev_median']:.1f}%, "
        f"90th percentile {100 * s1['dev_p90']:.1f}%; timing half-width at most {s1['round_hw_max_pct']:.1f}% of Speedup"
    )
    noop(T)
    for d, bad in tieband(S):
        print(f"G.3: delta {100 * d:.0f}%: inconsistent {bad}")
    for name, top2, t, v in aggregation(S):
        third = sorted(v.values(), reverse=True)[2]
        print(
            f"G.4: {name}: top2 {top2}, tau {t:.2f}, second/third {sorted(v.values(), reverse=True)[1] / third:.2f}"
        )


if __name__ == "__main__":
    main()

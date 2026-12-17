# Reproducing the paper analyses

The analysis operates on the separate **results** snapshot. It calls no models, runs no candidate binaries and uses no Docker resources. Python 3.11 and NumPy are sufficient. Run commands from the repository root.

```bash
python -m pip install -r requirements/analysis.txt
python -m algoeng reproduce --source "$RESULTS_DIR" --out .algoeng/paper
```

The output directory must be new. The program copies only the allowlisted data files, stages the analysis scripts and writes the directory after every analysis succeeds. For an additional check, supply `--check-sources .algoeng/tasks` with all 51 tasks unpacked. This verifies the hashes and line locations of the generator and checker files cited in the evidence table. No source code from the dataset is executed.

## Reading the output

Paths below are relative to the selected output directory. Generated TeX files are fragments for the manuscript and use its macros. The CSV and JSON summaries can be inspected independently.

| Research question | Output | Main implementation |
| --- | --- | --- |
| What is the aggregate speedup and uncertainty? | `tables/main_results.tex`, `data/analysis/intervals.csv` | [Estimates](scripts/analyze_existing.py), [formatting](scripts/make_main_results.py) |
| Which gains repeat across attempts and inputs? | `data/evidence/cases.csv`, `trials.csv`, `repeated.csv`, `overlap.csv` | [Paired timing reconstruction](scripts/repeatability.py) |
| How do the comparisons depend on task choice? | `tables/robustness.tex`, `data/analysis/subsets.csv`, `leave_one_out.csv` | [Subsets and resampling](scripts/analyze_existing.py) |
| What changes under alternate scoring rules? | `tables/aggregation.tex`, `noise.tex`, `noop.tex`, `tieband.tex` | [Sensitivity](scripts/make_sensitivity.py) |
| How do models compare by task and pairwise? | `tables/per_task.tex`, `figures/h2h.tex`, `figures/beat.tex` | [Per task](scripts/make_pertask.py), [head to head](scripts/make_h2h.py), [baseline comparisons](scripts/make_beat.py) |
| Which source changes were identified? | `data/evidence/review_summary.json`, `matched.csv`, `figures/review_points.tex` | [Review summaries](scripts/summarize_review.py), [language checks](scripts/language_check.py) |
| Do results vary across input families? | `data/evidence/families.csv` | [Input families](scripts/input_families.py) |

[The driver](scripts/reproduce.py) runs all steps with numerical library threads set to one. Python assertions must be enabled. The task bootstrap uses 10,000 paired draws with seed 0, preserving all attempts for a sampled task. The measurement-noise sensitivity separately resamples rounds within each input. The latter conditions on the recorded tasks and submissions.

For a passing attempt, each input contributes the median over rounds of `baseline_sec / candidate_sec`. The geometric mean of these medians must agree with the recorded attempt speedup. Failed attempts remain in the denominator. The aggregate floors speedups at one. The repeated statistics use the raw attempts, including zeros, with a strict threshold at 1.05 and inclusive thresholds at 2 and 10. The every-input statistic takes the minimum within each submission before taking the median across attempts.

## What is frozen

The [input allowlist](../algoeng/bundles.py) covers the task catalog, recorded attempts, workload profiles, event counts, reporting decisions, source-paper references, paired timings, calibration, failures, costs, source audits, task checks, selected submissions, tool events, controls and language markers. See the data card in the results dataset for field definitions. Historical prices are in [cost.py](archive/cost.py).

The review labels and report-screen judgments are recorded observations. The offline pipeline recomputes their summaries. It cannot recreate the original model conversations from these tables. A manual narrative, the complete manuscript PDF and its typesetting dependencies are outside the analysis target.

## Optional archive inspection

The [archive utilities](archive/) document how to derive additional evidence if you have authorized local access to the underlying logs, submissions and baseline inventories. These private inputs are excluded from the public snapshots.

- `extract_activity.py` counts OpenCode events and checks optional reviewed estimates. Pass `--tool-events PATH` to write one row per tool call in log order. Each row contains the attempt key, sequence number, tool, status and elapsed milliseconds. Missing durations stay blank.
- `text_overlap.py` compares 12-token sequences against the paper and a decoy with `pdftotext`.
- `judge_packets.py` reads the archive manifest, submission tar files, original task descriptions and baseline inventories. It masks names, ranks changed files and excerpts the source. Exact packet reconstruction additionally requires the original baseline reference index.
- `review.py PACKET` renders the [rubric](rubric.txt) and masked prompt. With `--annotation FILE` it checks the returned JSON labels and verifies a cited substring against a visible source line. These tools keep the review local. Examine all excerpts before sharing them.
- The first pass used GPT-6.1-Sol at low reasoning effort. For each task and model the repeat index is one plus the SHA-256 of the UTF-8 string `TASK__MODEL__r` interpreted as a big-endian integer modulo three. The same reviewer saw that packet again at medium effort, without the first label. Agreement measures repeatability of the review. It does not provide an independent ground truth. The source labels have no effect on scoring.

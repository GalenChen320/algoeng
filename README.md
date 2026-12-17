# AlgoEng

**Can LLM Agents Speed Up Published Algorithm Implementations?**

[arXiv (coming soon)](#citation) · [GitHub code](https://github.com/GalenChen320/algoeng) · [Hugging Face tasks](https://huggingface.co/datasets/GalenChen430/AlgoEng) · [Experimental results](https://huggingface.co/datasets/GalenChen430/AlgoEng-Results)

[Run the analysis](analysis/README.md) · [Run an agent](docs/running.md) · [Get the datasets](docs/datasets.md) · [中文指南](docs/zh.md) · [Cite](#citation)

AlgoEng asks whether a coding agent can improve the running time of an implementation that researchers have already optimized for a published paper. Each of the **51 tasks** gives the agent a paper, the authors' code and small development inputs. The agent can tune the code, change languages or replace the algorithm. A separate verifier checks correctness and times the submission against the packaged baseline on the same held-out inputs.

![An agent edits a minimum path cover implementation. A fresh verifier checks and times the submission on eight graphs.](https://huggingface.co/datasets/GalenChen430/AlgoEng/resolve/ced4971d486656f7550a9a966beedb21ed78cf97/assets/figure-1.png)

**Figure 1.** On the minimum path cover task (`sea2024_003`), DeepSeek's first submission passed all eight tests. Its geometric mean speedup was 8.71×, yet it ran slower on one graph (0.91×) and 48.2× faster on another. [Original figure (vector PDF)](https://huggingface.co/datasets/GalenChen430/AlgoEng/resolve/ced4971d486656f7550a9a966beedb21ed78cf97/assets/figure-1.pdf)

## Benchmark

We screened 162 papers from ALENEX, SEA and the engineering track of ESA in 2024–2026. The [task catalog](https://huggingface.co/datasets/GalenChen430/AlgoEng/blob/ced4971d486656f7550a9a966beedb21ed78cf97/tasks.csv) contains 45 tasks with exact correctness checks and six with deterministic quality checks for heuristics. Together they cover **213 development inputs** and **547 held-out inputs**.

![Paper selection and distribution of the 51 tasks by venue, year, domain and number of held-out cases.](https://huggingface.co/datasets/GalenChen430/AlgoEng/resolve/ced4971d486656f7550a9a966beedb21ed78cf97/assets/figure-2.png)

**Figure 2.** The benchmark includes 13 tasks from ALENEX, 19 from ESA and 19 from SEA. Graph algorithms account for 26 tasks. Each task has 7–16 held-out inputs. [Original figure (vector PDF)](https://huggingface.co/datasets/GalenChen430/AlgoEng/resolve/ced4971d486656f7550a9a966beedb21ed78cf97/assets/figure-2.pdf)

## Results

We ran eight models in OpenCode, allowing four hours for each of three independent attempts per task. Across **1,224 attempts**, the aggregate and per-input measures favored different models.

- **GPT-6.1-Sol** recorded the highest aggregate speedup (30.22×). On 47 of 51 tasks, at least two of its three attempts achieved a geometric mean speedup of 2× or more.
- **Claude-Opus-5.5** had the highest pass rate (98.0%). Under the stricter requirement that at least two attempts each reach 2× on **every** input, Claude led with 36 tasks, followed by GPT with 34.

**Table 1. Results on 51 tasks.** Each model made 153 attempts.

| Model | Effort | Speedup [95% CI] | Pass | ≥2× | ≥10× | Mean | Every | USD |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| GPT-6.1-Sol | xhigh | **30.22×** [16.83, 53.98] | 96.1% | **90.2%** | **61.4%** | **47** | 34 | 3.69 |
| Claude-Opus-5.5 | max | 20.50× [11.96, 35.57] | **98.0%** | 83.0% | 56.2% | 43 | **36** | 22.57 |
| Kimi-K3.1-Pro | max | 6.10× [4.12, 9.28] | 88.2% | 69.3% | 32.7% | 41 | 17 | 4.85 |
| DeepSeek-V4.1-Flash | max | 6.07× [4.01, 9.46] | 90.2% | 65.4% | 31.4% | 33 | 20 | **0.41** |
| GLM-5.3 | max | 5.48× [3.44, 8.88] | 79.7% | 53.6% | 31.4% | 28 | 20 | 10.78 |
| Grok-4.7 | xhigh | 4.36× [2.88, 6.93] | 73.9% | 52.3% | 26.8% | 29 | 15 | 20.71 |
| Hy4 | high | 4.33× [3.02, 6.31] | 84.3% | 56.9% | 24.8% | 30 | 19 | 1.86 |
| MiniMax-M3.1-Flash | max | 3.62× [2.45, 5.61] | 77.1% | 46.4% | 24.8% | 22 | 15 | 0.63 |

- **Speedup** is the geometric mean across attempts, counting failures and slowdowns as 1×. This assumes we can keep the baseline after seeing the held-out results. Brackets show 95% bootstrap intervals over tasks.
- **Pass**, **≥2×** and **≥10×** are fractions of all attempts. A passing submission must satisfy the checker on every held-out input.
- **Mean** and **Every** count tasks where at least two of three attempts reached 2×. Each qualifying attempt must reach the threshold on the geometric mean across inputs (Mean) or on every input individually (Every).
- **USD** is the mean API cost per attempt at list prices, including failed attempts. It excludes the sandbox and verifier.

These comparisons apply to the packaged baselines, hardware and workloads used in the study. Eight baselines use a replacement solver. The [results dataset](https://huggingface.co/datasets/GalenChen430/AlgoEng-Results) contains the measurements, annotations and final source snapshots for all 1,224 attempts, including failures. See [how to read the score](#how-to-read-the-score) for the timing protocol.

## Start here

Run commands from the checkout root. The first check uses only Python 3.11+ and the standard library. It exercises archive verification, failure handling, scoring and review checks with temporary fixtures.

```bash
python3 -m unittest discover -s tests
python3 -m algoeng --help
```

This repository contains the code and documentation. The [task dataset](https://huggingface.co/datasets/GalenChen430/AlgoEng) supplies the environments, generators, inputs and verification tools. The [results dataset](https://huggingface.co/datasets/GalenChen430/AlgoEng-Results) supplies the 18 CSV files for offline analysis and a separate archive for each submission.

### Recompute the paper tables

For a [direct download from Hugging Face](docs/datasets.md#hugging-face), only the 18 CSV files and their manifest are needed. If you already have a local results snapshot, set `RESULTS_DIR` to the directory containing its `manifest.json`. This path runs offline without Docker, API keys or task downloads.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements/analysis.txt
python -m algoeng reproduce --source "$RESULTS_DIR"
```

Open `.algoeng/analysis/tables/main_results.tex` and `.algoeng/analysis/data/analysis/intervals.csv`. The [analysis guide](analysis/README.md) maps the other tables and figure inputs to their scripts and describes the statistical checks.

### Try the pipeline on a small task

Set `TASKS_DIR` to the **external task dataset** directory. The synthetic prime-counting task has no paper dependency. Keep it in `.algoeng/smoke` so it stays separate from benchmark runs. Preparing a task only verifies and extracts files.

```bash
python3 -m algoeng list --source "$TASKS_DIR"
python3 -m algoeng prepare smoke_001 --source "$TASKS_DIR" --tasks-dir .algoeng/smoke
python3 -m algoeng verify smoke_001 --source "$TASKS_DIR" --tasks-dir .algoeng/smoke
```

For Hugging Face, install [the Hub dependency](requirements/hub.txt), set `TASKS_REPO=GalenChen430/AlgoEng`, copy the full dataset commit SHA into `TASKS_SHA` and replace `--source "$TASKS_DIR"` with `--repo-id "$TASKS_REPO" --revision "$TASKS_SHA"`. The [dataset guide](docs/datasets.md) describes the same option for results, how to supply source PDFs, and which files are downloaded.

[Continue to the execution guide](docs/running.md) for Linux, Docker, Harbor, a no-model run, OpenCode configuration, frozen-submission evaluation and scoring.

## How to read the score

1. The agent receives a source tree, build and run scripts, a paper and development inputs. The verifier keeps the held-out inputs, answers and checker outside the agent workspace.
2. Each round measures the baseline and candidate back to back, in that order. Each input gets the median of its paired baseline-to-candidate wall-time ratios.
3. A successful attempt gets the geometric mean across inputs. A failed attempt gets zero. The aggregate score takes the geometric mean over all attempts after flooring each at one, which models keeping the baseline whenever the candidate fails or runs slower.
4. A repeated **2× on every input** requires at least two of three attempts to reach 2× on their own slowest relative input. Different attempts cannot supply the qualifying speedup for different inputs.

The [scoring implementation](harness/score.py) reports both the aggregate and repeated gains. The [paper analysis](analysis/scripts/repeatability.py) reconstructs them from the archived timing pairs.

## Repository guide

| Path | Purpose |
| --- | --- |
| [algoeng/](algoeng/) | Dataset selection, integrity checks and offline reproduction |
| [harness/](harness/) | Harbor integration, container resource management, agent drivers, verification and scoring |
| [analysis/](analysis/) | Statistical analyses, LaTeX fragment generation and source-review methods |
| [tools/](tools/) | Pinned OpenCode installer, dataset packaging and release checks |
| [tests/](tests/) and [harness/tests/](harness/tests/) | Local tests with temporary data and mocked upstream services |

## License and contributions

The original code in this repository is released under the [MIT License](LICENSE). Dependencies, datasets, papers and upstream implementations have their own terms. Consult the task catalog to credit the original authors. See [contributing](CONTRIBUTING.md) and [security](SECURITY.md) before running untrusted code or sharing logs.

## Citation

[Machine-readable citation](CITATION.cff)

```bibtex
@misc{algoeng2026,
  title = {{AlgoEng}: Can {LLM} Agents Speed Up Published Algorithm Implementations?},
  year  = {2026},
  url   = {https://huggingface.co/datasets/GalenChen430/AlgoEng},
  note  = {Manuscript}
}
```

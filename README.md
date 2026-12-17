# AlgoEng

**Can LLM Agents Speed Up Published Algorithm Implementations?**

[Run the analysis](analysis/README.md) · [Run an agent](docs/running.md) · [Get the datasets](docs/datasets.md) · [中文指南](docs/zh.md) · [Cite](CITATION.cff)

AlgoEng asks a coding agent to make an implementation from a published algorithm engineering paper run faster. The agent can change the algorithm, data structures or language. A separate verifier checks the output and times the candidate against a fresh copy of the packaged baseline on the same inputs.

| Benchmark | Scope |
| --- | --- |
| Source papers | 51 tasks from ALENEX, SEA and the ESA engineering track, 2024–2026 |
| Correctness | 45 exact problems and 6 deterministic heuristics |
| Inputs | 213 development cases and 547 held-out cases |
| Study design | 8 models × 51 tasks × 3 attempts, up to 4 hours per attempt |

The comparison is specific to each packaged implementation, build, input set and machine. Eight tasks use a replacement solver. The study asks whether an agent can improve expert-written code. It does not establish a global performance record for the underlying problem.

## Start here

Run commands from the checkout root. The first check uses only Python 3.11+ and the standard library. It exercises archive verification, failure handling, scoring and review checks with temporary fixtures.

```bash
python3 -m unittest discover -s tests
python3 -m algoeng --help
```

**Release layout.** This repository contains the code. The [task dataset](https://huggingface.co/datasets/GalenChen430/AlgoEng) contains task descriptions, environments, generators, checkers, development inputs and held-out tests. The results dataset contains the measurements and annotations used in the paper. The task dataset is public. The separate results dataset is pending release.

### Recompute the paper tables

With the results snapshot available locally, set `RESULTS_DIR` to the directory containing its `manifest.json`. This path runs offline without Docker, API keys or task downloads.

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

## Citation

```bibtex
@misc{algoeng2026,
  title  = {{AlgoEng}: Can {LLM} Agents Speed Up Published Algorithm Implementations?},
  year   = {2026},
  note   = {Manuscript}
}
```

## License and contributions

The original code in this repository is released under the [MIT License](LICENSE). Dependencies, datasets, papers and upstream implementations have their own terms. Consult the task catalog to credit the original authors. See [contributing](CONTRIBUTING.md) and [security](SECURITY.md) before running untrusted code or sharing logs.

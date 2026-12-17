# Datasets and integrity

Commands take either a local directory containing `manifest.json` or an explicit Hugging Face dataset ID and full 40-character commit SHA. The task and result snapshots have separate IDs and manifests. Both the [task dataset](https://huggingface.co/datasets/GalenChen430/AlgoEng) and the [results dataset](https://huggingface.co/datasets/GalenChen430/AlgoEng-Results) are public. No command guesses a dataset name or falls back to a moving branch.

## Local layout

```text
TASKS_DIR/
  manifest.json
  tasks.csv
  archives/
    <task_id>.zip
  smoke/
    smoke_001.zip
RESULTS_DIR/
  manifest.json
  tasks.csv
  analysis/
    runs.csv
    ...
  evidence/
    pairs.csv
    ...
  provenance.json
  submissions/<model>/<task>/trial_<trial>.tar.gz
PAPERS_DIR/
  <task_id>.pdf
```

`TASKS_DIR` points to the compressed dataset. `.algoeng/tasks` holds unpacked tasks. The two directories serve different purposes. Supply PDFs from an authorized local source. The task catalog lists original titles, publication DOIs, upstream repositories, revision identifiers and declared resources. The manifest records the size and SHA-256 of each expected PDF. Alternate PDF editions may differ byte for byte. The original benchmark requires the matching edition.

```bash
python -m algoeng list --source "$TASKS_DIR"
python -m algoeng prepare "$TASK_ID" --source "$TASKS_DIR" --papers-dir "$PAPERS_DIR"
python -m algoeng verify "$TASK_ID" --source "$TASKS_DIR"
```

Choose `TASK_ID` from the list. Pass multiple IDs in one call or use `--all` for all 51 paper tasks. Prepare `smoke_001` separately with `--tasks-dir .algoeng/smoke` to keep it out of benchmark runs. The loader also accepts the original release that stored this ZIP in `archives/`. The full task tree needs about 32 GiB before accounting for compressed downloads, Docker images, temporary files and jobs.

To inspect task sources without a PDF, use an independent directory.

```bash
python -m algoeng prepare "$TASK_ID" --source "$TASKS_DIR" \
  --without-papers --tasks-dir .algoeng/inspect
```

Inspection trees are incomplete. Full verification and prebuilding require the paper. To complete an inspection tree, run the regular preparation command in a fresh directory. The default output is excluded from Git.

## Hugging Face

Install `python -m pip install -r requirements/hub.txt`. The example below resolves the task dataset revision once. Save the printed SHA for future runs.

```bash
export TASKS_REPO=GalenChen430/AlgoEng
TASKS_SHA=$(python -c 'import os; from huggingface_hub import HfApi; print(HfApi().dataset_info(os.environ["TASKS_REPO"]).sha)')
echo "$TASKS_SHA"
python -m algoeng list --repo-id "$TASKS_REPO" --revision "$TASKS_SHA"
python -m algoeng prepare smoke_001 --tasks-dir .algoeng/smoke \
  --repo-id "$TASKS_REPO" --revision "$TASKS_SHA"
python -m algoeng prepare "$TASK_ID" --papers-dir "$PAPERS_DIR" \
  --repo-id "$TASKS_REPO" --revision "$TASKS_SHA"
```

Use the following [results revision](https://huggingface.co/datasets/GalenChen430/AlgoEng-Results/tree/4d9fec68f10775327365a4ebb29748bac61ba5e3) to reproduce the paper tables. Only the 18 CSV files and `manifest.json` are downloaded. The `submissions/` archives and `provenance.json` are optional for source inspection.

```bash
python -m pip install -r requirements/analysis.txt -r requirements/hub.txt
RESULTS_REPO=GalenChen430/AlgoEng-Results
RESULTS_SHA=4d9fec68f10775327365a4ebb29748bac61ba5e3
python -m algoeng reproduce --repo-id "$RESULTS_REPO" --revision "$RESULTS_SHA" \
  --out .algoeng/hub-analysis
```

This revision includes 176,047 tool calls from all 1,224 attempts in `evidence/tool_events.csv`. Join it to `analysis/activity.csv` on `task`, `model` and `trial`. The loader also accepts the original results snapshot, which includes tool events for five case studies. Both snapshots reproduce the same paper tables.

Listing fetches only the task manifest and catalog. Preparation fetches the manifest and one ZIP per selected task. Reproduction reads only the results dataset. Hub downloads use the normal Hub cache. The CLI never uploads files or executes downloaded dataset scripts.

## What is verified

[Release pins](../algoeng/release.py) identify the exact manifest bytes. The code checks every requested file against its size and SHA-256. Archive extraction checks the complete member list, regular-file type, relative paths and individual contents, then restores executable bits. It stages each task in a temporary directory before moving it into place. Existing destinations are preserved. If a later task fails, the earlier completed tasks remain usable.

A mismatched manifest usually indicates the wrong dataset or release. Use the code and dataset revisions published together. A hash establishes identity with the recorded bytes. Review the contents and use isolated infrastructure before executing a build or submission.

## Rebuilding a task's inputs

The external task contains its original `generator/` code, including input construction, seeds and task-specific validation. Read its `generate.sh` and notes in a disposable copy of the unpacked task. Generators can build images, run baselines and replace input and answer directories. After generation, `verify` can detect differences from the archived bytes. Replaying the study uses the verified archive directly.

Maintainers can find the packaging procedure in [release instructions](release.md).

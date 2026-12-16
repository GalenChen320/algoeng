# Contributing

Keep changes focused. For a timing or scoring change, describe which quantity changes, give a small synthetic test and explain how the old and new numbers should be interpreted. For task issues, include the task ID, dataset revision and a minimal description. Keep held-out cases, answers and source PDFs in the dataset workflow.

Run these checks from a Linux checkout. The first group needs Python 3.11+ and Git. The second group uses the Python 3.12 environment from the [execution guide](docs/running.md).

```bash
python -m unittest discover -s tests
python tools/check_release.py
bash -n harness/run.sh && bash -n harness/agent_run.sh
```

```bash
LITELLM_LOCAL_MODEL_COST_MAP=True PYTHONPATH=harness python -m unittest discover -s harness/tests
ALGOENG_ENV_FILE=.env.example bash harness/agent_run.sh --dry-run --job-name check
```

Use `ruff check` and `ruff format --check` for style. The release check reads the Git index, so stage intended changes first. Use relative documentation links. Keep new datasets and all job artifacts outside the source tree or under `.algoeng/`.

Do not attach API keys, prompts, transcripts, payloads or full logs to issues. Security-sensitive findings should follow [SECURITY.md](SECURITY.md).

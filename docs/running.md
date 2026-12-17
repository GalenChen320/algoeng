# Running a new evaluation

Use a dedicated Linux x86-64 machine with Docker Engine, the Docker Compose plugin, Bash, `taskset`, `flock` and Python 3.12. Run commands from the repository root. Read [security guidance](../SECURITY.md) first. Build steps fetch third-party packages and upstream code. An agent job can incur significant inference charges.

## 1. Set up the runner

```bash
python3.12 -m venv .venv-run
. .venv-run/bin/activate
python -m pip install -r requirements/linux-py312.txt
python -m pip check
export LITELLM_LOCAL_MODEL_COST_MAP=True
PYTHONPATH=harness python -m unittest discover -s harness/tests
ALGOENG_ENV_FILE=.env.example bash harness/agent_run.sh --dry-run --job-name plan
```

The version snapshot targets Linux and Python 3.12. [Direct dependencies](../requirements/harness.txt) are also listed separately. The dry run parses the configuration and prints the Harbor arguments. It starts no services or containers and consumes no model credits.

## 2. Check the pipeline without a model

Use the local or [Hub dataset workflow](datasets.md). Skip the first command if the smoke task is already prepared.

```bash
python -m algoeng prepare smoke_001 --source "$TASKS_DIR" --tasks-dir .algoeng/smoke
python -m algoeng verify smoke_001 --source "$TASKS_DIR" --tasks-dir .algoeng/smoke
python harness/prebuild.py --tasks-dir .algoeng/smoke -j 1 smoke_001
ALGOENG_TASKS_DIR=.algoeng/smoke bash harness/run.sh -a nop -i '*smoke_001' --job-name smoke-nop
python harness/analyze.py .algoeng/runs/smoke-nop --cases
```

The `nop` agent leaves the original implementation in place. The verifier checks the answers and measures both copies. Expect natural timing variation around parity. This smoke task is only a pipeline check.

The default host CPU is logical CPU 0. Set `ALGOENG_HOST_CPUS` to an available logical CPU or a range on your machine. A physical core containing a listed CPU is excluded from the sandbox pool. Check capacity with the following command.

```bash
PYTHONPATH=harness python -m algoeng_harness.cpus slots --host-cpus 0
```

Each concurrent sandbox needs a free physical core. A sandbox receives that core's available SMT siblings with a quota of one CPU. The task harness pins the solver inside its sandbox. Some baselines require two visible SMT siblings. The default memory budget is host RAM minus 8 GiB, and the sandbox reserves the task's declared limit. Use a machine with headroom for the largest selected task and the Docker daemon.

CPU leases coordinate cooperating jobs. The wrapper pins its own launcher and containers, leaving host services, other users and system CPU policy unchanged. Avoid simultaneous builds and unrelated workloads during measurement. Record the CPU model, SMT topology, available memory, Docker image ID, concurrency and task revision with a new result.

## 3. Configure OpenCode

```bash
python tools/install_opencode.py
cp .env.example .env
chmod 600 .env
```

The installer checks the pinned npm archive SHA-512 and binary SHA-256 before installation. With an existing download use `--tarball PATH`. An existing binary can be selected with `ALGOENG_OPENCODE_BINARY`. The driver checks its version locally and inside the sandbox.

Edit `.env`. Values are parsed as data without shell expansion. The file supplies the API key and overrides matching `ALGOENG_` variables for `agent_run.sh`. The lower-level `run.sh` reads the process environment directly.

| Setting | Meaning |
| --- | --- |
| `ALGOENG_API_BASE` | HTTPS root of a compatible API before `/v1`. Localhost HTTP is permitted for a local upstream. |
| `ALGOENG_API_KEY` | Host-side bearer token. Use a limited-budget credential. |
| `ALGOENG_MODEL` and limits | Choose a profile in [models.json](../harness/models.json). Set `ALGOENG_HARNESS`, `ALGOENG_HARNESS_VERSION`, `ALGOENG_CONTEXT_WINDOW`, `ALGOENG_MAX_OUTPUT_TOKENS` and `ALGOENG_REASONING_EFFORT` to the corresponding values. |
| `ALGOENG_PROXY_HOST` | Private IPv4 address on the host reachable from the isolated Docker network. The sample loopback address is for planning only. |
| `ALGOENG_PROXY_ALLOW_FROM` | Comma-separated private source CIDRs of the dedicated sandbox network. Use the narrowest reachable ranges. The proxy also allows its own bind address for health checks. |
| `ALGOENG_PROXY_PORT` | Unused port on the private interface. Default 8800. |
| `ALGOENG_PROXY_CONCURRENCY`, `ALGOENG_PROXY_RPM` | Upstream request cap and requests per minute. Account for retries and provider quotas. |
| `ALGOENG_N_CONCURRENT` | Trial concurrency. Defaults to 1 and is capped by available cores and a maximum of 50. |
| `ALGOENG_EVALUATION_MODE` | `immediate` runs the separate verifier after each attempt. `deferred` freezes submissions for later evaluation. |

The public proxy uses bearer authentication with the Responses endpoint for the GPT profile and Chat Completions for the remaining OpenCode profiles. Availability, reasoning parameters and output limits depend on the service. The supplied profile values describe the study. The portable runner omits deployment-specific routing and account-affinity features. Repeating model inference does not guarantee identical submissions or timings.

## 4. Run a selected task

Set `TASK_ID`, `TASKS_DIR` and `PAPERS_DIR` as described in [the dataset guide](datasets.md). Review the unpacked Dockerfile and scripts before the image build. The prebuild step tags images by the content of the task environment. A changed upstream dependency can still affect a clean rebuild.

```bash
python -m algoeng prepare "$TASK_ID" --source "$TASKS_DIR" --papers-dir "$PAPERS_DIR"
python -m algoeng verify "$TASK_ID" --source "$TASKS_DIR"
python harness/prebuild.py -j 1 "$TASK_ID"
bash harness/agent_run.sh --dry-run --job-name attempt-1 -i "*$TASK_ID"
```

**The following command calls the configured model.** One benchmark attempt can use up to four hours of agent time, plus verification. Each job needs a fresh name. Confirm the task filter and budget first.

```bash
bash harness/agent_run.sh --job-name attempt-1 -i "*$TASK_ID"
python harness/analyze.py .algoeng/runs/attempt-1 --agent --cases
python harness/score.py .algoeng/runs/attempt-1 --task "$TASK_ID" --attempts 1
```

For three independent attempts with one model, repeat the launch with `attempt-2` and `attempt-3`. Score the balanced set together.

```bash
python harness/score.py .algoeng/runs/attempt-{1,2,3} --task "$TASK_ID"
```

For the complete design, use a fresh task directory containing the 51 benchmark tasks only. Prepare with `--all`, prebuild all images before measurement and run three independent jobs for each of the eight model profiles. Omitting `-i` selects every prepared task, including the smoke task if present. Use distinct job names for each model. Omit `--task` in the scorer to enforce 51-task coverage. Each scoring call should contain one model and identical settings.

## 5. Evaluate frozen submissions

Both modes archive the captured workspace and reference an immutable task object. Keep the job tree, `.algoeng/runs/.task-store` and exact Docker image together. For deferred mode, choose a new job name in step 4 with `ALGOENG_EVALUATION_MODE=deferred` and run the following against that job.

```bash
python harness/evaluate.py .algoeng/runs/deferred-1 --check
python harness/evaluate.py .algoeng/runs/deferred-1 --expected-trials 1 \
  --output .algoeng/evaluations/batch-1 --concurrency 1 --host-cpus 0
python harness/score.py .algoeng/evaluations/batch-1 --task "$TASK_ID" --attempts 1
```

`--check` validates the submission and checks for the saved image. Replay uses no model service. It requires the recorded local Docker image ID. Keep evaluation output outside the source job tree. Pending or incomplete evaluations must be resolved before reporting a score. Avoid overwriting prior evidence when changing round counts or settings.

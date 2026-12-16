#!/usr/bin/env bash
# Per-container affinity only. This script never changes host services or global CPU settings.
set -euo pipefail
umask 077
HERE="$(cd "$(dirname "$0")" && pwd)"
TASKS_DIR="${ALGOENG_TASKS_DIR:-$(dirname "$HERE")/.algoeng/tasks}"
JOBS_DIR="${ALGOENG_JOBS_DIR:-$(dirname "$HERE")/.algoeng/runs}"
HOST_CPUS="${ALGOENG_HOST_CPUS:-0}"
HARBOR="${HARBOR:-$(command -v harbor || true)}"
[ -x "$HARBOR" ] || { echo "Install requirements/harness.txt and activate the environment." >&2; exit 2; }
PY="$(dirname "$HARBOR")/python"
[ -x "$PY" ] || PY=python3
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
SLOTS="$("$PY" -m algoeng_harness.cpus slots --host-cpus "$HOST_CPUS")"
N="${ALGOENG_N_CONCURRENT:-1}"
if ! [[ "$N" =~ ^[1-9][0-9]?$ ]] || (( N > 50 || SLOTS < 1 )); then
    echo "Select 1 to 50 trials and leave at least one allocatable physical core." >&2
    exit 2
fi
if [ "$N" -gt "$SLOTS" ]; then
    echo "run.sh: ALGOENG_N_CONCURRENT=$N > $SLOTS allocatable cores, using $SLOTS" >&2
    N="$SLOTS"
fi
EVALUATION_MODE="${ALGOENG_EVALUATION_MODE:-immediate}"
case "$EVALUATION_MODE" in
    deferred) VERIFICATION_ARGS=(--disable-verification) ;;
    immediate) VERIFICATION_ARGS=() ;;
    *) echo "run.sh: ALGOENG_EVALUATION_MODE must be deferred or immediate" >&2; exit 2 ;;
esac
for a in "$@"; do
    case "$a" in
        --disable-verification|--disable-verification=*|--enable-verification|--enable-verification=*)
            echo "run.sh: use ALGOENG_EVALUATION_MODE=deferred or immediate instead" >&2; exit 2 ;;
        -n|--n-concurrent|--n-concurrent=*|-e|--env|--env=*|--verifier|--verifier=*)
            echo "run.sh: do not pass $a; use ALGOENG_N_CONCURRENT / edit run.sh" >&2; exit 2 ;;
        -o|--jobs-dir|--jobs-dir=*|-p|--path|--path=*)
            echo "run.sh: do not pass $a; use ALGOENG_JOBS_DIR or ALGOENG_TASKS_DIR" >&2; exit 2 ;;
    esac
done

# Workspaces may contain thousands of artifacts and nested .git directories.
# Allow an explicitly ignored location such as runs/, but never track experiment output.
mkdir -p "$JOBS_DIR"
JOBS_DIR="$(cd "$JOBS_DIR" && pwd)"
if top="$(git -C "$JOBS_DIR" rev-parse --show-toplevel 2>/dev/null)"; then
    if ! git -C "$top" check-ignore -q -- "$JOBS_DIR"; then
        echo "run.sh: ALGOENG_JOBS_DIR=$JOBS_DIR must be git-ignored or outside a repository" >&2
        exit 2
    fi
fi

JOB_NAME=""
PREVIOUS_ARG=""
for a in "$@"; do
    if [ "$PREVIOUS_ARG" = "--job-name" ]; then JOB_NAME="$a"; fi
    case "$a" in --job-name=*) JOB_NAME="${a#--job-name=}" ;; esac
    PREVIOUS_ARG="$a"
done
if [ -n "$JOB_NAME" ]; then
    case "$JOB_NAME" in */*|.|..) echo "run.sh: invalid job name" >&2; exit 2 ;; esac
    exec 9>"$JOBS_DIR/.$JOB_NAME.writer.lock"
    flock -n 9 || { echo "run.sh: job is running or being migrated" >&2; exit 2; }
    if [ -f "$JOBS_DIR/$JOB_NAME/migration.json" ]; then
        echo "run.sh: migrated job is immutable; use a new job name" >&2; exit 2
    fi
fi

EXTRA_EK=()
MEM_EST="${ALGOENG_MEM_ESTIMATES:-}"
if [ -n "$MEM_EST" ] && [ -f "$MEM_EST" ]; then
    EXTRA_EK+=(--ek "mem_estimates=$MEM_EST")
else
    MEM_EST="(none: declared memory_mb)"
fi
# A trial waiting for a free core / memory blocks inside environment start(), which Harbor
# bounds by the task's build_timeout_sec (1800 s) * this multiplier.
START_MULT="${ALGOENG_START_TIMEOUT_MULT:-4}"
ACQ_TIMEOUT="$("$PY" -c "import sys; print(int(1800 * float(sys.argv[1]) - 300))" "$START_MULT")"

echo "run.sh: tasks=$TASKS_DIR jobs=$JOBS_DIR host_cpus=$HOST_CPUS cores=$SLOTS n_concurrent=$N" \
     "mem_estimates=$MEM_EST start_timeout_mult=$START_MULT evaluation_mode=$EVALUATION_MODE" >&2
exec taskset -c "$HOST_CPUS" "$HARBOR" run \
    -p "$TASKS_DIR" \
    -o "$JOBS_DIR" \
    -e algoeng_harness.environment:PinnedDockerEnvironment \
    --ek "host_cpus=$HOST_CPUS" \
    --ek "acquire_timeout_sec=$ACQ_TIMEOUT" \
    --ek "freeze_submission=true" \
    "${EXTRA_EK[@]}" \
    --environment-build-timeout-multiplier "$START_MULT" \
    --verifier algoeng_harness.verifier:AlgoEngVerifier \
    "${VERIFICATION_ARGS[@]}" \
    -n "$N" \
    "$@"

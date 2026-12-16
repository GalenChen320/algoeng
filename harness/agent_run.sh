#!/usr/bin/env bash
# Run from the activated Harbor environment. All secrets stay in the host proxy.
set -euo pipefail
umask 077
HERE="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
exec "${ALGOENG_PYTHON:-python3}" -m algoeng_harness.launch "$@"

"""Recompute the manuscript analyses locally from frozen CSVs."""

import os
import subprocess
import sys
from pathlib import Path


def main():
    base = Path(__file__).resolve().parents[1]
    programs = [
        "analyze_existing",
        "analysis_tables",
        "repeatability",
        "input_families",
        "language_check",
        "summarize_review",
        "make_main_results",
        "extra_tables",
        "review_plot",
        "make_task_table",
        "make_h2h",
        "make_beat",
        "make_pertask",
        "make_sensitivity",
    ]
    env = dict(
        os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1"
    )
    for name in programs:
        print("Running", name, flush=True)
        subprocess.run(
            [sys.executable, str(base / "scripts" / (name + ".py"))], check=True, cwd=base, env=env
        )
    print("Analysis complete.")


if __name__ == "__main__":
    main()

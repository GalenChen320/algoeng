"""Run the statistical analysis on a checked snapshot in a fresh directory."""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .bundles import RESULT_FILES
from .dataset import ROOT, staging, verify


def check_sources(data: Path, tasks: Path):
    """Match the cited source lines to the exact generator and judge files."""
    with (data / "evidence/checks.csv").open(newline="", encoding="utf-8") as f:
        checks = list(csv.DictReader(f))
    if len({r["task"] for r in checks}) != len(checks) or len(checks) != 51:
        raise ValueError("Expected one source record per task")
    for row in checks:
        for key in ("generator", "judge"):
            name, _, lines = row[key].partition(":")
            path = tasks / row["task"] / name
            raw = path.read_bytes()
            if (
                not 1 <= int(lines) <= len(raw.splitlines())
                or hashlib.sha256(raw).hexdigest() != row[key + "_sha256"]
            ):
                raise ValueError(f"Source digest mismatch for {path}")
    print(f"Verified generator and judge references for {len(checks)} tasks")


def reproduce(ds, target, *, tasks=None):
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
        raise ValueError("Enable Python assertions to run the analysis")
    if set(ds.index["files"]) != set(RESULT_FILES):
        raise ValueError("Unexpected analysis input list")
    with staging(target) as stage:
        data = stage / "data"
        for name in RESULT_FILES:
            dest = data / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ds.get(name), dest)
            verify(dest, ds.index["files"][name])
        if tasks:
            check_sources(data, tasks)
        for sub in ("tables", "figures"):
            (stage / sub).mkdir()
        shutil.copytree(
            ROOT / "analysis/scripts",
            stage / "scripts",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        (stage / "manifest.json").write_text(json.dumps(ds.index, indent=2, sort_keys=True) + "\n")
        subprocess.run([sys.executable, "-B", "scripts/reproduce.py"], cwd=stage, check=True)
    print(f"Analysis written to {target}")

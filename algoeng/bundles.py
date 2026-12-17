"""Assemble immutable dataset snapshots from an explicit set of local inputs."""

import csv
import hashlib
import json
import shutil
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

RESULT_FILES = (
    "tasks.csv",
    *(
        f"analysis/{k}.csv"
        for k in ("runs", "profiles", "activity", "report_screen", "paper_evidence")
    ),
    *(
        f"evidence/{k}.csv"
        for k in (
            "pairs",
            "calibration",
            "failures",
            "billing",
            "checks",
            "audit",
            "repeat",
            "paper_overlap",
            "controls",
            "selected",
            "tool_events",
            "language_markers",
        )
    ),
)
PAPER = "environment/paper.pdf"
SMOKE = "smoke_001"


def archive_path(name: str) -> str:
    directory = "smoke" if name == SMOKE else "archives"
    return f"{directory}/{name}.zip"


def digest(path: Path):
    with path.open("rb") as f:
        return {
            "bytes": path.stat().st_size,
            "sha256": hashlib.file_digest(f, "sha256").hexdigest(),
        }


def write_manifest(root, kind, files, tasks=None):
    payload = {"schema": 1, "kind": kind, "files": files}
    if tasks is not None:
        payload["tasks"] = tasks
    path = root / "manifest.json"
    path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(kind, digest(path)["sha256"], flush=True)


def export_results(source: Path, out: Path):
    files = {}
    out.mkdir(parents=True, exist_ok=False)
    for name in RESULT_FILES:
        path = source / name
        if path.is_symlink() or not path.resolve().is_relative_to(source.resolve()):
            raise ValueError(f"Unexpected link in {name}")
        dest = out / name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, dest)
        files[name] = digest(dest)
    write_manifest(out, "results", files)


def archive_task(source: Path, out: Path, papers: Path):
    name = source.name
    archive = out / archive_path(name)
    archive.parent.mkdir(exist_ok=True)
    members = {}
    excluded = {".git", ".env", "__pycache__", ".DS_Store", ".venv", ".cache"}
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as z:
        for p in sorted(source.rglob("*")):
            key = p.relative_to(source).as_posix()
            if p.is_symlink() or any(
                s in excluded or s.startswith(".env.") for s in p.relative_to(source).parts
            ):
                raise ValueError(f"Unexpected task file {name}/{key}")
            if p.is_dir():
                continue
            if not p.is_file() or key.split("/")[0] not in {
                "instruction.md",
                "task.toml",
                "environment",
                "tests",
                "generator",
            }:
                raise ValueError(f"Unexpected task entry {name}/{key}")
            if key == PAPER:
                target = papers / (name + ".pdf")
                shutil.copyfile(p, target)
                members[key] = digest(target)
                continue
            mode = 0o755 if p.stat().st_mode & 0o111 else 0o644
            info = ZipInfo(key)
            info.create_system = 3
            info.compress_type = ZIP_DEFLATED
            info.external_attr = (stat.S_IFREG | mode) << 16
            info.file_size = p.stat().st_size
            h = hashlib.sha256()
            with p.open("rb") as src, z.open(info, "w") as dst:
                for chunk in iter(lambda: src.read(1024 * 1024), b""):
                    h.update(chunk)
                    dst.write(chunk)
            members[key] = {"bytes": info.file_size, "sha256": h.hexdigest(), "mode": mode}
    if name != SMOKE and PAPER not in members:
        raise ValueError(f"Missing paper for {name}")
    print(name, archive.stat().st_size, flush=True)
    return name, digest(archive), members


def export_tasks(tasks: Path, smoke: Path, catalog: Path, out: Path, papers: Path, jobs: int):
    if not 1 <= jobs <= 50:
        raise ValueError("Choose between 1 and 50 workers")
    with catalog.open(encoding="utf-8", newline="") as f:
        names = [r["task_id"] for r in csv.DictReader(f)]
    if len(names) != 51 or set(names) != {p.name for p in tasks.iterdir() if p.is_dir()}:
        raise ValueError("Expected the 51 task directories from the catalog")
    if smoke.name != SMOKE or not smoke.is_dir():
        raise ValueError("Check the path to the smoke task")
    if papers.resolve().is_relative_to(out.resolve()):
        raise ValueError("Keep the private PDF cache outside the dataset")
    out.mkdir(parents=True, exist_ok=False)
    papers.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(catalog, out / "tasks.csv")
    files = {"tasks.csv": digest(out / "tasks.csv")}
    members = {}
    with ThreadPoolExecutor(jobs) as pool:
        work = [
            pool.submit(archive_task, p, out, papers) for p in [smoke, *(tasks / n for n in names)]
        ]
        for future in work:
            name, file_spec, task = future.result()
            members[name] = task
            files[archive_path(name)] = file_spec
    write_manifest(out, "tasks", files, members)

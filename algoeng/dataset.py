"""Resolve a local dataset or an immutable Hub revision and verify all reads."""

import hashlib
import json
import re
import shutil
import tempfile
import tomllib
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from .bundles import PAPER, SMOKE, archive_path, digest
from .release import LEGACY_RESULTS_SHA256, LEGACY_TASKS_SHA256, MANIFEST_SHA256

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".algoeng"


def relative(name: str) -> str:
    p = PurePosixPath(name)
    if (
        not name
        or p.is_absolute()
        or str(p) != name
        or ".." in p.parts
        or name == "."
        or any(ch in name for ch in ("\\", ":", "\0"))
    ):
        raise ValueError(f"Unsafe release path {name!r}")
    return name


def verify(path: Path, spec):
    if not path.is_file():
        raise FileNotFoundError(f"Missing file {path}")
    if path.stat().st_size != spec["bytes"] or digest(path)["sha256"] != spec["sha256"]:
        raise ValueError(f"Size or SHA-256 mismatch for {path}")
    return path


class Dataset:
    def __init__(self, kind, *, source=None, repo_id=None, revision=None):
        if bool(source) == bool(repo_id):
            raise ValueError("Supply one of --source or --repo-id")
        if source and revision:
            raise ValueError("--revision applies only to --repo-id")
        if repo_id and not re.fullmatch("[0-9a-f]{40}", revision or ""):
            raise ValueError("Supply the full 40-character dataset commit SHA via --revision")
        self.source = Path(source).resolve() if source else None
        self.repo_id, self.revision = repo_id, revision
        raw = self.fetch("manifest.json").read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        self.legacy_tasks = kind == "tasks" and checksum == LEGACY_TASKS_SHA256
        legacy_results = kind == "results" and checksum == LEGACY_RESULTS_SHA256
        if checksum != MANIFEST_SHA256[kind] and not (self.legacy_tasks or legacy_results):
            raise ValueError(f"Unrecognized {kind} manifest. Check the dataset and code releases.")
        self.index = json.loads(raw)
        if self.index["kind"] != kind or self.index["schema"] != 1:
            raise ValueError("Wrong dataset type or schema")

    def fetch(self, name):
        relative(name)
        if self.source:
            path = self.source / name
            if not path.resolve().is_relative_to(self.source):
                raise ValueError(f"Unexpected symlink for {name}")
            return path
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError("Install requirements/hub.txt for remote downloads") from exc
        return Path(
            hf_hub_download(
                repo_id=self.repo_id, repo_type="dataset", filename=name, revision=self.revision
            )
        )

    def get(self, name):
        spec = self.index["files"][name]
        return verify(self.fetch(name), spec)

    def archive_name(self, task):
        if task == SMOKE and self.legacy_tasks:
            return f"archives/{SMOKE}.zip"
        return archive_path(task)


@contextmanager
def staging(target: Path):
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"{target} already exists. Choose a new directory.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=target.parent) as tmp:
        stage = Path(tmp) / "content"
        stage.mkdir()
        yield stage
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        stage.rename(target)


def unpack(archive, dest, files):
    expected = {name: spec for name, spec in files.items() if name != PAPER}
    with ZipFile(archive) as z:
        if len(z.namelist()) != len(expected) or set(z.namelist()) != set(expected):
            raise ValueError("Unexpected archive contents")
        for info in z.infolist():
            name = relative(info.filename)
            spec = expected[name]
            if (
                info.file_size != spec["bytes"]
                or info.external_attr >> 28 != 8
                or spec["mode"] not in (0o644, 0o755)
            ):
                raise ValueError(f"Unexpected file metadata for {name}")
            path = dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, path.open("xb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            verify(path, spec).chmod(spec["mode"])


def validate_task(root, name):
    with (root / "task.toml").open("rb") as f:
        task = tomllib.load(f)
    if task["task"]["name"] != "algoeng/" + name:
        raise ValueError(f"Task name mismatch for {name}")
    for key in (
        "instruction.md",
        "environment/Dockerfile",
        "tests/harness.py",
        "tests/test.sh",
        "tests/judge/check.py",
    ):
        if not (root / key).is_file():
            raise ValueError(f"Missing {name}/{key}")


def prepare(ds, names, dest, papers=None, *, without_papers=False):
    if papers and without_papers:
        raise ValueError("Choose either --papers-dir or --without-papers")
    names = list(dict.fromkeys(names))
    if not names:
        raise ValueError("Choose a task or --all")
    for name in names:
        if relative(name) not in ds.index["tasks"]:
            raise ValueError(f"Unknown task {name}")
        if (dest / name).exists():
            raise FileExistsError(f"{dest / name} already exists")
        if name != SMOKE and not without_papers:
            if not papers:
                raise ValueError("Supply --papers-dir or use --without-papers for inspection only")
            verify(papers / (name + ".pdf"), ds.index["tasks"][name][PAPER])
    for name in names:
        files = ds.index["tasks"][name]
        archive = ds.get(ds.archive_name(name))
        with staging(dest / name) as stage:
            unpack(archive, stage, files)
            if PAPER in files and not without_papers:
                shutil.copyfile(papers / (name + ".pdf"), stage / PAPER)
                verify(stage / PAPER, files[PAPER])
            validate_task(stage, name)
        print(dest / name, flush=True)


def audit(ds, names, root):
    for name in names:
        if relative(name) not in ds.index["tasks"]:
            raise ValueError(f"Unknown task {name}")
        task = root / name
        validate_task(task, name)
        files = ds.index["tasks"][name]
        paths = list(task.rglob("*"))
        if (
            task.is_symlink()
            or any(p.is_symlink() for p in paths)
            or {p.relative_to(task).as_posix() for p in paths if p.is_file()} != set(files)
        ):
            raise ValueError(f"Missing, additional or linked files in {task}")
        for path, spec in files.items():
            p = verify(task / relative(path), spec)
            if "mode" in spec and p.stat().st_mode & 0o777 != spec["mode"]:
                raise ValueError(f"Unexpected permissions for {p}")
        print(f"Verified {name}", flush=True)

"""Immutable, checksummed task/artifact bundles for deferred AlgoEng evaluation."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import stat
import tarfile
import tempfile
import tomllib
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path, PurePosixPath

SCHEMA = 1
IMAGE = re.compile(r"sha256:[0-9a-f]{64}")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def _open_nofollow(path, flags, mode=0o600):
    parts = Path(path).absolute().parts
    if ".." in parts:
        raise ValueError("Parent traversal is not allowed")
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for component in parts[1:-1]:
            child = os.open(
                component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fd
            )
            os.close(fd)
            fd = child
        return os.open(parts[-1], flags | os.O_NOFOLLOW | os.O_CLOEXEC, mode, dir_fd=fd)
    finally:
        os.close(fd)


def _stat_identity(info):
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


@contextmanager
def _regular_file(path, expected=None):
    fd = _open_nofollow(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(before.st_mode)
            or expected is not None
            and _stat_identity(before) != _stat_identity(expected)
        ):
            raise ValueError("File changed or is not a regular file")
        yield stream
        if _stat_identity(before) != _stat_identity(os.fstat(stream.fileno())):
            raise ValueError("File changed while reading")


def _hash(path, expected=None):
    with _regular_file(path, expected) as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _entry(path, relative):
    before = path.lstat()
    mode = stat.S_IMODE(before.st_mode)
    if mode & 0o7000:
        raise ValueError(f"Special permission bits are not supported: {relative}")
    row = {"path": relative, "mode": mode, "mtime_ns": before.st_mtime_ns}
    if stat.S_ISLNK(before.st_mode):
        row.update(type="symlink", link_target=os.readlink(path))
    elif stat.S_ISDIR(before.st_mode):
        row["type"] = "directory"
    elif stat.S_ISREG(before.st_mode):
        row.update(type="file", size=before.st_size, sha256=_hash(path, before))
    else:
        raise ValueError(f"Unsupported filesystem entry: {relative}")
    after = path.lstat()
    if (before.st_ino, before.st_mode, before.st_size, before.st_mtime_ns) != (
        after.st_ino,
        after.st_mode,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError(f"File changed during capture: {relative}")
    return row


def inventory(root: Path) -> list[dict]:
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Inventory root must be a real directory")
    rows = []

    def walk(directory):
        fd = _open_nofollow(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            names = sorted(os.listdir(fd))
        finally:
            os.close(fd)
        for name in names:
            path = directory / name
            row = _entry(path, path.relative_to(root).as_posix())
            rows.append(row)
            if row["type"] == "directory":
                walk(path)

    walk(root)
    return sorted(rows, key=lambda row: row["path"])


def _declarations(task_dir):
    with _regular_file(task_dir / "task.toml") as stream:
        return _validate_task_config(tomllib.loads(stream.read().decode()))


def _validate_task_files(rows):
    for row in rows:
        path = PurePosixPath(row["path"])
        if row["type"] == "symlink":
            raise ValueError("Task definitions must not link to external mutable files")
        if path.parent == PurePosixPath("environment") and path.name in {
            "docker-compose.yaml",
            "docker-compose.yml",
            "compose.yaml",
            "compose.yml",
        }:
            raise ValueError("Compose task environments are not supported by frozen submissions")


def _validate_task_config(config):
    verifier = config.get("verifier", {})
    if (
        config.get("steps")
        or verifier.get("environment_mode") != "separate"
        or verifier.get("environment")
    ):
        raise ValueError(
            "Only single-step tasks with the same separate verifier image are supported"
        )
    if config.get("environment", {}).get("volumes") or config.get("environment", {}).get(
        "docker_compose"
    ):
        raise ValueError("External task mounts are not supported by frozen submissions")
    declarations = config.get("artifacts", [])
    if len(declarations) != 1 or not isinstance(declarations[0], dict):
        raise ValueError("Frozen submissions require one explicit /app artifact")
    artifact = declarations[0]
    if (
        artifact.get("source") != "/app"
        or artifact.get("destination") != "workspace"
        or artifact.get("service") not in (None, "main")
    ):
        raise ValueError("Unsupported artifact mapping; expected /app -> workspace on main")
    if any(x.get("service", "main") != "main" for x in verifier.get("collect", [])):
        raise ValueError("Sidecar collect hooks are not supported")
    return config, artifact


def prepare_capture(task_dir: Path, image_id: str) -> dict:
    task_dir = Path(task_dir).absolute()
    if task_dir.is_symlink():
        raise ValueError("Task root must not be a symlink")
    if not isinstance(image_id, str) or not IMAGE.fullmatch(image_id):
        raise ValueError("Capture requires an immutable Docker image ID")
    config, artifact = _declarations(task_dir)
    rows = inventory(task_dir)
    _validate_task_files(rows)
    return {
        "schema_version": SCHEMA,
        "image_id": image_id,
        "task_name": config["task"]["name"],
        "task_short_name": task_dir.name,
        "task_inventory": rows,
        "task_sha256": _digest(rows),
        "artifact": artifact,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def _collected(trial, declaration):
    path = trial / "artifacts/manifest.json"
    if path.is_symlink():
        raise ValueError("Artifact manifest must not be a symlink")
    entries = json.loads(path.read_text())
    if not isinstance(entries, list):
        raise ValueError("Artifact manifest must be a list")
    destinations = {"/app": "artifacts/workspace", "/logs/artifacts": "artifacts/logs/artifacts"}
    seen = set()
    for entry in entries:
        source = entry.get("source")
        if (
            source not in destinations
            or source in seen
            or entry.get("service") not in (None, "main")
        ):
            raise ValueError("Unsupported or duplicate artifact source/service")
        seen.add(source)
        if entry.get("destination") != destinations[source] or entry.get("type") != "directory":
            raise ValueError("Artifact destination/type mismatch")
        expected = declaration.get("exclude", []) if source == "/app" else []
        if entry.get("exclude") != expected:
            raise ValueError("Artifact exclusion filters do not match the task")
        status = entry.get("status")
        if status not in {"ok", "empty"} or source == "/app" and status != "ok":
            raise ValueError(f"Artifact collection incomplete: {source} ({status})")
        target = trial / entry["destination"]
        if status == "empty":
            if (
                target.is_symlink()
                or target.exists()
                and (not target.is_dir() or any(target.iterdir()))
            ):
                raise ValueError(f"Artifact recorded empty but contains data: {source}")
        elif target.is_symlink() or not target.is_dir():
            raise ValueError(f"Collected artifact directory is missing: {source}")
    if seen != set(destinations):
        raise ValueError("Missing artifact coverage, including /app or conventional outputs")
    return entries


def _payload_inventory(task, artifacts):
    rows = []
    for prefix, root in (("task", task), ("artifacts", artifacts)):
        rows.append(_entry(root, prefix))
        rows.extend({**row, "path": prefix + "/" + row["path"]} for row in inventory(root))
    return sorted(rows, key=lambda row: row["path"])


def _public_config(trial):
    config = json.loads((trial / "config.json").read_text())
    agent = config.get("agent", {})
    kwargs = agent.get("kwargs", {})
    native = kwargs.get("opencode_config") or {}
    models = {
        provider: value.get("models", {}) for provider, value in native.get("provider", {}).items()
    }
    snapshot = trial.parent.parent / (trial.parent.name + ".configuration.json")
    run_configuration = {}
    if snapshot.is_file():
        recorded = json.loads(snapshot.read_text()).get("configuration", {})
        run_configuration = {
            key: recorded.get(key)
            for key in (
                "revision",
                "model",
                "harness",
                "version",
                "context_window",
                "max_output_tokens",
                "reasoning_effort",
                "protocol",
            )
        }
    return {
        "run_configuration": run_configuration,
        "agent": {key: agent.get(key) for key in ("name", "import_path", "model_name")},
        "agent_version": kwargs.get("version"),
        "model_limits": models,
        "timeout_multiplier": config.get("timeout_multiplier", 1),
        "agent_timeout_multiplier": config.get("agent_timeout_multiplier"),
        "verifier_disabled": config.get("verifier", {}).get("disable", False),
    }


def _status(trial, value):
    path = trial / "submission-status.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def freeze_submission(trial_dir: Path, task_dir: Path, capture: dict) -> dict:
    from .shared_submission import freeze

    return freeze(trial_dir, task_dir, capture)


def freeze_v1(trial_dir: Path, task_dir: Path, capture: dict) -> dict:
    trial, task = Path(trial_dir).resolve(), Path(task_dir).resolve()
    bundles = trial.parent / ".submissions"
    bundles.mkdir(exist_ok=True)
    bundle = bundles / trial.name
    pointer = trial / "submission"
    with (bundles / (trial.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if bundle.exists():
                manifest = validate_submission(bundle)
                if manifest["source_trial"] != str(trial):
                    raise ValueError("Existing submission belongs to another trial")
            else:
                if pointer.exists() or pointer.is_symlink():
                    raise ValueError("Submission destination already exists")
                if inventory(task) != capture["task_inventory"]:
                    raise ValueError("Task definition changed since the agent started")
                _, declaration = _declarations(task)
                entries = _collected(trial, declaration)
                rows = _payload_inventory(task, trial / "artifacts")
                _validate_inventory(rows)
                with tempfile.TemporaryDirectory(dir=bundles, prefix=".freeze-") as temporary:
                    staging = Path(temporary) / "bundle"
                    staging.mkdir()
                    archive = staging / "payload.tar"
                    with tarfile.open(
                        archive, "w", format=tarfile.PAX_FORMAT, dereference=False
                    ) as tar:
                        for row in rows:
                            prefix, _, relative = row["path"].partition("/")
                            source = (task if prefix == "task" else trial / "artifacts") / relative
                            info = tar.gettarinfo(str(source), arcname=row["path"])
                            info.uid = info.gid = 0
                            info.uname = info.gname = ""
                            info.pax_headers = {"mtime": str(Decimal(row["mtime_ns"]) / 1000000000)}
                            if row["type"] == "file":
                                info.type = tarfile.REGTYPE
                                info.linkname = ""
                                info.size = row["size"]
                                with _regular_file(source) as stream:
                                    opened = os.fstat(stream.fileno())
                                    if (
                                        opened.st_size != row["size"]
                                        or opened.st_mtime_ns != row["mtime_ns"]
                                    ):
                                        raise ValueError("Submission file changed before archiving")
                                    tar.addfile(info, stream)
                            else:
                                tar.addfile(info)
                    if (
                        rows != _payload_inventory(task, trial / "artifacts")
                        or inventory(task) != capture["task_inventory"]
                    ):
                        raise ValueError("Submission files changed while freezing")
                    manifest = {
                        "schema_version": SCHEMA,
                        "image_id": capture["image_id"],
                        "task_name": capture["task_name"],
                        "task_short_name": capture["task_short_name"],
                        "source_trial": str(trial),
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "task_sha256": capture["task_sha256"],
                        "archive_sha256": _hash(archive),
                        "artifact_entries": entries,
                        "inventory": rows,
                        "captured_configuration": _public_config(trial),
                        "harbor_version": importlib.metadata.version("harbor"),
                    }
                    manifest["submission_id"] = _digest(manifest)
                    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
                    validate_submission(staging)
                    archive.chmod(0o444)
                    (staging / "manifest.json").chmod(0o444)
                    staging.rename(bundle)
                    bundle.chmod(0o555)
            if not pointer.is_symlink():
                pointer.symlink_to(
                    Path("..") / ".submissions" / trial.name, target_is_directory=True
                )
            elif pointer.resolve() != bundle:
                raise ValueError("Submission pointer was redirected")
            _status(
                trial,
                {
                    "state": "ready",
                    "evaluation_status": "pending",
                    "submission_id": manifest["submission_id"],
                },
            )
            return manifest
        except Exception as exc:
            _status(
                trial, {"state": "failed", "evaluation_status": "not_available", "error": str(exc)}
            )
            raise


def _validate_inventory(rows):
    if not isinstance(rows, list):
        raise ValueError("Invalid submission inventory")
    by_path = {}
    for row in rows:
        path = PurePosixPath(row["path"])
        if (
            not row["path"]
            or path.is_absolute()
            or ".." in path.parts
            or str(path) != row["path"]
            or path.parts[0] not in {"task", "artifacts"}
            or row["path"] in by_path
        ):
            raise ValueError("Unsafe or duplicate archive path")
        if row["type"] not in {"file", "directory", "symlink"}:
            raise ValueError("Unsupported archive entry type")
        if not isinstance(row["mode"], int) or not 0 <= row["mode"] <= 0o777:
            raise ValueError("Unsafe permissions")
        if not isinstance(row["mtime_ns"], int):
            raise ValueError("Invalid modification time")
        if row["type"] == "file" and (
            not isinstance(row.get("size"), int)
            or row["size"] < 0
            or not re.fullmatch(r"[0-9a-f]{64}", row.get("sha256", ""))
        ):
            raise ValueError("Invalid file inventory")
        if row["type"] == "symlink" and (
            not isinstance(row.get("link_target"), str)
            or not row["link_target"]
            or "\0" in row["link_target"]
            or path.parts[0] == "task"
        ):
            raise ValueError("Invalid symlink target or linked task definition")
        by_path[row["path"]] = row
    for root in ("task", "artifacts"):
        if by_path.get(root, {}).get("type") != "directory":
            raise ValueError("Missing payload root")
    for name, row in by_path.items():
        for parent in PurePosixPath(name).parents:
            if str(parent) != "." and by_path.get(str(parent), {}).get("type") != "directory":
                raise ValueError("Missing or symlink archive parent")
    return by_path


def validate_submission(submission_dir: Path) -> dict:
    root = Path(submission_dir).resolve()
    with _regular_file(root / "manifest.json") as stream:
        schema = json.load(stream).get("schema_version")
    if schema == 2:
        from .shared_submission import validate

        return validate(root)
    if schema != 1:
        raise ValueError("Unsupported submission schema")
    return validate_v1(root)


def validate_v1(submission_dir: Path) -> dict:
    root = Path(submission_dir).resolve()
    if (root / "manifest.json").is_symlink() or (root / "payload.tar").is_symlink():
        raise ValueError("Submission files must not be symlinks")
    manifest = json.loads((root / "manifest.json").read_text())
    value = {k: v for k, v in manifest.items() if k != "submission_id"}
    if manifest.get("schema_version") != SCHEMA or _digest(value) != manifest.get("submission_id"):
        raise ValueError("Submission manifest checksum mismatch")
    if not IMAGE.fullmatch(manifest.get("image_id", "")) or not NAME.fullmatch(
        manifest.get("task_short_name", "")
    ):
        raise ValueError("Invalid frozen image or task identity")
    rows = _validate_inventory(manifest["inventory"])
    task_rows = [
        {**row, "path": row["path"][5:]}
        for row in manifest["inventory"]
        if row["path"].startswith("task/")
    ]
    _validate_task_files(task_rows)
    if _digest(task_rows) != manifest.get("task_sha256"):
        raise ValueError("Frozen task checksum mismatch")
    if rows.get("task/task.toml", {}).get("type") != "file":
        raise ValueError("Missing frozen task definition")
    allowed = {"/app": "artifacts/workspace", "/logs/artifacts": "artifacts/logs/artifacts"}
    entries = manifest["artifact_entries"]
    if len(entries) != 2 or {entry.get("source") for entry in entries} != set(allowed):
        raise ValueError("Incomplete artifact manifest")
    for entry in entries:
        if (
            entry.get("destination") != allowed[entry["source"]]
            or entry.get("service") not in (None, "main")
            or entry.get("type") != "directory"
            or entry.get("status") not in {"ok", "empty"}
        ):
            raise ValueError("Unsafe artifact mapping")
        destination = entry["destination"]
        if entry["status"] == "empty":
            if entry["source"] != "/logs/artifacts":
                raise ValueError("Missing required workspace")
            if (
                destination in rows
                and rows[destination]["type"] != "directory"
                or any(path.startswith(destination + "/") for path in rows)
            ):
                raise ValueError("Artifact recorded empty but contains data or a link")
        elif rows.get(destination, {}).get("type") != "directory":
            raise ValueError("Artifact root missing or linked")
    archive = root / "payload.tar"
    if _hash(archive) != manifest["archive_sha256"]:
        raise ValueError("Submission archive checksum mismatch")
    seen = set()
    with (
        _regular_file(archive) as archive_stream,
        tarfile.open(fileobj=archive_stream, mode="r:") as tar,
    ):
        for member in tar:
            row = rows.get(member.name)
            if row is None or member.name in seen:
                raise ValueError("Unexpected or duplicate archive member")
            seen.add(member.name)
            kind = (
                "file"
                if member.isfile()
                else "directory"
                if member.isdir()
                else "symlink"
                if member.issym()
                else None
            )
            mtime_ns = int(Decimal(member.pax_headers.get("mtime", str(member.mtime))) * 1000000000)
            if kind != row["type"] or member.mode != row["mode"] or mtime_ns != row["mtime_ns"]:
                raise ValueError("Archive metadata does not match inventory")
            if kind == "symlink" and member.linkname != row["link_target"]:
                raise ValueError("Archive symlink mismatch")
            if kind == "file":
                with tar.extractfile(member) as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest != row["sha256"] or member.size != row["size"]:
                    raise ValueError("Archive file content mismatch")
    if seen != set(rows):
        raise ValueError("Archive is missing inventory members")
    with (
        _regular_file(archive) as archive_stream,
        tarfile.open(fileobj=archive_stream, mode="r:") as tar,
    ):
        with tar.extractfile("task/task.toml") as stream:
            config, artifact = _validate_task_config(tomllib.loads(stream.read().decode()))
        if config["task"]["name"] != manifest["task_name"]:
            raise ValueError("Task name does not match frozen definition")
        for entry in entries:
            expected = artifact.get("exclude", []) if entry["source"] == "/app" else []
            if entry.get("exclude") != expected:
                raise ValueError("Frozen artifact filters do not match task declaration")
    return manifest


def materialize_submission(submission_dir: Path, target: Path) -> dict:
    root = Path(submission_dir).resolve()
    with _regular_file(root / "manifest.json") as stream:
        schema = json.load(stream).get("schema_version")
    if schema == 2:
        from .shared_submission import materialize

        return materialize(root, target)
    if schema != 1:
        raise ValueError("Unsupported submission schema")
    return materialize_v1(root, target)


def materialize_v1(submission_dir: Path, target: Path) -> dict:
    source, target = Path(submission_dir).resolve(), Path(target).absolute()
    resolved = target.resolve()
    if resolved == source or resolved.is_relative_to(source) or source.is_relative_to(resolved):
        raise ValueError("Materialization must not overlap the submission")
    manifest = validate_submission(source)
    for parent in target.parents:
        if parent.is_symlink():
            raise ValueError("Materialization parent must not be a symlink")
    target.mkdir(parents=True, exist_ok=False, mode=0o700)
    rows = sorted(manifest["inventory"], key=lambda row: row["path"])
    try:
        for row in rows:
            if row["type"] == "directory":
                (target / row["path"]).mkdir(exist_ok=True, mode=0o700)
        with (
            _regular_file(source / "payload.tar") as archive_stream,
            tarfile.open(fileobj=archive_stream, mode="r:") as tar,
        ):
            for row in rows:
                if row["type"] != "file":
                    continue
                path = target / row["path"]
                fd = _open_nofollow(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
                with os.fdopen(fd, "wb") as out, tar.extractfile(row["path"]) as stream:
                    shutil.copyfileobj(stream, out)
        for row in rows:
            if row["type"] == "symlink":
                (target / row["path"]).symlink_to(row["link_target"])
        for row in reversed(rows):
            path = target / row["path"]
            if row["type"] != "symlink":
                path.chmod(row["mode"])
            os.utime(path, ns=(row["mtime_ns"], row["mtime_ns"]), follow_symlinks=False)
        if inventory(target) != rows:
            raise ValueError("Materialized submission differs from frozen inventory")
        return manifest
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise

"""Schema 2: one content-addressed task object shared by all matching submissions."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import tarfile
import tempfile
import tomllib
from copy import copy
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path, PurePosixPath

from . import submission as legacy

SCHEMA = 2
DEFAULT_STORE = Path(__file__).resolve().parents[2] / ".algoeng/runs/.task-store"
HEX = re.compile(r"[0-9a-f]{64}")


def read_json(path):
    with legacy._regular_file(Path(path)) as stream:
        return json.load(stream)


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def sync_path(path):
    fd = legacy._open_nofollow(path, os.O_RDONLY | (os.O_DIRECTORY if Path(path).is_dir() else 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def seal(path):
    for name in ("manifest.json", "payload.tar"):
        (path / name).chmod(0o444)
        sync_path(path / name)
    path.chmod(0o555)
    sync_path(path)
    sync_path(path.parent)


def split_rows(rows):
    return tuple(
        [r for r in rows if r["path"] == prefix or r["path"].startswith(prefix + "/")]
        for prefix in ("task", "artifacts")
    )


def task_object(root, manifest):
    reference = manifest["task_object"]
    object_id = reference["id"]
    if not isinstance(object_id, str) or not HEX.fullmatch(object_id):
        raise ValueError("Invalid shared task object ID")
    path = PurePosixPath(reference["path"])
    if path.is_absolute() or not path.parts or path.parts[-2:] != (".task-store", object_id):
        raise ValueError("Shared task reference must be a relative .task-store object path")
    candidate = Path(os.path.normpath(root / path))
    fd = legacy._open_nofollow(candidate, os.O_RDONLY | os.O_DIRECTORY)
    os.close(fd)
    if candidate.name != object_id or candidate.parent.name != ".task-store":
        raise ValueError("Shared task object was redirected")
    return candidate


def check_archive(path, rows, expected_hash):
    if legacy._hash(path) != expected_hash:
        raise ValueError("Archive checksum mismatch")
    expected = {r["path"]: r for r in rows}
    seen = set()
    with legacy._regular_file(path) as stream, tarfile.open(fileobj=stream, mode="r:") as tar:
        for member in tar:
            row = expected.get(member.name)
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
            ns = int(Decimal(member.pax_headers.get("mtime", str(member.mtime))) * 1000000000)
            if kind != row["type"] or member.mode != row["mode"] or ns != row["mtime_ns"]:
                raise ValueError("Archive metadata differs from inventory")
            if member.uid != 0 or member.gid != 0:
                raise ValueError("Archive ownership must be normalized")
            if kind == "symlink" and member.linkname != row["link_target"]:
                raise ValueError("Archive symlink mismatch")
            if kind == "file":
                with tar.extractfile(member) as content:
                    digest = hashlib.file_digest(content, "sha256").hexdigest()
                if member.size != row["size"] or digest != row["sha256"]:
                    raise ValueError("Archive file content mismatch")
    if seen != set(expected):
        raise ValueError("Archive members missing")


def validate(root):
    root = Path(root).resolve(strict=True)
    manifest = read_json(root / "manifest.json")
    if manifest.get("schema_version") != SCHEMA or manifest.get("submission_id") != legacy._digest(
        {k: v for k, v in manifest.items() if k != "submission_id"}
    ):
        raise ValueError("Submission manifest checksum mismatch")
    if not legacy.IMAGE.fullmatch(manifest.get("image_id", "")) or not legacy.NAME.fullmatch(
        manifest.get("task_short_name", "")
    ):
        raise ValueError("Invalid frozen identity")
    rows = legacy._validate_inventory(manifest["inventory"])
    tasks, artifacts = split_rows(manifest["inventory"])
    task_rows = [{**r, "path": r["path"][5:]} for r in tasks if r["path"].startswith("task/")]
    legacy._validate_task_files(task_rows)
    if (
        legacy._digest(task_rows) != manifest.get("task_sha256")
        or rows.get("task/task.toml", {}).get("type") != "file"
    ):
        raise ValueError("Frozen task checksum or definition missing")
    obj = task_object(root, manifest)
    task_meta = read_json(obj / "manifest.json")
    if (
        task_meta.get("kind") != "task"
        or task_meta.get("schema_version") != 1
        or task_meta.get("object_id") != manifest["task_object"]["id"]
        or task_meta["object_id"] != legacy._digest(tasks)
        or task_meta.get("inventory") != tasks
        or task_meta.get("archive_sha256") != manifest["task_object"]["archive_sha256"]
    ):
        raise ValueError("Shared task object manifest mismatch")
    check_archive(obj / "payload.tar", tasks, task_meta["archive_sha256"])
    check_archive(root / "payload.tar", artifacts, manifest["archive_sha256"])
    allowed = {"/app": "artifacts/workspace", "/logs/artifacts": "artifacts/logs/artifacts"}
    entries = manifest["artifact_entries"]
    if len(entries) != 2 or {e.get("source") for e in entries} != set(allowed):
        raise ValueError("Incomplete artifact manifest")
    with (
        legacy._regular_file(obj / "payload.tar") as stream,
        tarfile.open(fileobj=stream, mode="r:") as tar,
    ):
        with tar.extractfile("task/task.toml") as content:
            config, artifact = legacy._validate_task_config(tomllib.loads(content.read().decode()))
    if config["task"]["name"] != manifest["task_name"]:
        raise ValueError("Frozen task name mismatch")
    for entry in entries:
        dest = entry.get("destination")
        if (
            dest != allowed[entry["source"]]
            or entry.get("type") != "directory"
            or entry.get("service") not in (None, "main")
            or entry.get("status") not in {"ok", "empty"}
            or entry.get("exclude")
            != (artifact.get("exclude", []) if entry["source"] == "/app" else [])
        ):
            raise ValueError("Frozen artifact contract mismatch")
        if entry["status"] == "empty":
            if entry["source"] != "/logs/artifacts" or any(p.startswith(dest + "/") for p in rows):
                raise ValueError("Required or nonempty artifact recorded empty")
            if dest in rows and rows[dest]["type"] != "directory":
                raise ValueError("Empty artifact root must not be linked")
        elif rows.get(dest, {}).get("type") != "directory":
            raise ValueError("Missing artifact root")
    return manifest


def pack_files(archive, rows, roots):
    with tarfile.open(archive, "w", format=tarfile.PAX_FORMAT, dereference=False) as tar:
        for row in rows:
            prefix, _, relative = row["path"].partition("/")
            source = roots[prefix] / relative
            info = tar.gettarinfo(str(source), arcname=row["path"])
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.pax_headers = {"mtime": str(Decimal(row["mtime_ns"]) / 1000000000)}
            if row["type"] == "file":
                info.type, info.linkname, info.size = tarfile.REGTYPE, "", row["size"]
                with legacy._regular_file(source) as stream:
                    tar.addfile(info, stream)
            else:
                tar.addfile(info)
    check_archive(archive, rows, legacy._hash(archive))


def pack_subset(source, archive, rows):
    with (
        legacy._regular_file(source) as stream,
        tarfile.open(fileobj=stream, mode="r:") as original,
        tarfile.open(archive, "w", format=tarfile.PAX_FORMAT, dereference=False) as target,
    ):
        for row in rows:
            member = copy(original.getmember(row["path"]))
            if member.isfile():
                with original.extractfile(member) as content:
                    target.addfile(member, content)
            else:
                target.addfile(member)


def publish(metadata, rows, bundle, store, pack_task, pack_artifacts):
    """Publish only verified objects; callers hold a per-trial lock."""
    bundle, store = Path(bundle).absolute(), Path(store).absolute()
    if store.name != ".task-store" or store.is_symlink():
        raise ValueError("Store root must be a real .task-store directory")
    legacy._validate_inventory(rows)
    tasks, artifacts = split_rows(rows)
    object_id = legacy._digest(tasks)
    store.mkdir(parents=True, exist_ok=True)
    if store.resolve() != store:
        raise ValueError("Store parents must not be symlinks")
    obj = store / object_id
    with (store / (object_id + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not obj.exists():
            with tempfile.TemporaryDirectory(dir=store, prefix=".publish-") as temp:
                stage = Path(temp) / "object"
                stage.mkdir()
                pack_task(stage / "payload.tar", tasks)
                digest = legacy._hash(stage / "payload.tar")
                check_archive(stage / "payload.tar", tasks, digest)
                write_json(
                    stage / "manifest.json",
                    {
                        "schema_version": 1,
                        "kind": "task",
                        "object_id": object_id,
                        "inventory": tasks,
                        "archive_sha256": digest,
                    },
                )
                stage.rename(obj)
                seal(obj)
        task_meta = read_json(obj / "manifest.json")
        if task_meta.get("inventory") != tasks or task_meta.get("object_id") != object_id:
            raise ValueError("Existing shared task object does not match")
        check_archive(obj / "payload.tar", tasks, task_meta["archive_sha256"])
    bundle.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(bundle):
        raise FileExistsError(bundle)
    with tempfile.TemporaryDirectory(dir=bundle.parent, prefix=".freeze-") as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        pack_artifacts(stage / "payload.tar", artifacts)
        manifest = {
            **metadata,
            "schema_version": SCHEMA,
            "inventory": rows,
            "archive_sha256": legacy._hash(stage / "payload.tar"),
            "task_object": {
                "id": object_id,
                "path": os.path.relpath(obj, bundle),
                "archive_sha256": task_meta["archive_sha256"],
            },
        }
        manifest.pop("submission_id", None)
        manifest["submission_id"] = legacy._digest(manifest)
        write_json(stage / "manifest.json", manifest)
        check_archive(stage / "payload.tar", artifacts, manifest["archive_sha256"])
        stage.rename(bundle)
        try:
            validate(bundle)
            seal(bundle)
        except BaseException:
            shutil.rmtree(bundle)
            raise
    return manifest


def freeze(trial_dir, task_dir, capture, *, store=None, provenance=None):
    trial, task = Path(trial_dir).resolve(), Path(task_dir).resolve()
    bundles = trial.parent / ".submissions"
    bundles.mkdir(exist_ok=True)
    bundle = bundles / trial.name
    pointer = trial / "submission"
    with (bundles / (trial.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if bundle.exists():
                manifest = legacy.validate_submission(bundle)
                if manifest["source_trial"] != str(trial):
                    raise ValueError("Existing submission belongs to another trial")
            else:
                if os.path.lexists(pointer):
                    raise ValueError("Submission pointer already exists")
                if legacy.inventory(task) != capture["task_inventory"]:
                    raise ValueError("Task changed since capture")
                _, declaration = legacy._declarations(task)
                entries = legacy._collected(trial, declaration)
                rows = legacy._payload_inventory(task, trial / "artifacts")
                roots = {"task": task, "artifacts": trial / "artifacts"}

                def pack(path, selected):
                    pack_files(path, selected, roots)
                    if rows != legacy._payload_inventory(task, trial / "artifacts"):
                        raise ValueError("Files changed during capture")

                metadata = {
                    "image_id": capture["image_id"],
                    "task_name": capture["task_name"],
                    "task_short_name": capture["task_short_name"],
                    "source_trial": str(trial),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "task_sha256": capture["task_sha256"],
                    "artifact_entries": entries,
                    "captured_configuration": legacy._public_config(trial),
                    "harbor_version": legacy.importlib.metadata.version("harbor"),
                    "provenance": provenance or {"kind": "native_capture"},
                }
                manifest = publish(metadata, rows, bundle, store or DEFAULT_STORE, pack, pack)
            if not os.path.lexists(pointer):
                pointer.symlink_to(
                    Path("..") / ".submissions" / trial.name, target_is_directory=True
                )
            elif pointer.resolve() != bundle:
                raise ValueError("Submission pointer redirected")
            legacy._status(
                trial,
                {
                    "state": "ready",
                    "evaluation_status": "pending",
                    "schema_version": manifest["schema_version"],
                    "submission_id": manifest["submission_id"],
                },
            )
            return manifest
        except Exception as exc:
            legacy._status(
                trial, {"state": "failed", "evaluation_status": "not_available", "error": str(exc)}
            )
            raise


def materialize(root, target):
    root, target = Path(root).resolve(), Path(target).absolute()
    manifest = validate(root)
    obj = task_object(root, manifest)
    for source in (root, obj):
        resolved = target.resolve()
        if resolved == source or resolved.is_relative_to(source) or source.is_relative_to(resolved):
            raise ValueError("Materialization must not overlap stored objects")
    if any(p.is_symlink() for p in target.parents):
        raise ValueError("Materialization parent must not be a symlink")
    target.mkdir(parents=True, exist_ok=False, mode=0o700)
    rows = sorted(manifest["inventory"], key=lambda r: r["path"])
    try:
        for row in rows:
            if row["type"] == "directory":
                (target / row["path"]).mkdir(mode=0o700)
        for archive, selected in (
            (obj / "payload.tar", split_rows(rows)[0]),
            (root / "payload.tar", split_rows(rows)[1]),
        ):
            with (
                legacy._regular_file(archive) as stream,
                tarfile.open(fileobj=stream, mode="r:") as tar,
            ):
                for row in selected:
                    if row["type"] != "file":
                        continue
                    fd = legacy._open_nofollow(
                        target / row["path"], os.O_WRONLY | os.O_CREAT | os.O_EXCL
                    )
                    with os.fdopen(fd, "wb") as out, tar.extractfile(row["path"]) as content:
                        shutil.copyfileobj(content, out)
        for row in rows:
            if row["type"] == "symlink":
                (target / row["path"]).symlink_to(row["link_target"])
        for row in reversed(rows):
            path = target / row["path"]
            if row["type"] != "symlink":
                path.chmod(row["mode"])
            os.utime(path, ns=(row["mtime_ns"], row["mtime_ns"]), follow_symlinks=False)
        if legacy.inventory(target) != rows:
            raise ValueError("Materialized submission differs from inventory")
        return manifest
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise

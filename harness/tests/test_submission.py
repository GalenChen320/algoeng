import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from algoeng_harness.submission import (
    _digest,
    freeze_submission,
    inventory,
    materialize_submission,
    prepare_capture,
    validate_submission,
)


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.store = self.root / ".task-store"
        self.store_patch = patch("algoeng_harness.shared_submission.DEFAULT_STORE", self.store)
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)
        self.task = self.root / "task-one"
        self.task.mkdir()
        (self.task / "task.toml").write_text(
            'schema_version="1.3"\nartifacts=[{source="/app",destination="workspace",exclude=["inputs"]}]\n[task]\nname="algoeng/task-one"\n[verifier]\nenvironment_mode="separate"\n'
        )
        self.trial = self.root / "job/task-one__abc"
        self.workspace = self.trial / "artifacts/workspace"
        self.workspace.mkdir(parents=True)
        (self.trial / "artifacts/logs/artifacts").mkdir(parents=True)
        (self.workspace / "build").write_text("#!/bin/sh\nexit 0\n")
        (self.workspace / "build").chmod(0o751)
        (self.workspace / "empty").mkdir()
        (self.workspace / "absolute").symlink_to("/app/build")
        (self.workspace / "relative").symlink_to("build")
        self.entries = [
            {
                "source": "/app",
                "destination": "artifacts/workspace",
                "type": "directory",
                "status": "ok",
                "exclude": ["inputs"],
                "service": None,
            },
            {
                "source": "/logs/artifacts",
                "destination": "artifacts/logs/artifacts",
                "type": "directory",
                "status": "ok",
                "exclude": [],
                "service": None,
            },
        ]
        (self.trial / "artifacts/manifest.json").write_text(json.dumps(self.entries))
        (self.trial / "config.json").write_text(
            json.dumps(
                {
                    "agent": {
                        "name": "nop",
                        "env": {"SECRET_TOKEN": "do-not-copy"},
                        "kwargs": {"version": "1.2.3"},
                    },
                    "verifier": {"disable": True},
                }
            )
        )
        self.capture = prepare_capture(self.task, "sha256:" + "a" * 64)

    def freeze(self):
        return freeze_submission(self.trial, self.task, self.capture)

    def test_round_trip_preserves_modes_links_empty_dirs_and_mtime(self):
        manifest = self.freeze()
        source = self.trial / "submission"
        self.assertTrue(source.is_symlink())
        self.assertNotIn("do-not-copy", (source / "manifest.json").read_text())
        self.assertEqual(validate_submission(source), manifest)
        target = self.root / "replay"
        materialize_submission(source, target)
        self.assertEqual(inventory(target), manifest["inventory"])
        self.assertEqual(os.readlink(target / "artifacts/workspace/absolute"), "/app/build")
        self.assertEqual((target / "artifacts/workspace/build").stat().st_mode & 0o777, 0o751)
        self.assertTrue((target / "artifacts/workspace/empty").is_dir())
        self.assertEqual(
            json.loads((self.trial / "submission-status.json").read_text())["state"], "ready"
        )
        self.assertFalse(any(p.name == "payload.tar" for p in self.trial.rglob("*")))

    def test_freeze_is_idempotent_and_never_replaces_payload(self):
        first = self.freeze()
        archive = self.trial / "submission/payload.tar"
        inode = archive.stat().st_ino
        (self.workspace / "build").write_text("changed after capture")
        self.assertEqual(self.freeze(), first)
        self.assertEqual(archive.stat().st_ino, inode)

    def test_missing_or_failed_collection_cannot_publish(self):
        self.entries[0]["status"] = "failed"
        (self.trial / "artifacts/manifest.json").write_text(json.dumps(self.entries))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.freeze()
        self.assertFalse((self.trial / "submission").exists())
        self.assertEqual(
            json.loads((self.trial / "submission-status.json").read_text())["state"], "failed"
        )

    def test_task_change_after_start_is_rejected(self):
        (self.task / "new-test").write_text("different evaluator")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.freeze()

    def test_archive_tampering_is_detected(self):
        self.freeze()
        archive = self.trial / "submission/payload.tar"
        archive.chmod(0o644)
        with archive.open("ab") as stream:
            stream.write(b"tampered")
        with self.assertRaisesRegex(ValueError, "checksum"):
            validate_submission(self.trial / "submission")

    def test_manifest_tampering_and_unsafe_paths_rejected(self):
        self.freeze()
        path = self.trial / "submission/manifest.json"
        manifest = json.loads(path.read_text())
        manifest["inventory"][0]["path"] = "../escape"
        manifest["submission_id"] = _digest(
            {k: v for k, v in manifest.items() if k != "submission_id"}
        )
        path.chmod(0o644)
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            validate_submission(path.parent)

    def test_task_digest_and_contract_checked_even_if_manifest_rehashed(self):
        self.freeze()
        path = self.trial / "submission/manifest.json"
        original = json.loads(path.read_text())
        for kind in ("digest", "filters"):
            manifest = json.loads(json.dumps(original))
            if kind == "digest":
                manifest["task_sha256"] = "0" * 64
            else:
                manifest["artifact_entries"][0]["exclude"] = []
            manifest["submission_id"] = _digest(
                {k: v for k, v in manifest.items() if k != "submission_id"}
            )
            path.chmod(0o644)
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                validate_submission(path.parent)

    def test_existing_materialization_and_overlap_rejected(self):
        self.freeze()
        target = self.root / "exists"
        target.mkdir()
        (target / "keep").write_text("keep")
        with self.assertRaises(FileExistsError):
            materialize_submission(self.trial / "submission", target)
        self.assertEqual((target / "keep").read_text(), "keep")
        with self.assertRaisesRegex(ValueError, "overlap"):
            materialize_submission(self.trial / "submission", self.trial / "submission/output")

    def test_inventory_does_not_follow_links_and_rejects_special_files(self):
        (self.workspace / "external").symlink_to(self.root / "nonexistent")
        rows = inventory(self.workspace)
        self.assertEqual(next(x for x in rows if x["path"] == "external")["type"], "symlink")
        os.mkfifo(self.workspace / "fifo")
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            inventory(self.workspace)

    def test_native_empty_logs_without_directory_can_freeze(self):
        (self.trial / "artifacts/logs/artifacts").rmdir()
        self.entries[1]["status"] = "empty"
        (self.trial / "artifacts/manifest.json").write_text(json.dumps(self.entries))
        manifest = self.freeze()
        materialize_submission(self.trial / "submission", self.root / "empty-replay")
        self.assertEqual(manifest["artifact_entries"][1]["status"], "empty")

    def test_missing_status_and_false_empty_are_rejected(self):
        for status in ("missing", "empty"):
            self.entries[0]["status"] = status
            (self.trial / "artifacts/manifest.json").write_text(json.dumps(self.entries))
            with self.assertRaises(ValueError):
                self.freeze()
        self.entries[0]["status"] = "ok"
        self.entries[1]["status"] = "empty"
        (self.trial / "artifacts/logs/artifacts/output").write_text("not empty")
        (self.trial / "artifacts/manifest.json").write_text(json.dumps(self.entries))
        with self.assertRaisesRegex(ValueError, "empty"):
            self.freeze()

    def test_nofollow_rejects_file_and_parent_symlinks(self):
        from algoeng_harness.submission import _hash

        self.workspace.joinpath("alias").symlink_to(self.workspace / "build")
        with self.assertRaises(OSError):
            _hash(self.workspace / "alias")
        link = self.root / "parent-link"
        link.symlink_to(self.workspace, target_is_directory=True)
        with self.assertRaises(OSError):
            _hash(link / "build")
        self.freeze()
        with self.assertRaisesRegex(ValueError, "symlink"):
            materialize_submission(self.trial / "submission", link / "new")

    def test_capture_rejects_root_link_and_compose(self):
        link = self.root / "task-link"
        link.symlink_to(self.task, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            prepare_capture(link, "sha256:" + "a" * 64)
        environment = self.task / "environment"
        environment.mkdir()
        (environment / "docker-compose.yaml").write_text("services: {}")
        with self.assertRaisesRegex(ValueError, "Compose"):
            prepare_capture(self.task, "sha256:" + "a" * 64)

    def test_task_symlink_rejected(self):
        (self.task / "external").symlink_to("/etc/passwd")
        with self.assertRaisesRegex(ValueError, "link"):
            prepare_capture(self.task, "sha256:" + "a" * 64)


if __name__ == "__main__":
    unittest.main()

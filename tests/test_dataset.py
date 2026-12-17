"""Offline tests use temporary synthetic files and a mock Hub client."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile

from algoeng.bundles import SMOKE, archive_path, archive_task, write_manifest
from algoeng.dataset import Dataset, audit, prepare, relative, staging, unpack
from algoeng.release import MANIFEST_SHA256


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.hub = self.base / "dataset"
        self.hub.mkdir()
        self.out = self.base / "prepared"

    def snapshot(self, name=SMOKE, *, legacy=False):
        task = self.base / name
        papers = self.base / "pdfs"
        papers.mkdir()
        contents = {
            "task.toml": f'[task]\nname = "algoeng/{name}"',
            "environment/Dockerfile": "# synthetic",
            "tests/harness.py": "# stub",
            "tests/judge/check.py": "# stub",
            "tests/test.sh": "#!/bin/sh\nexit 0",
            "instruction.md": "Fixture",
        }
        if name != SMOKE:
            contents["environment/paper.pdf"] = "synthetic file"
        for key, text in contents.items():
            path = task / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        (task / "tests/test.sh").chmod(0o755)
        _, spec, members = archive_task(task, self.hub, papers)
        key = archive_path(name)
        if legacy:
            old = f"archives/{name}.zip"
            (self.hub / "archives").mkdir()
            (self.hub / key).rename(self.hub / old)
            key = old
        write_manifest(self.hub, "tasks", {key: spec}, {name: members})
        sha = hashlib.sha256((self.hub / "manifest.json").read_bytes()).hexdigest()
        if legacy:
            with patch("algoeng.dataset.LEGACY_TASKS_SHA256", sha):
                return Dataset("tasks", source=self.hub)
        with patch.dict(MANIFEST_SHA256, tasks=sha):
            return Dataset("tasks", source=self.hub)

    def test_smoke_is_separate(self):
        ds = self.snapshot()
        self.assertEqual(ds.archive_name(SMOKE), "smoke/smoke_001.zip")
        self.assertFalse((self.hub / "archives/smoke_001.zip").exists())
        self.assertEqual(ds.archive_name("example"), "archives/example.zip")

    def test_legacy_smoke_snapshot(self):
        ds = self.snapshot(legacy=True)
        self.assertTrue(ds.legacy_tasks)
        prepare(ds, [SMOKE], self.out)
        audit(ds, [SMOKE], self.out)

    def test_results_pins_are_specific_to_the_dataset_and_manifest(self):
        write_manifest(self.hub, "results", {})
        path = self.hub / "manifest.json"
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        with patch.dict(MANIFEST_SHA256, results=sha):
            Dataset("results", source=self.hub)
        with patch("algoeng.dataset.LEGACY_RESULTS_SHA256", sha):
            self.assertFalse(Dataset("results", source=self.hub).legacy_tasks)
            with self.assertRaisesRegex(ValueError, "Unrecognized tasks manifest"):
                Dataset("tasks", source=self.hub)
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "Unrecognized results manifest"):
                Dataset("results", source=self.hub)

    def test_roundtrip_and_tamper(self):
        ds = self.snapshot()
        prepare(ds, [SMOKE], self.out)
        audit(ds, [SMOKE], self.out)
        path = self.out / SMOKE / "tests/test.sh"
        self.assertTrue(path.stat().st_mode & 0o111)
        path.write_text("modified")
        with self.assertRaises(ValueError):
            audit(ds, [SMOKE], self.out)
        with self.assertRaises(FileExistsError):
            prepare(ds, [SMOKE], self.out)
        self.assertEqual(path.read_text(), "modified")

    def test_external_paper(self):
        name = "example"
        ds = self.snapshot(name)
        with self.assertRaises(ValueError):
            prepare(ds, [name], self.out)
        papers = self.base / "pdfs"
        with ZipFile(self.hub / "archives/example.zip") as z:
            self.assertNotIn("environment/paper.pdf", z.namelist())
        prepare(ds, [name], self.out, papers)
        audit(ds, [name], self.out)
        (papers / "example.pdf").write_text("changed")
        with self.assertRaises(ValueError):
            prepare(ds, [name], self.base / "changed", papers)
        prepare(ds, [name], self.base / "inspection", without_papers=True)
        with self.assertRaises(ValueError):
            audit(ds, [name], self.base / "inspection")

    def test_manifest_and_archive_rejected(self):
        ds = self.snapshot()
        with self.assertRaises(ValueError):
            Dataset("tasks", source=self.hub)
        path = self.hub / f"smoke/{SMOKE}.zip"
        path.write_bytes(b"x" * path.stat().st_size)
        with self.assertRaises(ValueError):
            prepare(ds, [SMOKE], self.out)
        self.assertFalse((self.out / SMOKE).exists())

    def test_hub_pinned_and_selective(self):
        self.snapshot()
        file = self.hub / "manifest.json"
        mock = Mock(side_effect=lambda **kw: self.hub / kw["filename"])
        with (
            patch.dict("sys.modules", huggingface_hub=SimpleNamespace(hf_hub_download=mock)),
            patch.dict(MANIFEST_SHA256, tasks=hashlib.sha256(file.read_bytes()).hexdigest()),
        ):
            with self.assertRaises(ValueError):
                Dataset("tasks", repo_id="test/demo", revision="main")
            mock.assert_not_called()
            ds = Dataset("tasks", repo_id="test/demo", revision="a" * 40)
            prepare(ds, [SMOKE], self.out)
        self.assertEqual(
            [x.kwargs["filename"] for x in mock.call_args_list],
            ["manifest.json", f"smoke/{SMOKE}.zip"],
        )
        self.assertTrue(
            all(
                x.kwargs["repo_type"] == "dataset" and x.kwargs["revision"] == "a" * 40
                for x in mock.call_args_list
            )
        )

    def test_safe_paths_and_failed_extraction(self):
        for name in ("", ".", "..", "/x", "../escape", "a/../b", r"C:\root", "a//b", "a/./b"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                relative(name)
        archive = self.base / "bad.zip"
        with ZipFile(archive, "w") as z:
            z.writestr("../escape", "bad")
        with self.assertRaises(ValueError), staging(self.out) as tmp:
            unpack(archive, tmp, {"../escape": {}})
        self.assertFalse(self.out.exists())
        self.assertFalse((self.base / "escape").exists())

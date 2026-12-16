import shutil
import tarfile
import unittest

import test_submission as fixture
from algoeng_harness import shared_submission as shared
from algoeng_harness import submission as old


class SharedSubmissionTests(unittest.TestCase):
    setUp = fixture.SubmissionTests.setUp
    freeze = fixture.SubmissionTests.freeze

    def test_two_submissions_share_task_without_hardlinking_live_sources(self):
        first = self.freeze()
        other = self.trial.parent / "task-one__def"
        shutil.copytree(self.trial / "artifacts", other / "artifacts", symlinks=True)
        shutil.copy2(self.trial / "config.json", other / "config.json")
        second = shared.freeze(other, self.task, self.capture, store=self.store)
        self.assertEqual(first["schema_version"], 2)
        self.assertEqual(first["task_object"]["id"], second["task_object"]["id"])
        self.assertEqual(len(list(self.store.glob("*/payload.tar"))), 1)
        with tarfile.open(self.trial / "submission/payload.tar") as tar:
            self.assertTrue(
                all(x.name == "artifacts" or x.name.startswith("artifacts/") for x in tar)
            )
        (self.task / "later").write_text("must not affect archived task")
        old.validate_submission(self.trial / "submission")
        old.materialize_submission(self.trial / "submission", self.root / "replay")
        self.assertFalse((self.root / "replay/task/later").exists())

    def test_missing_and_corrupt_shared_task_are_rejected(self):
        manifest = self.freeze()
        obj = shared.task_object((self.trial / "submission").resolve(), manifest)
        obj.chmod(0o755)
        archive = obj / "payload.tar"
        renamed = obj / "saved.tar"
        archive.rename(renamed)
        with self.assertRaises(FileNotFoundError):
            old.validate_submission(self.trial / "submission")
        renamed.rename(archive)
        archive.chmod(0o644)
        with archive.open("ab") as stream:
            stream.write(b"tamper")
        with self.assertRaisesRegex(ValueError, "checksum"):
            old.validate_submission(self.trial / "submission")

    def test_shared_store_ancestor_link_is_rejected(self):
        manifest = self.freeze()
        source = (self.trial / "submission").resolve()
        relocated = self.root / "relocated"
        relocated.mkdir()
        self.store.rename(relocated / ".task-store")
        self.store.symlink_to(relocated / ".task-store", target_is_directory=True)
        with self.assertRaises(OSError):
            shared.task_object(source, manifest)


if __name__ == "__main__":
    unittest.main()

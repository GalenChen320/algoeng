import json
import tempfile
import unittest
from pathlib import Path

import analyze
from algoeng_harness.current_evaluation import flatten_rewards, load_current_evaluation


class CurrentEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.job = self.root / "job"
        self.trial = self.job / "task__original"
        self.trial.mkdir(parents=True)
        self.write(
            self.job / "result.json",
            {"n_total_trials": 1, "stats": {}, "finished_at": "2026-11-05T00:00:00Z"},
        )
        self.write(
            self.trial / "result.json",
            {
                "trial_name": self.trial.name,
                "finished_at": "2026-11-04T00:00:00Z",
                "exception_info": {"exception_type": "AgentTimeoutError"},
                "verifier": None,
                "verifier_result": {"rewards": {"reward": 2.0, "correct": 1.0}},
            },
        )
        self.write(self.trial / "verifier/reward.json", {"reward": 2.0, "correct": 1.0})
        self.write(
            self.trial / "submission/manifest.json",
            {"submission_id": "frozen-id", "image_id": "sha256:image", "task_name": "algoeng/task"},
        )
        self.write(self.trial / "submission-status.json", {"state": "ready"})
        self.row = {
            "layout_version": 1,
            "state": "completed",
            "submission_id": "frozen-id",
            "image_id": "sha256:image",
            "task": "algoeng/task",
            "source_trial": str(self.trial),
            "submission": str(self.trial / "submission"),
            "evaluation_dir": self.trial.name + "/evaluation",
            "trial": "task__regrade",
            "evaluation_kind": "independent",
            "cleanup_verified": True,
            "rewards": {"reward": 0.0, "correct": 0.0},
            "reward": 0.0,
            "correct": 0.0,
        }

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def publish(self):
        directory = self.trial / "evaluation"
        self.write(directory / "evaluation.json", self.row)
        self.write(
            directory / "result.json",
            {
                "trial_name": "task__regrade",
                "finished_at": "2026-11-05T00:00:10Z",
                "verifier_result": {"rewards": self.row["rewards"]},
                "verifier": {
                    "started_at": "2026-11-05T00:00:00Z",
                    "finished_at": "2026-11-05T00:00:10Z",
                },
            },
        )
        self.write(directory / "verifier/reward.json", self.row["rewards"])
        self.write(directory / "verifier/details.json", {"params": {"rounds": 7}, "cases": {}})
        self.write(directory / "cleanup-verifier.json", {"state": "stopped"})

    def test_legacy_fallback_without_current_selection(self):
        self.assertIsNone(load_current_evaluation(self.trial))
        self.assertEqual(analyze.load_trial(self.trial, self.root)["reward"], 2.0)

    def test_zero_score_replaces_positive_score(self):
        self.publish()
        row = analyze.load_trial(self.trial, self.root)
        self.assertEqual(row["reward"], 0)
        self.assertEqual(row["evaluation_state"], "completed")
        self.assertTrue(row["incorrect"])
        self.assertEqual(row["rounds"], 7)
        self.assertEqual(row["verifier_sec"], 10)
        self.assertEqual(row["agent_exception"], "AgentTimeoutError")

    def test_corrupt_current_does_not_fall_back(self):
        self.publish()
        (self.trial / "evaluation/evaluation.json").write_text("{")
        row = analyze.load_trial(self.trial, self.root)
        self.assertIsNone(row["reward"])
        self.assertEqual(row["evaluation_state"], "infrastructure_failed")

    def test_wrong_submission_rejected(self):
        self.row["submission_id"] = "another-id"
        self.publish()
        with self.assertRaises(ValueError):
            load_current_evaluation(self.trial)

    def test_wrong_trial_rejected(self):
        self.row["source_trial"] = str(self.root / "other")
        self.publish()
        with self.assertRaises(ValueError):
            load_current_evaluation(self.trial)

    def test_score_evidence_must_agree(self):
        self.publish()
        self.write(self.trial / "evaluation/verifier/reward.json", {"reward": 99, "correct": 1})
        with self.assertRaises(ValueError):
            load_current_evaluation(self.trial)

    def test_unconfirmed_cleanup_rejected(self):
        self.publish()
        self.write(self.trial / "evaluation/cleanup-verifier.json", {"state": "failed"})
        with self.assertRaises(ValueError):
            load_current_evaluation(self.trial)

    def test_legacy_cleanup_explicitly_unknown(self):
        self.row.update(evaluation_kind="legacy_original", cleanup_verified=None)
        self.publish()
        (self.trial / "evaluation/cleanup-verifier.json").unlink()
        self.assertIsNone(load_current_evaluation(self.trial)["cleanup_verified"])

    def test_failed_selection_does_not_reuse_old_score(self):
        self.row["state"] = "infrastructure_failed"
        self.publish()
        row = analyze.load_trial(self.trial, self.root)
        self.assertIsNone(row["reward"])
        self.assertEqual(row["evaluation_state"], "infrastructure_failed")

    def test_pending_selection_not_counted_as_evaluated(self):
        self.row["state"] = "pending"
        self.publish()
        row = analyze.load_trial(self.trial, self.root)
        self.assertIsNone(row["reward"])
        self.assertEqual(row["evaluation_state"], "pending")

    def test_flatten_preserves_zero_and_rejects_nonfinite(self):
        self.assertEqual(
            flatten_rewards({"reward": 0, "speedup": {"a": 1.5}}), {"reward": 0, "speedup/a": 1.5}
        )
        for invalid in (float("nan"), float("inf"), True, "1"):
            with self.assertRaises(ValueError):
                flatten_rewards({"reward": invalid})

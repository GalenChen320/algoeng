import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

from analysis.archive.review import repeat_index, validate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

from algoeng_harness.run_config import RunConfig
from score import observations, summarize


class MetricTests(unittest.TestCase):
    def test_failure_floor_and_trial_minimum(self):
        cases = {"one": {"a", "b"}}
        rows = [
            ("one", "first", 2.0, {"a": 1.0, "b": 4.0}, True),
            ("one", "next", 2.0, {"a": 2.0, "b": 2.0}, True),
            ("one", "fail", 0, {}, False),
        ]
        metrics = summarize(rows, cases)
        self.assertAlmostEqual(metrics["score"], 4 ** (1 / 3))
        self.assertEqual(metrics["task_geometric_mean"]["at_least_2"], 1)
        self.assertEqual(metrics["every_input"]["at_least_2"], 0)
        slower = ("one", "slow", 0.5, {"a": 0.5, "b": 0.5}, True)
        self.assertEqual(summarize([slower], cases, 1)["score"], 1)

    def test_threshold_and_rejections(self):
        runs = [("x", str(i), 1.05, {"a": 1.05}, True) for i in range(3)]
        cases = {"x": {"a"}}
        self.assertEqual(summarize(runs, cases)["every_input"]["above_1.05"], 0)
        for row in (
            runs[0],
            ("x", "z", math.inf, {}, True),
            ("x", "z", 1, {}, True),
            ("x", "z", 1, {"a": 2.0}, True),
            ("x", "z", 0, {}, True),
        ):
            with self.assertRaises(ValueError):
                summarize(runs[:2] + [row], cases)
        with self.assertRaises(ValueError):
            summarize(runs[:2], cases)

    def test_model_protocols(self):
        profiles = json.loads((ROOT / "harness/models.json").read_text())
        self.assertEqual(len(profiles), 8)
        for name, config in profiles.items():
            protocol = config.pop("protocol")
            spec = RunConfig(model=name, **config)
            spec.validate()
            self.assertEqual(spec.protocol, protocol)

    def test_review_anchor(self):
        packet = {
            "text": "### F1 code\n-deleted line\n+visible line",
            "index": {"F1": ["example", "diff"]},
        }
        label = dict(
            kind="work",
            scope="guard",
            family="skip",
            file="F1",
            quote="visible line",
            comparison="ok",
        )
        validate(label, packet)
        with self.assertRaises(ValueError):
            validate(dict(label, quote="deleted line"), packet)
        self.assertIn(repeat_index("task", "model"), (1, 2, 3))


class JobInputTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.job = self.root / "job"
        self.trial = self.job / "x__abc"
        (self.trial / "verifier").mkdir(parents=True)
        self.completed = {"finished_at": "2026-01-01T00:00:00Z"}
        self.rewards = {"reward": 2.0, "correct": 1, "speedup": {"a": 1.0, "b": 4.0}}
        (self.trial / "verifier/reward.json").write_text(json.dumps(self.rewards))

    def score(self):
        return summarize(observations(self.job, self.root), {"x": {"a", "b"}}, 1)

    def test_immediate_completion_failure_and_pending(self):
        (self.job / "result.json").write_text(json.dumps(self.completed))
        (self.trial / "result.json").write_text(json.dumps({"verifier": self.completed}))
        self.assertEqual(self.score()["score"], 2.0)
        (self.trial / "verifier/reward.json").write_text('{"reward": 0, "correct": 0}')
        self.assertEqual(self.score()["score"], 1)
        self.assertEqual(self.score()["passed"], 0)
        (self.trial / "submission-status.json").write_text('{"state": "ready"}')
        (self.trial / "result.json").write_text('{"verifier":null}')
        with self.assertRaises(ValueError):
            self.score()

    def test_deferred_consistency(self):
        row = dict(
            task="algoeng/x",
            trial=self.trial.name,
            submission_id="id",
            reward=2.0,
            correct=1,
            state="completed",
        )

        def save(**overrides):
            (self.job / "evaluation.json").write_text(
                json.dumps(dict(self.completed, results=[dict(row, **overrides)]))
            )

        save()
        self.assertEqual(self.score()["score"], 2.0)
        for fields in (
            {"state": "running"},
            {"state": "infrastructure_failed"},
            {"reward": 3.0},
            {"correct": 0},
        ):
            save(**fields)
            with self.assertRaises(ValueError):
                self.score()

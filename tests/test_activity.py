import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from analysis.archive.extract_activity import main, tool_record


class ActivityTests(unittest.TestCase):
    def test_event_projection_and_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            events = root / "events.csv"
            activity = root / "activity.csv"
            runs = []
            for trial in (1, 2):
                path = root / str(trial)
                (path / "agent").mkdir(parents=True)
                runs.append(dict(task="demo", model="example", round=trial, source_trial=str(path)))
                state = dict(
                    status="completed",
                    time=dict(start=1000, end=1008),
                    input=dict(command="private input"),
                    output="private output",
                )
                part = dict(tool="bash", id="private id", state=state)
                first = json.dumps(dict(type="tool_use", part=part))
                second = (
                    '{"type":"tool_use","part":{"tool":"read","id":"another id","state":'
                    '{"status":"error","time":{"start":10[REDACTED]3,"end":1020}}}}'
                )
                (path / "agent/opencode.txt").write_text(first + "\n" + second + "\n")
            manifest.write_text(json.dumps(dict(results=runs)))
            args = [
                "--manifest",
                str(manifest),
                "--output",
                str(activity),
                "--tool-events",
                str(events),
            ]
            with patch.object(sys, "argv", ["extract_activity.py", *args]):
                main()
            with events.open(newline="") as f:
                self.assertEqual(
                    list(csv.reader(f)),
                    [
                        ["task", "model", "trial", "event", "tool", "status", "elapsed_ms"],
                        ["demo", "example", "1", "1", "bash", "completed", "8"],
                        ["demo", "example", "1", "2", "read", "error", ""],
                        ["demo", "example", "2", "1", "bash", "completed", "8"],
                        ["demo", "example", "2", "2", "read", "error", ""],
                    ],
                )

    def test_only_reviewed_fields_and_nonnegative_durations(self):
        for tool, status, end in [
            ("unknown", "completed", 10),
            ("read", "free text", 10),
            ("read", "completed", 9),
        ]:
            state = dict(status=status, time=dict(start=10, end=end))
            with self.assertRaises(ValueError):
                tool_record(dict(tool=tool, state=state))
        state = dict(status="completed", time=dict(start=10, end=10))
        self.assertEqual(tool_record(dict(tool="read", state=state)), ("read", "completed", 0))

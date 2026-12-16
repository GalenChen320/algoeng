"""Read the selected evaluation without changing immutable agent-run evidence."""

import json
import math
from pathlib import Path

LAYOUT_VERSION = 1
STATES = {"pending", "running", "completed", "infrastructure_failed", "cancelled"}


def flatten_rewards(value, prefix=""):
    if not isinstance(value, dict):
        raise ValueError("Rewards must be an object")
    result = {}
    for key, item in value.items():
        name = f"{prefix}/{key}" if prefix else key
        if isinstance(item, dict):
            result.update(flatten_rewards(item, name))
        elif (
            isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item)
        ):
            raise ValueError("Reward must be a finite number: " + name)
        else:
            result[name] = item
    return result


def load_current_evaluation(trial):
    trial = Path(trial)
    directory = trial / "evaluation"
    if not directory.exists() and not directory.is_symlink():
        return None
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Current evaluation must be a real directory")
    row = json.loads((directory / "evaluation.json").read_text())
    if row.get("layout_version") != LAYOUT_VERSION or row.get("state") not in STATES:
        raise ValueError("Invalid current evaluation format")
    manifest = json.loads((trial / "submission/manifest.json").read_text())
    if (
        row.get("submission_id") != manifest["submission_id"]
        or row.get("image_id") != manifest["image_id"]
        or row.get("task") != manifest["task_name"]
        or Path(row.get("source_trial", "")).resolve() != trial.resolve()
        or Path(row.get("submission", "")).resolve() != (trial / "submission").resolve()
        or row.get("evaluation_dir") != f"{trial.name}/evaluation"
    ):
        raise ValueError("Current evaluation belongs to another trial or submission")
    if row["state"] != "completed":
        return row
    raw = json.loads((directory / "result.json").read_text())
    if not raw.get("finished_at") or raw.get("trial_name") != row.get("trial"):
        raise ValueError("Current evaluation is not a finished execution")
    rewards = flatten_rewards(json.loads((directory / "verifier/reward.json").read_text()))
    if (
        rewards != row.get("rewards")
        or rewards != (raw.get("verifier_result") or {}).get("rewards")
        or row.get("reward") != rewards.get("reward")
        or row.get("correct") != rewards.get("correct")
        or rewards.get("correct") not in (0, 1)
        or "reward" not in rewards
    ):
        raise ValueError("Current evaluation score evidence is inconsistent")
    if row.get("evaluation_kind") == "legacy_original":
        if row.get("cleanup_verified") is not None:
            raise ValueError("Legacy cleanup evidence must not be fabricated")
    elif row.get("evaluation_kind") == "independent":
        cleanup = json.loads((directory / "cleanup-verifier.json").read_text())
        if row.get("cleanup_verified") is not True or cleanup.get("state") != "stopped":
            raise ValueError("Current evaluation cleanup is unconfirmed")
    else:
        raise ValueError("Unknown evaluation provenance")
    return row

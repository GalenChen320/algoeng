"""Harbor verifier for AlgoEng tasks.

Identical to Harbor's default Verifier except for reward.json parsing: the tasks' harness writes
`"speedup": {<case>: <float>, ...}` next to the numeric keys, which Harbor rejects as a
non-numeric reward. Nested numeric dicts are flattened to `speedup/<case>`; the file itself is not
modified (verifier/reward.json and verifier/details.json keep the full record).

Use with Harbor:  --verifier algoeng_harness.verifier:AlgoEngVerifier  (see harness/run.sh)
"""

from __future__ import annotations

import json
import math

from harbor.verifier.verifier import RewardFileEmptyError, Verifier, VerifierOutputParseError


def flatten_rewards(obj, prefix: str = "") -> dict[str, float | int]:
    out: dict[str, float | int] = {}
    for key, value in obj.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten_rewards(value, f"{name}/"))
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            raise VerifierOutputParseError(f"Non-numeric reward {name}={value!r}")
        elif isinstance(value, float) and not math.isfinite(value):
            raise VerifierOutputParseError(f"Non-finite reward {name}={value!r}")
        else:
            out[name] = value
    return out


class AlgoEngVerifier(Verifier):
    def _parse_reward_json(self) -> dict[str, float | int]:
        path = self.trial_paths.reward_json_path
        if path.stat().st_size == 0:
            raise RewardFileEmptyError(f"Reward file is empty at {path}")
        try:
            rewards = json.loads(path.read_text())
        except (ValueError, TypeError) as e:
            raise VerifierOutputParseError(f"Failed to parse rewards from JSON file {path}") from e
        if not isinstance(rewards, dict):
            rewards = {"reward": rewards}
        try:
            return flatten_rewards(rewards)
        except VerifierOutputParseError as e:
            raise VerifierOutputParseError(f"{e} in JSON file {path}") from None

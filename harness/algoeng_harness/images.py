"""Stable, content-addressed tags for prebuilt task images."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

IMAGE_REPO = "algoeng"


def image_tag(environment_dir: Path) -> str:
    """algoeng/<task>:<hash of environment/>, using Harbor's own content hash."""
    from harbor.environments.definition import environment_content_hash

    environment_dir = Path(environment_dir).resolve()
    task = re.sub(r"[^a-z0-9._-]", "_", environment_dir.parent.name.lower())
    return f"{IMAGE_REPO}/{task}:{environment_content_hash(environment_dir)[:16]}"


def image_exists(tag: str) -> bool:
    try:
        return (
            subprocess.run(
                ["docker", "image", "inspect", tag],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=60,
            ).returncode
            == 0
        )
    except (OSError, subprocess.SubprocessError):
        return False

"""Check the Git index for accidental data, machine paths and credentials."""

import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {".md", ".py", ".toml", ".txt", ".sh", ".cff", ".yml", ".yaml"}
SPECIAL = {
    ".gitignore",
    ".gitattributes",
    "LICENSE",
    ".env.example",
    "harness/models.json",
    "harness/opencode.json",
}
FORBIDDEN = {
    "tasks",
    "tasks-smoke",
    "runs",
    "results",
    "datasets",
    "archives",
    "data",
    ".algoeng",
    "jobs",
    ".venv",
    "__pycache__",
    "papers",
    "paper",
}
PATTERNS = [
    rb"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----",
    rb"\b(?:sk-|ghp_|hf_)[A-Za-z0-9_-]{24,}",
    rb"https?://[^/\s@]+:[^/\s@]+@",
    rb"(?<![a-zA-Z0-9_.])/(?:root|home|data)/[a-zA-Z0-9_.-]+/",
    rb"(?m)^ALGOENG_API_KEY[ \t]*=[ \t]*[^\s#]+",
]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def check():
    names = git("ls-files", "--stage", "-z").decode().strip("\0").split("\0")
    problems = []
    local_links = []
    paths = set()
    for entry in names:
        meta, name = entry.split("\t", 1)
        mode, blob, _ = meta.split()
        path = PurePosixPath(name)
        paths.add(name)
        if (
            mode not in {"100644", "100755"}
            or FORBIDDEN.intersection(path.parts)
            or (
                name not in SPECIAL and (path.suffix not in ALLOWED or path.name.startswith(".env"))
            )
            or path.name in {"instruction.md", "task.toml", "Dockerfile"}
        ):
            problems.append(f"Unexpected staged file {name}")
            continue
        data = git("cat-file", "blob", blob)
        if len(data) > 512 * 1024 or b"\0" in data:
            problems.append(f"Binary or oversized file {name}")
        if any(re.search(pattern, data) for pattern in PATTERNS):
            problems.append(f"Check sensitive material in {name}")
        if path.suffix == ".md":
            for url in re.findall(r"\]\(([^)\s]+)\)", data.decode()):
                if url.startswith(("https://", "http://", "mailto:", "#")):
                    continue
                dest = (ROOT / path.parent / url.split("#")[0]).resolve()
                local_links.append((name, dest))
    for name, path in local_links:
        if not path.is_relative_to(ROOT) or not any(
            p == path.relative_to(ROOT).as_posix()
            or p.startswith(path.relative_to(ROOT).as_posix() + "/")
            for p in paths
        ):
            problems.append(f"Missing link in {name} to {path.name}")
    if problems:
        sys.exit("\n".join(problems))
    print(f"Checked {len(paths)} staged files and {len(local_links)} internal links.")


if __name__ == "__main__":
    check()

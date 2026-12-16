"""Install the manuscript's Linux x86-64 OpenCode binary from a verified npm tarball."""

import argparse
import base64
import hashlib
import json
import platform
import shutil
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

SPEC = json.loads((Path(__file__).resolve().parents[1] / "harness/opencode.json").read_text())


def install(archive, destination):
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha512").digest()
    if "sha512-" + base64.b64encode(digest).decode() != SPEC["npm_integrity_verified"]:
        raise ValueError("Unexpected npm tarball digest")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (
        tarfile.open(archive, "r:gz") as tar,
        tempfile.TemporaryDirectory(dir=destination.parent) as tmp,
    ):
        member = tar.getmember("package/bin/opencode")
        if not member.isfile():
            raise ValueError("Expected a regular binary file")
        binary = Path(tmp) / "opencode"
        with tar.extractfile(member) as src, binary.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        with binary.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SPEC["binary_sha256"]:
                raise ValueError("Unexpected binary digest")
        binary.chmod(0o755)
        destination.hardlink_to(binary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tarball", type=Path, help="Use a local npm tarball instead of fetching")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/algoeng/opencode")
    args = parser.parse_args()
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        parser.error("This pinned binary requires Linux x86-64")
    target = args.cache / SPEC["version"] / "opencode"
    if target.exists():
        with target.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SPEC["binary_sha256"]:
                parser.error(
                    "Existing binary differs from the pinned version. Choose another cache."
                )
    elif args.tarball:
        install(args.tarball, target)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "package.tgz"
            with urlopen(SPEC["tarball"], timeout=120) as src, path.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            install(path, target)
    print(target)


if __name__ == "__main__":
    main()

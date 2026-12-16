"""Check source and build markers in every qualifying run on the shared tasks.

Default mode uses only the released indicators. Optional extraction requires
an archived evaluation manifest and the directory with baseline inventories.
"""

import argparse
import hashlib
import json
import tarfile
from collections import Counter
from pathlib import Path

from repeatability import DATA, MODELS, OUT, csvwrite, rows

CPP = {".cc", ".cpp", ".cxx"}
PREFIX = "artifacts/workspace/"


def read_markers(manifest, inventories, keys):
    reference = {}
    for r in json.loads(manifest.read_text())["results"]:
        t = r["task"].split("/")[-1]
        m, k = MODELS[r["model"]], str(r["round"])
        if (t, m, k) not in keys:
            continue
        if t not in reference:
            reference[t] = json.loads((inventories / t / "inventory.json").read_text())["files"]
        path = Path(r["source_trial"]) / "submission"
        submission = json.loads((path / "manifest.json").read_text())
        assert submission["submission_id"] == r["submission_id"]
        files = {
            f["path"][len(PREFIX) :]: f["sha256"]
            for f in submission["inventory"]
            if f["type"] == "file" and f["path"].startswith(PREFIX)
        }
        changed = {s: h for s, h in files.items() if reference[t].get(s, {}).get("sha256") != h}
        cpp = sorted(f for f in changed if Path(f).suffix.lower() in CPP)
        rust = sorted(f for f in changed if Path(f).suffix.lower() == ".rs")
        with tarfile.open(path / "payload.tar", "r:") as archive:
            entry = next(a for a in archive if a.name == PREFIX + "adapter/build")
            assert entry.isfile() and entry.size < 100000
            raw = archive.extractfile(entry).read()
            assert hashlib.sha256(raw).hexdigest() == files["adapter/build"]
            build = raw.decode()
        marker = next((s for s in ["g++", "CXX", "cmake"] if s in build), "")
        source = (cpp + rust + [""])[0]
        yield dict(
            task=t,
            model=m,
            trial=k,
            cpp_changed=len(cpp),
            rust_changed=len(rust),
            cpp_build=marker,
            cargo=int("cargo" in build),
            example=source,
            sha256_example=changed.get(source, ""),
            sha256_build=files["adapter/build"],
            submission_id=r["submission_id"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path, nargs=2, metavar=("MANIFEST", "BASELINES"))
    args = parser.parse_args()
    profiles = {r["task"]: r for r in rows(DATA / "analysis/profiles.csv")}
    shared = next(
        r
        for r in rows(OUT / "overlap.csv")
        if r["threshold"] == "2" and r["subset"] == "restricted" and r["stat"] == "minimum"
    )["tasks"].split("|")
    keys = {
        (r["task"], r["model"], r["trial"])
        for r in rows(OUT / "trials.csv")
        if r["task"] in shared and r["model"] in ("GPT", "Claude") and float(r["minimum"]) >= 2
    }
    assert shared and keys
    if args.extract:
        records = sorted(
            read_markers(*args.extract, keys), key=lambda r: (r["task"], r["model"], r["trial"])
        )
        csvwrite("language_markers", records)
    matched = Counter()
    for r in rows(OUT / "language_markers.csv"):
        t, m = r["task"], r["model"]
        keys.remove((t, m, r["trial"]))
        cpp = bool(int(r["cpp_changed"])) and bool(r["cpp_build"]) and not int(r["rust_changed"])
        rust = bool(int(r["rust_changed"])) and int(r["cargo"]) and not int(r["cpp_changed"])
        lang = profiles[t]["language"]
        if t != "sea2024_022" and ((lang == "C++" and cpp) or (lang == "Rust" and rust)):
            matched[t, m] += 1
    assert not keys
    retained = [t for t in shared if all(matched[t, m] >= 2 for m in ["GPT", "Claude"])]
    print("Excluded by language markers", sorted(set(shared) - set(retained)))
    print(len(retained), "shared tasks with supporting language markers")


if __name__ == "__main__":
    main()

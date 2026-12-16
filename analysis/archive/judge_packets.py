"""Prepare blinded static code packets from local archives. No program in any archive is executed."""

import argparse
import collections
import concurrent.futures
import difflib
import hashlib
import json
import re
import tarfile
from pathlib import Path, PurePosixPath


def key(row):
    return f"{row['task'].split('/')[-1]}__{row['model']}__r{row['round']}"


code_ext = {
    ".c",
    ".cc",
    ".cxx",
    ".hpp",
    ".cpp",
    ".hh",
    ".hxx",
    ".h",
    ".py",
    ".jl",
    ".sage",
    ".rs",
    ".sh",
    ".cmake",
    ".toml",
    ".pxd",
    ".pyx",
    ".ipp",
    ".tpp",
    ".inl",
    ".inc",
    ".java",
    ".go",
    ".zig",
    ".s",
    ".asm",
    ".mk",
}


def eligible(n):
    p = PurePosixPath(n)
    return (
        not (
            set(p.parts[:-1])
            & {
                "..",
                ".git",
                "build",
                "target",
                "node_modules",
                "inputs",
                "test",
                "tests",
                "examples",
                "CMakeFiles",
                "__pycache__",
                ".venv",
                "benchmark",
                "benchmarks",
                "googletest",
            }
        )
        and not p.is_absolute()
        and (
            p.suffix.lower() in code_ext or p.name in {"run", "build", "Makefile", "CMakeLists.txt"}
        )
    )


def hashbytes(b):
    return hashlib.sha256(b).hexdigest()


def read(n):
    return n.read_bytes().decode(errors="replace")


def quoted(s):
    return re.sub(
        r"(?i)\b(gpt[-.\w]*|claude[-.\w]*|deepseek[-.\w]*|opus[-.\w]*|grok[-.\w]*|kimi[-.\w]*|hy4|glm[-.\w]*|minimax-m3[-.\w]*)\b",
        "[masked]",
        s,
    )


def redact(s):
    s = re.sub(
        r"(?mi)^.*(?:API[_ -]?KEY|(?:PRIVATE|SECRET)[_ -]?KEY|bearer [A-Za-z0-9_]|sk-[A-Za-z0-9_-]{20}|https?://\S+@|/(?:home|root|data|mnt)/).*$",
        "[redacted]",
        s,
    )
    s = re.sub(r"\b[\w.+-]+@[\w.-]+\.\w{2,}\b", "[address]", s)
    return quoted(s)


def index_baseline():
    # Use the union of cited baseline files per task; submission paths and labels are never included.
    refs = collections.defaultdict(collections.Counter)

    def visit(x):
        if isinstance(x, dict):
            f = x.get("file", "")
            if "/baselines/" in f and "/code/" in f:
                t, n = f.split("/baselines/")[-1].split("/code/", 1)
                if eligible(n):
                    refs[t][n] += 1
            for v in x.values():
                visit(v)
        elif isinstance(x, list):
            for v in x:
                visit(v)

    visit(old)
    return refs


def snippet(s, n):
    if len(s) <= n:
        return s
    return s[: n // 2] + "\n[... excerpt omitted ...]\n" + s[-n // 2 :]


def setup(t):
    p = BASES / t
    inv = json.load(open(p / "inventory.json"))
    desc = read(TASKS / t / "instruction.md")
    spec = "\n".join(q.split("\n## ")[0] for q in re.split(r"\n## (?:1|3|4)\. ", desc)[1:])[:5600]
    ns = [n for n in inv["files"] if eligible(n)]
    picks = (
        ["adapter/build", "adapter/run"]
        + list(refs[t])
        + [n for n in ns if n.startswith("adapter/") and n not in ("adapter/build", "adapter/run")]
    )
    base = ""
    files = {}
    for n in dict.fromkeys(picks):
        q = p / "code" / n
        if q.is_file():
            a = read(q)
            files[n] = a
            if len(base) < 14500:
                base += "\n### " + n + "\n" + snippet(a, 2200 if n in picks[:2] else 6000)
    return inv, redact("Task excerpts\n" + spec + "\nOriginal code (excerpts)" + base), files


def extract(r):
    t = r["task"].split("/")[-1]
    k = key(r)
    out = OUT / (k + ".json")
    if out.exists():
        return
    inv, base, files = baselines[t]
    p = Path(r["source_trial"]) / "submission"
    m = json.load(open(p / "manifest.json"))
    assert m["submission_id"] == r["submission_id"] and m["image_id"] == inv["image_id"]
    selected = {}
    prefix = "artifacts/workspace/"
    for e in m["inventory"]:
        if e["type"] != "file" or not e["path"].startswith(prefix):
            continue
        n = e["path"][len(prefix) :]
        if not eligible(n) or e.get("size", 0) > 1600000:
            continue
        if e["sha256"] != inv["files"].get(n, {}).get("sha256"):
            selected[e["path"]] = e
    data = {}
    hashes = {}
    if selected:
        with tarfile.open(p / "payload.tar", "r:") as arc:
            for it in arc:
                if it.name not in selected or not it.isfile() or it.size > 1600000:
                    continue
                n = it.name[len(prefix) :]
                b = arc.extractfile(it).read()
                assert hashbytes(b) == selected[it.name]["sha256"]
                if b"\0" in b:
                    continue
                data[n] = b.decode(errors="replace")
                hashes[n] = hashbytes(b)
                if len(selected) == len(data):
                    break
    entry = "\n".join(data.get(a, files.get(a, "")) for a in ("adapter/build", "adapter/run"))

    def rank(n):
        s = PurePosixPath(n)
        if n in ("adapter/build", "adapter/run"):
            return 1000
        return (
            125 * (s.name in entry)
            + 50 * (s.stem in {"main", "solver", "solution"})
            + 40 * (n.startswith(("adapter/", "solver/", "src/", "solution/")))
            + 20 * (n in inv["files"])
            + 6 * (s.suffix in {".cpp", ".py", ".rs", ".cc", ".c", ".jl"})
            - 85
            * bool(
                re.search(
                    "(?i)(bench|brute|test|verify|(?:^|/)gen[_.]|check|profil|cmake|/deps/|_old|/third_party/|/extern/|fuzz)",
                    n,
                )
            )
            + min(len(data[n]) / 7000, 4)
        )

    text = {}
    ml = {}
    for n in sorted(data, key=lambda x: (-rank(x), x))[:22]:
        oldf = BASES / t / "code" / n
        prior = read(oldf) if n in inv["files"] and oldf.is_file() else ""
        a = data[n]
        typ = "new"
        if prior:
            if len(prior) + len(a) < 280000:
                diff = "\n".join(
                    difflib.unified_diff(prior.splitlines(), a.splitlines(), lineterm="", n=4)
                )
                if len(diff) < len(a) * 0.85:
                    a = diff
                    typ = "diff"
                else:
                    typ = "modified"
            else:
                typ = "modified"
        if not a.strip():
            continue
        text[n] = redact(a)
        ml[n] = typ
    rem = 52000
    chunks = []
    idx = {}
    for n, a in text.items():
        if rem < 500:
            break
        f = "F" + str(len(idx) + 1)
        s = snippet(a, rem)
        rem -= len(s)
        idx[f] = [n, ml[n], len(s) < len(a), hashes[n]]
        chunks.append("### " + f + " " + quoted(n) + " (" + ml[n] + ")\n" + s)
    packet = (
        base + "\n\nSubmitted source (excerpts, + added, - removed in diffs)\n" + "\n".join(chunks)
    )
    if not idx:
        packet += "\nNo changed source visible."
    out.write_text(
        json.dumps(
            dict(
                text=packet,
                index=idx,
                nfiles=len(data),
                truncated=any(d[2] for d in idx.values()) or len(idx) < len(data),
                sha256=hashbytes(packet.encode()),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "tasks", "baselines", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--references", type=Path, help="Optional baseline citation index")
    args = parser.parse_args()
    BASES, TASKS, OUT = args.baselines, args.tasks, args.out
    old = json.loads(args.references.read_text()) if args.references else {}
    refs = index_baseline()
    manifest = json.loads(args.manifest.read_text())["results"]
    for record in manifest:
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+", key(record)) or record["task"].split("/")[-1] in (
            ".",
            "..",
            "",
        ):
            parser.error("Unexpected task, model or trial identifier")
    OUT.mkdir(parents=True, exist_ok=False)
    baselines = {t: setup(t) for t in sorted({r["task"].split("/")[-1] for r in manifest})}
    print("baselines", len(baselines), len(refs), flush=True)
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        for i, r in enumerate(pool.map(extract, sorted(manifest, key=key))):
            if i % 50 == 0:
                print(i, flush=True)

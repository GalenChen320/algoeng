"""Optional local extraction of paper-text overlap counts. This program only reads PDF and event files."""

import argparse
import csv
import json
import re
import subprocess
import unicodedata
from pathlib import Path

WINDOW = 12


def lex(text):
    return re.findall("[a-z]+", unicodedata.normalize("NFKC", text).lower())


def grams(words):
    return zip(*(words[i:] for i in range(WINDOW)))


def text(t):
    return (t / "instruction.md").read_text(errors="replace")


def gram_set(t):
    file = t / "environment/paper.pdf"
    keys = set()
    for extra in ([], ["-layout"]):
        src = subprocess.check_output(
            ["pdftotext", *extra, str(file), "-"], stderr=subprocess.DEVNULL
        )
        keys.update(grams(lex(src.decode(errors="replace"))))
    keys.difference_update(grams(lex(text(t))))
    return keys


def check(r, k, ref, decoy):
    p = Path(r["source_trial"]) / "agent/opencode.txt"
    hit, alt = set(), set()
    nt = 0
    pdf = 0
    native = 0
    seen = set()
    for line in p.open(errors="replace"):
        if '"tool_use"' not in line[:70]:
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            e = json.loads(re.sub(r"(:\s*)\d*\[REDACTED\]\d*(?=\s*[,}])", r"\1null", line))
        if e.get("type") != "tool_use":
            continue
        v = e.get("part", {})
        if v.get("id") and v["id"] in seen:
            continue
        seen.add(v.get("id"))
        nt += 1
        s = v.get("state", {})
        arg = s.get("input") or {}
        if "paper.pdf" in str(arg.get("command", "")) or "paper.pdf" in str(
            arg.get("filePath", "")
        ):
            pdf += 1
        out = s.get("output", "")
        if not out or not isinstance(out, str):
            continue
        if (
            v.get("tool") == "read"
            and str(arg.get("filePath", "")).split("/")[-1] == "paper.pdf"
            and s.get("status") == "completed"
            and "PDF read successfully" in out
        ):
            native += 1
        a = lex(out)
        if len(a) < WINDOW:
            continue
        words = set(grams(a))
        hit.update(words & ref)
        alt.update(words & decoy)
    return [
        r["task"].split("/")[-1],
        r["model"],
        r["round"],
        nt,
        pdf,
        native,
        len(hit),
        k,
        len(alt),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkout", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    root = args.checkout
    cases = json.load(open(root / "runs/evaluation.json"))["results"]
    tasks = sorted({r["task"].split("/")[-1] for r in cases})
    assert len(tasks) == 51
    allrows = []
    curr = gram_set(root / "tasks" / tasks[0])
    for i, t in enumerate(tasks):
        k = tasks[(i + 1) % len(tasks)]
        nxt = gram_set(root / "tasks" / k)
        other = nxt - set(grams(lex(text(root / "tasks" / t))))
        for r in cases:
            if r["task"].split("/")[-1] == t:
                allrows.append(check(r, k, curr, other))
        print(t, len(allrows), flush=True)
        curr = nxt
    assert len(allrows) == 1224
    with args.out.open("x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "task",
                "model",
                "trial",
                "tools",
                "pdf_mentions",
                "native_pdf",
                "matches",
                "decoy_task",
                "decoy_matches",
            ]
        )
        w.writerows(allrows)


if __name__ == "__main__":
    main()

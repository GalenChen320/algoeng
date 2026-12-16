"""Render a masked review request or validate a locally saved JSON annotation."""

import argparse
import hashlib
import json
import re
from pathlib import Path


def repeat_index(task, model):
    token = hashlib.sha256(f"{task}__{model}__r".encode()).digest()
    return 1 + int.from_bytes(token, "big") % 3


def prompt(doc):
    rules = (Path(__file__).resolve().parents[1] / "rubric.txt").read_text()
    if hashlib.sha256(doc["text"].encode()).hexdigest() != doc["sha256"]:
        raise ValueError("Review packet has changed")
    return (
        rules
        + "\n\n---BEGIN PACKET---\n"
        + doc["text"]
        + "\n---END PACKET---\nReturn the annotation as one JSON object."
    )


def validate(a, doc):
    fields = ("kind", "scope", "family", "file", "quote", "comparison")
    if not isinstance(a, dict) or not all(isinstance(a.get(k), str) for k in fields):
        raise ValueError("Expected six string fields")
    families = ("skip", "reuse", "replace") if a["kind"] == "work" else ("none",)
    if (
        a["kind"] not in ("work", "implementation", "unclear")
        or a["scope"] not in ("guard", "concern", "unresolved")
        or a["family"] not in families
    ):
        raise ValueError("Unknown label")
    if a["kind"] == "unclear" and not a["file"] and not a["quote"] and a["scope"] == "unresolved":
        return
    if a["file"] not in doc["index"]:
        raise ValueError("Unknown file reference")
    src = doc["text"].split("### " + a["file"] + " ", 1)[1].split("\n", 1)[1]
    src = re.split(r"\n### F\d+ ", src)[0]
    diff = doc["index"][a["file"]][1] == "diff"
    if (
        len(a["quote"].strip()) < 8
        or len(a["quote"]) > 110
        or not any(
            a["quote"] in line
            for line in src.splitlines()
            if (not diff or not line.startswith("-")) and "[... excerpt omitted ...]" not in line
        )
    ):
        raise ValueError("Quote is absent from the visible lines of the cited file")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("--annotation", type=Path)
    args = parser.parse_args()
    doc = json.loads(args.packet.read_text())
    request = prompt(doc)
    if args.annotation:
        validate(json.loads(args.annotation.read_text()), doc)
        print("Validated annotation for prompt", hashlib.sha256(request.encode()).hexdigest())
    else:
        print(request, end="")

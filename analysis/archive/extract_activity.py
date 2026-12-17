"""Summarize local OpenCode events without running any submitted programs.

Run in the original checkout with the archived agent logs available.
Export counts and, optionally, ordered tool events. Review text stays local.
"""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

TOOLS = {
    "build": re.compile(r"(?<![\w.-])build\.sh\b"),
    "run": re.compile(r"(?<![\w.-])run\.sh\b"),
    "input": re.compile(r"(?<![\w.-])inputs/"),
    "timer": re.compile(
        r"(?<![\w.])time(?:\s|$)|\btime\.(?:perf_counter|monotonic|time)(?:_ns)?\s*\(|\b(?:hyperfine|perf stat)\b|\bdate\s+\+%s"
    ),
}


EVENT_TOOLS = {"bash", "edit", "write", "read", "apply_patch", "glob", "grep", "task", "todowrite"}


def tool_record(part):
    """Keep only reviewed tool and status names and a duration in milliseconds."""
    state = part["state"]
    tool, status = part["tool"], state["status"]
    if tool not in EVENT_TOOLS or status not in {"completed", "error"}:
        raise ValueError("Unexpected tool or status in the event export")
    times = state.get("time") or {}
    start, end = times.get("start"), times.get("end")
    if start is None or end is None:
        return tool, status, None
    if type(start) is not int or type(end) is not int or not 0 < start <= end:
        raise ValueError("Invalid event timing")
    return tool, status, end - start


def count(path, *, records=None):
    events, tools, hits = Counter(), Counter(), Counter()
    last = ""
    seen = set()
    with path.open(errors="replace") as stream:
        for line in stream:
            if not re.search(r'"(?:step_finish|text|tool_use)"', line[:70]):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                try:
                    # Mask an already redacted numeric field as a whole, including
                    # partial timestamps. Leave unavailable durations blank.
                    event = json.loads(
                        re.sub(r"(:\s*)\d*\[REDACTED\]\d*(?=\s*[,}])", r"\1null", line)
                    )
                    events["repaired"] += 1
                except json.JSONDecodeError:
                    events["invalid"] += 1
                    continue
            kind = event["type"]
            part = event.get("part") or {}
            events[kind] += 1
            if kind == "text":
                last = part.get("text", "")
            if kind != "tool_use":
                continue
            key = part.get("id")
            if key and key in seen:
                events["duplicates"] += 1
                continue
            seen.add(key)
            tool = part["tool"]
            tools[tool] += 1
            if records is not None:
                records.append(tool_record(part))
            if tool == "bash":
                cmd = part["state"].get("input", {}).get("command") or ""
                if not isinstance(cmd, str):
                    raise ValueError("Unexpected shell event")
                for label, pattern in TOOLS.items():
                    hits[label] += int(bool(pattern.search(cmd)))
    return dict(
        steps=events["step_finish"],
        tools=sum(tools.values()),
        bash=tools["bash"],
        **{key: hits[key] for key in TOOLS},
        text_events=events["text"],
        masked_numeric=events["repaired"],
        invalid=events["invalid"],
        duplicate_events=events["duplicates"],
    ), last


GEOM = re.compile(r"\b(?:geometric[\s-]+mean|geo[\s-]*mean|gmean)\b", re.I)
DEV = re.compile(r"\b(?:dev(?:elopment)?|supplied|provided|visible|inputs/)\b", re.I)
MULT = re.compile(r"(?<![\d.,\-\u2013\u2014/])(\d+(?:\.\d+)?)\s*[x×](?![A-Za-z])", re.I)


def estimate(text):
    """Screen the last recorded text event for a local development estimate."""
    text = " ".join(text.replace("*", "").replace("×", "x").split())
    matches = list(GEOM.finditer(text))
    if len(matches) != 1:
        return
    m = matches[0]
    left, right = m.span()
    window = text[max(0, left - 72) : right + 72]
    if not DEV.search(window):
        return
    ratios = list(MULT.finditer(text[max(0, left - 38) : right + 42]))
    if len(ratios) == 1 and float(ratios[0][1]) > 0:
        return float(ratios[0][1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--local-review", type=Path, help="Optional private file for screening final messages"
    )
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tool-events", type=Path, help="Write the ordered tool event CSV")
    p.add_argument("--screen", type=Path)
    args = p.parse_args()
    rows, messages = [], {}
    tool_rows = []
    for r in json.loads(args.manifest.read_text())["results"]:
        task = r["task"].split("/")[-1]
        model, trial = r["model"], r["round"]
        path = Path(r["source_trial"])
        if not path.is_dir():
            path = args.manifest.parent / model / r["job"] / r["source_trial_name"]
        records = [] if args.tool_events else None
        counts, msg = count(path / "agent/opencode.txt", records=records)
        if records is not None:
            for index, record in enumerate(records, start=1):
                tool_rows.append((task, model, trial, index, *record))
        rows.append(dict(task=task, model=model, trial=trial, **counts))
        messages[f"{task}__{model}__r{trial}"] = msg
    assert len(messages) == len(rows)
    assert all(not x["invalid"] and not x["duplicate_events"] for x in rows)
    with args.output.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    if args.tool_events:
        with args.tool_events.open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["task", "model", "trial", "event", "tool", "status", "elapsed_ms"])
            writer.writerows(tool_rows)
    if args.screen:
        with args.screen.open() as f:
            reviewed = {x["run_id"]: x for x in csv.DictReader(f)}
        candidates = {k: estimate(v) for k, v in messages.items() if estimate(v)}
        assert set(candidates) == set(reviewed)
        for k, v in candidates.items():
            if reviewed[k]["review"] == "retained":
                assert v == float(reviewed[k]["reported"])
    if args.local_review:
        args.local_review.write_text(json.dumps(messages, ensure_ascii=False))
    print(len(rows), "logs summarized")


if __name__ == "__main__":
    main()

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from policy import MODES, ROOT, read_data
from resolve import resolve


FIELDS = ("state", "rules", "decision", "missing")
FENCED_JSON = re.compile(r"\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\s*", re.DOTALL)


def parse_unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate field: {key}")
        result[key] = value
    return result


def compare(record, expected, *, allow_fence=False):
    if record["finish_reason"] != "stop":
        return ("incomplete",)
    content = record["content"]
    if allow_fence and isinstance(content, str):
        match = FENCED_JSON.fullmatch(content)
        if match:
            content = match.group(1)
    try:
        actual = json.loads(content, object_pairs_hook=parse_unique)
    except (TypeError, ValueError):
        return ("format",)
    if not isinstance(actual, dict) or set(actual) != set(FIELDS):
        return ("format",)
    if actual["state"] not in ("answer", "clarify", "escalate"):
        return ("format",)
    if actual["decision"] is not None and not isinstance(actual["decision"], str):
        return ("format",)
    for field in ("rules", "missing"):
        values = actual[field]
        if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
            return ("format",)
        actual[field] = sorted(values)
    return tuple(field for field in FIELDS if actual[field] != expected[field])


def score(path):
    expected = read_data("expected.json")
    cases = read_data("cases.json")
    case_ids = [case["id"] for case in cases]
    if len(case_ids) != len(expected) or set(case_ids) != set(expected):
        raise ValueError("case IDs and reference decisions disagree")
    pairs = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        key = (record["case"], record["mode"])
        if key in pairs:
            raise ValueError(f"duplicate response: {key}")
        pairs[key] = record
    if set(pairs) != {(case, mode) for case in case_ids for mode in MODES}:
        raise ValueError("capture must contain exactly one response per case and mode")

    totals = {mode: Counter() for mode in MODES}
    print("case\tbasic\tassistant\tfiltered")
    for case in case_ids:
        cells = []
        for mode in MODES:
            record = pairs[case, mode]
            problems = compare(record, expected[case])
            totals[mode].update(problems or ("pass",))
            if not compare(record, expected[case], allow_fence=True):
                totals[mode]["unfenced_pass"] += 1
            cells.append(",".join(problems) or "OK")
        print("\t".join((case, *cells)))
    summary_fields = ("pass", "unfenced_pass", "format", "incomplete", *FIELDS)
    print("\n" + "\t".join(("mode", *summary_fields)))
    for mode, counts in totals.items():
        values = (str(counts[field]) for field in summary_fields)
        print("\t".join((mode, *values)))
    rules = read_data("rules.json")
    matched = sum(resolve(case, rules) == expected[case["id"]] for case in cases)
    print(f"\nregister\t{matched}/{len(case_ids)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score recorded responses against frozen decisions.")
    parser.add_argument("capture", nargs="?", type=Path, default=ROOT / "data/capture.jsonl")
    score(parser.parse_args().capture)

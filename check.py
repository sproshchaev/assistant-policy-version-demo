import argparse
from collections import Counter
import json
from pathlib import Path

from policy import MODES, ROOT, read_data


FIELDS = ("state", "rules", "decision", "missing")


def parse_unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate field: {key}")
        result[key] = value
    return result


def compare(record, expected):
    if record["finish_reason"] != "stop":
        return ("incomplete",)
    try:
        actual = json.loads(record["content"], object_pairs_hook=parse_unique)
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
    case_ids = [case["id"] for case in read_data("cases.json")]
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
            problems = compare(pairs[case, mode], expected[case])
            totals[mode].update(problems or ("pass",))
            cells.append(",".join(problems) or "OK")
        print("\t".join((case, *cells)))
    print("\nmode\tpass\tformat\tincomplete\tstate\trules\tdecision\tmissing")
    for mode, counts in totals.items():
        values = (str(counts[field]) for field in ("pass", "format", "incomplete", *FIELDS))
        print("\t".join((mode, *values)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score recorded responses against frozen decisions.")
    parser.add_argument("capture", nargs="?", type=Path, default=ROOT / "data/capture.jsonl")
    score(parser.parse_args().capture)

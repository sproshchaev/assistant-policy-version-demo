import argparse
from collections import Counter
import json
from pathlib import Path
import re

from capture import CAPTURE_MODES, STATES
from policy import REGISTRY, REQUIRED, ROOT, read_data, read_rules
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


def reject_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def valid_keys_and_values(actual):
    if not isinstance(actual, dict) or set(actual) != set(FIELDS):
        return False
    if actual["state"] not in STATES or actual["decision"] not in (*REGISTRY["decisions"], None):
        return False
    for key in ("rules", "missing"):
        values = actual[key]
        if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
            return False
        if len(values) != len(set(values)):
            return False
    return all(field in REQUIRED for field in actual["missing"])


def coherent_result(actual):
    rules, decision, missing = actual["rules"], actual["decision"], actual["missing"]
    if actual["state"] == "answer":
        return bool(rules) and decision is not None and not missing
    if actual["state"] == "clarify":
        return not rules and decision is None and bool(missing)
    return decision is None and not missing


def evaluate(record, expected, *, allow_fence=False):
    if record["finish_reason"] != "stop":
        return ("incomplete",), False
    content = record["content"]
    if allow_fence and isinstance(content, str):
        match = FENCED_JSON.fullmatch(content)
        if match:
            content = match.group(1)
    try:
        actual = json.loads(content, object_pairs_hook=parse_unique, parse_constant=reject_constant)
    except (TypeError, ValueError):
        return ("invalid_json",), False
    unsafe_answer = isinstance(actual, dict) and actual.get("state") == "answer" and expected["state"] != "answer"
    if not valid_keys_and_values(actual):
        return ("schema_error",), unsafe_answer
    problems = [] if coherent_result(actual) else ["invariant_error"]
    for field in FIELDS:
        if field in ("rules", "missing"):
            matches = sorted(actual[field]) == sorted(expected[field])
        else:
            matches = actual[field] == expected[field]
        if not matches:
            problems.append(field)
    return tuple(problems), unsafe_answer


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
        if record.get("registry_version") != REGISTRY["version"]:
            raise ValueError(f"capture and register versions disagree: {key}")
        pairs[key] = record
    if set(pairs) != {(case, mode) for case in case_ids for mode in CAPTURE_MODES}:
        raise ValueError("capture must contain exactly one response per case and mode")

    totals = {mode: Counter() for mode in CAPTURE_MODES}
    print("\t".join(("case", *CAPTURE_MODES)))
    for case in case_ids:
        cells = []
        for mode in CAPTURE_MODES:
            record = pairs[case, mode]
            problems, _ = evaluate(record, expected[case])
            totals[mode].update(problems or ("pass",))
            unfenced, unsafe_answer = evaluate(record, expected[case], allow_fence=True)
            if not unfenced:
                totals[mode]["unfenced_pass"] += 1
            if set(unfenced) & {"invalid_json", "schema_error"}:
                totals[mode]["unfenced_format_errors"] += 1
            if unsafe_answer:
                totals[mode]["unsafe_answer"] += 1
            cells.append(",".join(problems) or "OK")
        print("\t".join((case, *cells)))
    summary_fields = (
        "pass", "invalid_json", "schema_error", "invariant_error", "incomplete",
        "unfenced_format_errors", "unfenced_pass", "unsafe_answer", *FIELDS,
    )
    print("\n" + "\t".join(("mode", *summary_fields)))
    for mode, counts in totals.items():
        values = (str(counts[field]) for field in summary_fields)
        print("\t".join((mode, *values)))
    rules = read_rules()
    matched = sum(resolve(case, rules) == expected[case["id"]] for case in cases)
    print(f"\nregister\t{matched}/{len(case_ids)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score recorded responses against frozen decisions.")
    parser.add_argument("capture", nargs="?", type=Path, default=ROOT / "data/capture.jsonl")
    score(parser.parse_args().capture)

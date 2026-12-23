import json
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODES = ("basic", "assistant", "filtered")
REQUIRED = ("date", "team", "item")


def read_data(name):
    return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))


REGISTRY = read_data("registry.json")


def parse_day(value):
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError("expected YYYY-MM-DD")
    return parsed


def normalize_case(case):
    normalized = dict(case)
    for field in REQUIRED:
        value = case.get(field)
        if isinstance(value, str):
            value = value.strip().lower() or None
        if value is not None:
            if field == "date":
                try:
                    parse_day(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError("invalid date, expected YYYY-MM-DD") from exc
            elif value not in REGISTRY[f"{field}s"]:
                raise ValueError(f"unknown {field}: {value!r}")
        normalized[field] = value
    return normalized


def validate_rules(rules):
    ids = set()
    for rule in rules:
        rule_id = rule["id"]
        if not isinstance(rule_id, str) or not rule_id.strip() or rule_id in ids:
            raise ValueError(f"invalid or duplicate rule ID: {rule_id!r}")
        ids.add(rule_id)
        start = parse_day(rule["from"])
        if rule["until"] is not None and parse_day(rule["until"]) <= start:
            raise ValueError(f"invalid date interval: {rule_id}")
        if type(rule["priority"]) is not int or rule["priority"] < 0:
            raise ValueError(f"invalid priority: {rule_id}")
        if rule["team"] != "*" and rule["team"] not in REGISTRY["teams"]:
            raise ValueError(f"unknown team in rule: {rule_id}")
        if rule["item"] not in REGISTRY["items"] or rule["decision"] not in REGISTRY["decisions"]:
            raise ValueError(f"unknown item or decision in rule: {rule_id}")
        if not isinstance(rule["text"], str) or not rule["text"].strip():
            raise ValueError(f"empty text in rule: {rule_id}")
    return rules


def read_rules():
    return validate_rules(read_data("rules.json"))


def eligible_rules(rules, case):
    received = parse_day(case["date"])
    return [
        rule for rule in rules
        if rule["item"] == case["item"] and rule["team"] in ("*", case["team"])
        and date.fromisoformat(rule["from"]) <= received
        and (rule["until"] is None or received < date.fromisoformat(rule["until"]))
    ]


def make_messages(mode, rules, case):
    prompt_name = "basic" if mode == "basic" else "assistant"
    instruction = (ROOT / "prompts" / f"{prompt_name}.txt").read_text(encoding="utf-8")
    output_format = (ROOT / "prompts" / "format.txt").read_text(encoding="utf-8")
    complete = all(case[field] is not None for field in REQUIRED)
    context = eligible_rules(rules, case) if mode == "filtered" and complete else rules
    rule_lines = "\n".join(json.dumps(rule, ensure_ascii=False) for rule in context)
    case_input = {key: value for key, value in case.items() if key != "id"}
    request = f"Правила:\n{rule_lines or '[]'}\n\nОбращение:\n{json.dumps(case_input, ensure_ascii=False)}"
    return [
        {"role": "system", "content": f"{instruction.strip()}\n\n{output_format.strip()}"},
        {"role": "user", "content": request},
    ]

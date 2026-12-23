import json
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODES = ("basic", "assistant", "filtered")
REQUIRED = ("date", "team", "item")


def read_data(name):
    return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))


def eligible_rules(rules, case):
    if any(case[field] is None for field in REQUIRED):
        return rules
    received = date.fromisoformat(case["date"])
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
    context = eligible_rules(rules, case) if mode == "filtered" else rules
    rule_lines = "\n".join(json.dumps(rule, ensure_ascii=False) for rule in context)
    case_input = {key: value for key, value in case.items() if key != "id"}
    request = f"Правила:\n{rule_lines or '[]'}\n\nОбращение:\n{json.dumps(case_input, ensure_ascii=False)}"
    return [
        {"role": "system", "content": f"{instruction.strip()}\n\n{output_format.strip()}"},
        {"role": "user", "content": request},
    ]

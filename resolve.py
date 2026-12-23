import argparse
import json

from policy import REQUIRED, eligible_rules, read_data


def resolve(case, rules):
    missing = sorted(field for field in REQUIRED if case[field] is None)
    if missing:
        return {"state": "clarify", "rules": [], "decision": None, "missing": missing}

    candidates = eligible_rules(rules, case)
    if not candidates:
        return {"state": "escalate", "rules": [], "decision": None, "missing": []}

    priority = max(rule["priority"] for rule in candidates)
    applicable = [rule for rule in candidates if rule["priority"] == priority]
    references = sorted(rule["id"] for rule in applicable)
    decisions = {rule["decision"] for rule in applicable}
    if len(decisions) == 1:
        return {"state": "answer", "rules": references, "decision": decisions.pop(), "missing": []}
    return {"state": "escalate", "rules": references, "decision": None, "missing": []}


if __name__ == "__main__":
    cases = {case["id"]: case for case in read_data("cases.json")}
    parser = argparse.ArgumentParser(description="Resolve one control request by the register.")
    parser.add_argument("case", choices=cases)
    args = parser.parse_args()
    print(json.dumps(resolve(cases[args.case], read_data("rules.json")), ensure_ascii=False))

import argparse
import json

from policy import REQUIRED, eligible_rules, normalize_case, read_data, read_rules


def resolve(case, rules):
    case = normalize_case(case)
    missing = sorted(field for field in REQUIRED if case[field] is None)
    if missing:
        return {"state": "clarify", "rules": [], "decision": None, "missing": missing}

    candidates = eligible_rules(rules, case)
    if not candidates:
        return {"state": "escalate", "rules": [], "decision": None, "missing": []}

    priority = max(rule["priority"] for rule in candidates)
    applicable = [rule for rule in candidates if rule["priority"] == priority]
    references = sorted(rule["id"] for rule in applicable)
    terms = {(rule["decision"], rule["text"]) for rule in applicable}
    if len(terms) == 1:
        return {"state": "answer", "rules": references, "decision": applicable[0]["decision"], "missing": []}
    return {"state": "escalate", "rules": references, "decision": None, "missing": []}


if __name__ == "__main__":
    cases = {case["id"]: case for case in read_data("cases.json")}
    parser = argparse.ArgumentParser(description="Resolve one control request by the register.")
    parser.add_argument("case", choices=cases)
    args = parser.parse_args()
    print(json.dumps(resolve(cases[args.case], read_rules()), ensure_ascii=False))

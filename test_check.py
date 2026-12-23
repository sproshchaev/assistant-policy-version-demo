import json
from unittest import TestCase

from capture import OUTPUT_SCHEMA, make_payload
from check import evaluate
from policy import eligible_rules, make_messages, read_data, read_rules, validate_rules
from resolve import resolve


class PolicyTest(TestCase):
    def setUp(self):
        self.rules = read_rules()
        self.cases = {case["id"]: case for case in read_data("cases.json")}

    def ids_for(self, case):
        return [rule["id"] for rule in eligible_rules(self.rules, self.cases[case])]

    def test_boundary_and_wrong_item(self):
        self.assertEqual(self.ids_for("before"), ["LAP-1"])
        self.assertEqual(self.ids_for("boundary"), ["LAP-2"])
        self.assertEqual(self.ids_for("archive_studio"), ["LAP-1"])
        self.assertEqual(self.ids_for("monitor"), ["MON-2"])

    def test_preselection_keeps_competing_rules(self):
        self.assertEqual(self.ids_for("studio"), ["LAP-2", "LAP-S"])
        self.assertEqual(self.ids_for("conflict"), ["TRI-A", "TRI-B"])
        self.assertEqual(self.ids_for("no_rule"), [])
        for case_id in ("missing_team", "missing_date", "missing_item"):
            case = self.cases[case_id]
            self.assertEqual(make_messages("assistant", self.rules, case), make_messages("filtered", self.rules, case))

    def test_only_context_changes_with_filter(self):
        case = self.cases["boundary"]
        full = make_messages("assistant", self.rules, case)
        filtered = make_messages("filtered", self.rules, case)
        self.assertEqual(full[0], filtered[0])
        self.assertIn("LAP-1", full[1]["content"])
        self.assertNotIn("LAP-1", filtered[1]["content"])
        self.assertIn("LAP-2", filtered[1]["content"])

    def test_schema_changes_only_response_format(self):
        case = self.cases["studio"]
        filtered = make_payload("filtered", self.rules, case)
        constrained = make_payload("filtered_schema", self.rules, case)
        response = constrained.pop("response_format")
        self.assertEqual(response["type"], "json_schema")
        self.assertEqual(response["json_schema"]["schema"], OUTPUT_SCHEMA)
        self.assertEqual(constrained, filtered)

    def test_register_matches_frozen_cases(self):
        expected = read_data("expected.json")
        for case_id, case in self.cases.items():
            with self.subTest(case=case_id):
                self.assertEqual(resolve(case, self.rules), expected[case_id])

    def test_normalization_keeps_exception_and_missing_fields(self):
        case = self.cases["studio"]
        self.assertEqual(resolve({**case, "team": " Studio "}, self.rules)["rules"], ["LAP-S"])
        self.assertEqual(resolve({**case, "team": " "}, self.rules)["missing"], ["team"])
        self.assertEqual(resolve({"date": case["date"]}, self.rules)["missing"], ["item", "team"])
        for changes in ({"team": "*"}, {"team": "unknown"}, {"date": "2027-02-30"}, {"date": "20270110"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                resolve({**case, **changes}, self.rules)

    def test_effective_dates_and_rule_order(self):
        self.assertEqual(resolve({**self.cases["before"], "date": "2026-12-31"}, self.rules)["state"], "escalate")
        for case in self.cases.values():
            with self.subTest(case=case["id"]):
                self.assertEqual(resolve(case, self.rules), resolve(case, self.rules[::-1]))

    def test_equal_code_with_different_conditions_escalates(self):
        base = self.rules[1]
        other = {**base, "id": "OTHER", "text": "Забронируйте минимум за три дня."}
        case = self.cases["boundary"]
        self.assertEqual(resolve(case, [base, other])["state"], "escalate")
        self.assertEqual(resolve(case, [base, {**base, "id": "OTHER"}])["rules"], ["LAP-2", "OTHER"])

    def test_invalid_registry_entries(self):
        base = self.rules[0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_rules([base, base])
        for changes in ({"until": base["from"]}, {"priority": True}, {"team": "unknown"}, {"decision": "null"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_rules([{**base, **changes}])


class ScoreTest(TestCase):
    def setUp(self):
        self.expected = read_data("expected.json")["conflict"]

    def test_conflict_requires_both_references(self):
        actual = {**self.expected, "rules": ["TRI-B", "TRI-A"]}
        record = {"finish_reason": "stop", "content": json.dumps(actual)}
        self.assertEqual(evaluate(record, self.expected), ((), False))
        actual["rules"] = ["TRI-A"]
        record["content"] = json.dumps(actual)
        self.assertEqual(evaluate(record, self.expected), (("rules",), False))

    def test_rejects_duplicate_field_and_incomplete_output(self):
        content = json.dumps(self.expected).replace('"decision": null', '"decision": "x", "decision": null')
        self.assertEqual(evaluate({"finish_reason": "stop", "content": content}, self.expected), (("invalid_json",), False))
        record = {"finish_reason": "length", "content": json.dumps(self.expected)}
        self.assertEqual(evaluate(record, self.expected), (("incomplete",), False))

    def test_rejects_fenced_object_and_null_as_text(self):
        content = json.dumps(self.expected)
        record = {"finish_reason": "stop", "content": f"```json\n{content}\n```"}
        self.assertEqual(evaluate(record, self.expected), (("invalid_json",), False))
        self.assertEqual(evaluate(record, self.expected, allow_fence=True), ((), False))
        record["content"] = content.replace('"decision": null', '"decision": "null"')
        self.assertEqual(evaluate(record, self.expected), (("schema_error",), False))

    def test_separates_schema_invariants_and_unsafe_answer(self):
        record = {"finish_reason": "stop", "content": ""}
        result = {"state": "answer", "rules": [], "decision": "null", "missing": []}
        record["content"] = json.dumps(result)
        self.assertEqual(evaluate(record, self.expected), (("schema_error",), True))
        result["decision"] = "approval_required"
        record["content"] = json.dumps(result)
        self.assertEqual(evaluate(record, self.expected), (("invariant_error", "state", "rules", "decision"), True))
        result["rules"] = ["TRI-A", "TRI-A"]
        record["content"] = json.dumps(result)
        self.assertEqual(evaluate(record, self.expected), (("schema_error",), True))

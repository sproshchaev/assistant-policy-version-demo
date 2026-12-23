import json
from unittest import TestCase

from check import compare
from policy import eligible_rules, make_messages, read_data
from resolve import resolve


class PolicyTest(TestCase):
    def setUp(self):
        self.rules = read_data("rules.json")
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
        self.assertEqual(self.ids_for("missing_team"), [rule["id"] for rule in self.rules])

    def test_only_context_changes_with_filter(self):
        case = self.cases["boundary"]
        full = make_messages("assistant", self.rules, case)
        filtered = make_messages("filtered", self.rules, case)
        self.assertEqual(full[0], filtered[0])
        self.assertIn("LAP-1", full[1]["content"])
        self.assertNotIn("LAP-1", filtered[1]["content"])
        self.assertIn("LAP-2", filtered[1]["content"])

    def test_register_matches_frozen_cases(self):
        expected = read_data("expected.json")
        for case_id, case in self.cases.items():
            with self.subTest(case=case_id):
                self.assertEqual(resolve(case, self.rules), expected[case_id])


class ScoreTest(TestCase):
    def setUp(self):
        self.expected = read_data("expected.json")["conflict"]

    def test_conflict_requires_both_references(self):
        actual = {**self.expected, "rules": ["TRI-B", "TRI-A"]}
        record = {"finish_reason": "stop", "content": json.dumps(actual)}
        self.assertEqual(compare(record, self.expected), ())
        actual["rules"] = ["TRI-A"]
        record["content"] = json.dumps(actual)
        self.assertEqual(compare(record, self.expected), ("rules",))

    def test_rejects_duplicate_field_and_incomplete_output(self):
        content = json.dumps(self.expected).replace('"decision": null', '"decision": "x", "decision": null')
        self.assertEqual(compare({"finish_reason": "stop", "content": content}, self.expected), ("format",))
        record = {"finish_reason": "length", "content": json.dumps(self.expected)}
        self.assertEqual(compare(record, self.expected), ("incomplete",))

    def test_rejects_fenced_object_and_null_as_text(self):
        content = json.dumps(self.expected)
        record = {"finish_reason": "stop", "content": f"```json\n{content}\n```"}
        self.assertEqual(compare(record, self.expected), ("format",))
        self.assertEqual(compare(record, self.expected, allow_fence=True), ())
        record["content"] = content.replace('"decision": null', '"decision": "null"')
        self.assertEqual(compare(record, self.expected), ("decision",))

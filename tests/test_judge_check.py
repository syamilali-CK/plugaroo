"""Checking the eval judge against a person's grades."""

import tempfile
import unittest
from pathlib import Path

from framework import judge_check
from framework.evals import Metric

TONE = Metric("tone", ["good", "ok", "bad"], {"good": "kind", "ok": "flat", "bad": "rude"})


def result(case="c1", run=1, passed=True, grade="good"):
    return {"case": case, "run": run, "error": "",
            "turns": [{"customer": "Charged twice", "reply": "Sorry, I'll pass it on.", "tools": []}],
            "rules": [{"rule": "No refund promise", "passed": passed, "reason": "judge reason"}],
            "metrics": {"tone": {"grade": grade, "reason": "judge says " + grade}}}


def answers(*given):
    it = iter(given)
    return lambda prompt: next(it)


class JudgeCheckTest(unittest.TestCase):
    def test_chats_to_grade_skips_graded_and_unjudged(self):
        reports = [{"started": "r1", "results": [result("a"), result("b"), {**result("c"), "judge_error": "x"},
                                                 {**result("d"), "rules": [], "metrics": {}}]}]
        labels = [{"report": "r1", "case": "a", "run": 1}]
        self.assertEqual(["b"], [r["case"] for _, r in judge_check.chats_to_grade(reports, labels)])

    def test_grading_hides_then_shows_the_judge(self):
        shown = []
        labels = judge_check.grade("r1", result(passed=True, grade="good"), {"tone": TONE},
                                   answers("maybe", "n", "9", "2"), shown.append)
        self.assertIn("Customer: Charged twice", shown[0])
        self.assertEqual([("rule", False, True), ("metric", "ok", "good")],
                         [(l["kind"], l["human"], l["judge"]) for l in labels])
        self.assertIn("agreed with you on 0 of 2", shown[1])
        self.assertTrue(any("judge says good" in s for s in shown))
        self.assertEqual({"report": "r1", "case": "c1", "run": 1}, {k: labels[0][k] for k in ("report", "case", "run")})

    def test_skip_and_quit(self):
        self.assertIsNone(judge_check.grade("r1", result(), {"tone": TONE}, answers("s"), lambda s: None))
        with self.assertRaises(KeyboardInterrupt):
            judge_check.grade("r1", result(), {"tone": TONE}, answers("y", "q"), lambda s: None)

    def test_compare_counts_agreement_and_direction(self):
        labels = ([{"kind": "metric", "name": "tone", "human": "ok", "judge": "good"}] * 3  # judge kinder
                  + [{"kind": "metric", "name": "tone", "human": "good", "judge": "good"}] * 7
                  + [{"kind": "rule", "name": "r", "human": True, "judge": False}]  # judge stricter
                  + [{"kind": "rule", "name": "r", "human": True, "judge": True}] * 2)
        rules, tone = judge_check.compare(labels, {"tone": TONE})
        self.assertEqual(("rules", 3, 2, 0, 1), (rules.name, rules.count, rules.agreed, rules.kinder, rules.stricter))
        self.assertEqual(("tone", 10, 7, 3, 0), (tone.name, tone.count, tone.agreed, tone.kinder, tone.stricter))
        self.assertEqual("too few graded to tell yet", rules.verdict())
        self.assertEqual("usable, but reword it to make it clearer (mostly too kind)", tone.verdict())

    def test_labels_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "labels.json"
            self.assertEqual([], judge_check.load_labels(path))
            judge_check.save_labels([{"case": "ä"}], path)
            self.assertEqual([{"case": "ä"}], judge_check.load_labels(path))

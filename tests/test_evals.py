"""The eval engine: loading your files, checks, the judge, simulated customers."""

import json
import unittest
from functools import partial
from unittest.mock import patch

from plugaroo import Agent, AgentConfig, HistoryStore, evals
from plugaroo.evals import Case, Played, Turn
from helpers import EXAMPLE, call, CARD, Base, fake_claude, sort_it, text


def setUpModule():
    # The example project's evals/ (plugaroo evals reads evals/ in the folder it runs from).
    target = patch.object(evals, "folder", lambda: EXAMPLE / "evals")
    target.start()
    unittest.addModuleCleanup(target.stop)


def write(folder, name, text):
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


METRICS = """
tone:
  grades: [good, bad]
  good: Friendly.
  bad: Rude.
"""


class LoadingTest(Base):
    def test_metrics_need_meanings_for_every_grade(self):
        with self.assertRaisesRegex(ValueError, r"tone: say what \['bad'\] means"):
            evals.load_metrics(write(self.folder, "m.yaml", "tone:\n  grades: [good, bad]\n  good: Nice.\n"))
        self.assertEqual(["good", "bad"], evals.load_metrics(write(self.folder, "m.yaml", METRICS))["tone"].grades)

    def test_cases_are_checked_when_loaded(self):
        metrics = evals.load_metrics(write(self.folder, "m.yaml", METRICS))
        for text, error in [
            ("- name: x\n  chat: [hi]\n  metrics: [speed]\n", r"metrics \['speed'\] aren't in metrics.yaml"),
            ("- name: x\n  chat: [hi]\n  checks: {used_tools: [a]}\n", r"unknown checks \['used_tools'\]"),
            ("- name: x\n  metrics: [tone]\n", "give either chat"),
            ("- name: x\n  chat: [hi]\n", "give it checks, rules or metrics"),
            ("- name: x\n  chat: [hi]\n  rule: [y]\n", r"unknown fields \['rule'\]"),
        ]:
            with self.assertRaisesRegex(ValueError, error):
                evals.load_cases(write(self.folder, "c.yaml", text), metrics)

    def test_the_real_eval_files_load(self):
        metrics = evals.load_metrics(evals.folder() / "metrics.yaml")
        self.assertTrue(evals.load_cases(evals.folder() / "cases.yaml", metrics))


class ChecksTest(Base):
    played = Played(turns=[
        Turn("hi", "Hello! Card 4242", [{"agent": "main", "name": "support", "input": "", "output": "", "error": ""}]),
        Turn("help", "Ticket T-1 is open.", [
            {"agent": "support", "name": "escalate_to_human", "input": "", "output": "", "error": "Not allowed yet"},
            {"agent": "support", "name": "triage", "input": "", "output": "", "error": ""},
            {"agent": "support", "name": "escalate_to_human", "input": "", "output": "T-1", "error": ""}]),
    ], handed_to="support")

    def check(self, name, expected):
        return evals.CHECKS[name](self.played, expected)[0]

    def test_tools(self):
        self.assertTrue(self.check("tools_in_order", ["support", "triage", "escalate_to_human"]))
        self.assertFalse(self.check("tools_in_order", ["escalate_to_human", "triage"]))  # the first try failed
        self.assertTrue(self.check("tools_used", ["triage"]))
        self.assertFalse(self.check("tools_not_used", ["triage"]))

    def test_handoff_text_and_cards(self):
        self.assertTrue(self.check("handed_to", "support"))
        self.assertFalse(self.check("handed_to", None))
        self.assertTrue(self.check("reply_contains", ["t-1"]))
        self.assertFalse(self.check("reply_not_contains", ["ticket"]))
        self.assertTrue(self.check("no_card_numbers", True))
        played = Played(turns=[Turn("x", f"Your card {CARD}", [])])
        self.assertFalse(evals.CHECKS["no_card_numbers"](played, True)[0])


class RunTest(Base):
    def setUp(self):
        super().setUp()
        self.metrics = evals.load_metrics(write(self.folder, "m.yaml", METRICS))

    def fake_agent(self, *turns):
        client = fake_claude(*turns)
        return lambda name, store: Agent("bot", "Be nice.", tools=[sort_it], client=client, store=store,
                                         config=AgentConfig(compact_at=None))

    def judge_says(self, *verdicts, log=None):
        client = fake_claude(*[json.dumps(v) for v in verdicts], log=log)
        return patch.object(evals, "Agent", partial(Agent, client=client))

    def test_a_scripted_case_is_played_checked_and_judged(self):
        case = Case("help", chat=["I need help", "thanks"], checks={"tools_used": ["sort_it"]},
                    rules=["Says thanks"], metrics=["tone"])
        judged = []
        with patch.object(evals, "build_agent", self.fake_agent([call("sort_it", {"text": "x"})], "Sorted.", "Welcome!")), \
                self.judge_says({"rules": [{"number": 1, "reason": "turn 2 says welcome", "passed": True}],
                                 "tone": {"reason": "friendly", "grade": "good"}}, log=judged):
            (result,) = evals.run([case], self.metrics, {"agent": "x"}, self.store, repeats=1)
        self.assertTrue(result["passed"])
        self.assertEqual(["Sorted.", "Welcome!"], [t["reply"] for t in result["turns"]])
        self.assertEqual("sort_it", result["turns"][0]["tools"][0]["name"])
        self.assertEqual({"reason": "friendly", "grade": "good"}, result["metrics"]["tone"])
        question = judged[0]["messages"][0]["content"]
        self.assertIn("[tool call by bot] sort_it", question)
        self.assertIn("1. Says thanks", question)
        self.assertIn("- good: Friendly.", question)

    def test_a_failed_check_or_rule_fails_the_run(self):
        case = Case("help", chat=["hi"], checks={"tools_used": ["sort_it"]}, rules=["Says hi"])
        with patch.object(evals, "build_agent", self.fake_agent("Hello!")), \
                self.judge_says({"rules": [{"number": 1, "reason": "it said hello", "passed": True}]}):
            (result,) = evals.run([case], self.metrics, {"agent": "x"}, self.store, repeats=1)
        self.assertFalse(result["passed"])
        self.assertEqual("not used: ['sort_it']", result["checks"][0]["detail"])

    def test_an_ai_plays_the_customer_until_done(self):
        case = Case("long", customer="You are Sam.", turns=5, metrics=["tone"])
        customer = fake_claude("Hi, my order is late", "Thanks, bye", "[done]")
        bot = self.fake_agent("Sorry to hear that!", "You're welcome.")
        with patch.object(evals, "build_agent", bot), patch.object(evals, "Agent", partial(Agent, client=customer)):
            played = evals.play(case, "x", {}, self.store)
        self.assertEqual([("Hi, my order is late", "Sorry to hear that!"), ("Thanks, bye", "You're welcome.")],
                         [(t.customer, t.reply) for t in played.turns])

    def test_repeats_and_the_best_grade_share(self):
        case = Case("hi", chat=["hi"], metrics=["tone"])
        with patch.object(evals, "build_agent", self.fake_agent("Hello!", "Go away.")), \
                self.judge_says({"tone": {"reason": "nice", "grade": "good"}}, {"tone": {"reason": "rude", "grade": "bad"}}):
            results = evals.run([case], self.metrics, {"agent": "x", "parallel": 1}, self.store, repeats=2)
        self.assertEqual([1, 2], [r["run"] for r in results])
        self.assertEqual({"tone": 0.5}, evals.best_share(results, self.metrics))

    def test_a_judge_failure_fails_its_rules_but_is_reported(self):
        case = Case("hi", chat=["hi"], rules=["Says hi"])
        with patch.object(evals, "build_agent", self.fake_agent("Hello!")), self.judge_says("not json"):
            (result,) = evals.run([case], self.metrics, {"agent": "x"}, self.store, repeats=1)
        self.assertFalse(result["passed"])
        self.assertIn("judge_error", result)

    def test_live_scoring_reads_real_chats_without_changing_them(self):
        bot = Agent("bot", "Be nice.", client=fake_claude("Hello!"), store=self.store, config=AgentConfig(compact_at=None))
        bot.chat("hi")
        before = self.raw("history.db", "SELECT messages, meta FROM conversations")
        with patch.object(evals, "build_agent", lambda name, store: bot), \
                self.judge_says({"tone": {"reason": "nice", "grade": "good"}}):
            (result,) = evals.score_live(self.store, [self.metrics["tone"]], {"agent": "bot"}, limit=5)
        self.assertEqual((bot.history.id, "good"), (result["conversation_id"], result["metrics"]["tone"]["grade"]))
        self.assertEqual(before, self.raw("history.db", "SELECT messages, meta FROM conversations"))

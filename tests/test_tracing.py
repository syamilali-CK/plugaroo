"""Tracing: every agent, model call and tool call of a message, saved as one tree."""

import json
import logging
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import anthropic
import httpx2
from pydantic import BaseModel

from framework import Agent, AgentConfig, tool, tracing
from test_framework import call, sse, text


def fake_client(*replies):
    queue = list(replies)

    def handle(request):
        reply = queue.pop(0)
        if isinstance(reply, int):
            return httpx2.Response(reply, json={"type": "error", "error": {"type": "x", "message": "x"}})
        return httpx2.Response(200, text=sse(*reply), headers={"content-type": "text/event-stream"})

    return anthropic.Anthropic(api_key="test", max_retries=0,
                               http_client=httpx2.Client(transport=httpx2.MockTransport(handle)))


class Question(BaseModel):
    question: str


class TracingTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for target in (patch.object(tracing, "DB_PATH", Path(folder.name, "traces.db")),
                       patch.dict(os.environ, {"AGENT_TRACING": "on"})):
            target.start()
            self.addCleanup(target.stop)

    def agent(self, name, *replies, **kwargs):
        return Agent(name, "Be nice.", client=fake_client(*replies), config=AgentConfig(), **kwargs)

    def test_a_sub_agent_is_part_of_the_same_trace(self):
        helper = self.agent("helper", ([text("42")], "end_turn"))

        @tool
        def ask_helper(q: Question) -> str:
            """Ask the helper."""
            return helper.chat(q.question).text

        boss = self.agent("boss", ([call("ask_helper", {"question": "6 x 7?"})], "tool_use"),
                          ([text("It's 42")], "end_turn"), tools=[ask_helper])
        reply = boss.chat("What is 6 x 7?")

        spans = tracing.load_trace(reply.trace_id)
        tree = {s["id"]: s for s in spans}
        path = lambda s: [s["kind"] + ":" + s["name"]] if s["parent_id"] is None else \
            path(tree[s["parent_id"]]) + [s["kind"] + ":" + s["name"]]
        self.assertEqual(
            [["agent:boss"], ["agent:boss", "model:test"], ["agent:boss", "tool:ask_helper"],
             ["agent:boss", "tool:ask_helper", "agent:helper"],
             ["agent:boss", "tool:ask_helper", "agent:helper", "model:test"], ["agent:boss", "model:test"]],
            [path(s) for s in spans])
        root = spans[0]
        self.assertEqual(("What is 6 x 7?", "It's 42"), (root["input"], root["output"]))
        tool_span = next(s for s in spans if s["kind"] == "tool")
        self.assertEqual(({"question": "6 x 7?"}, "42"), (json.loads(tool_span["input"]), tool_span["output"]))

        totals = tracing.Totals.of(spans)  # every fake call: 10 in + 5 cached, 3 out
        self.assertEqual((3, 30, 15, 9), (totals.model_calls, totals.input_tokens, totals.cache_read_tokens,
                                          totals.output_tokens))
        self.assertEqual(reply.trace_id, tracing.recent_traces()[0]["trace_id"])

    def test_each_message_is_its_own_trace(self):
        agent = self.agent("a", ([text("1")], "end_turn"), ([text("2")], "end_turn"))
        first, second = agent.chat("one"), agent.chat("two")
        self.assertNotEqual(first.trace_id, second.trace_id)
        self.assertEqual(2, len(tracing.recent_traces(conversation_id=agent.history.id)))

    def test_errors_are_recorded(self):
        @tool
        def broken(q: Question) -> str:
            """Fails."""
            raise ValueError("nope")

        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        agent = self.agent("a", ([call("broken", {"question": "x"})], "tool_use"), ([text("sorry")], "end_turn"),
                           500, tools=[broken])
        spans = tracing.load_trace(agent.chat("go").trace_id)
        self.assertIn("failed unexpectedly", next(s for s in spans if s["kind"] == "tool")["error"])

        with self.assertRaises(anthropic.InternalServerError):
            agent.chat("again")
        failed = tracing.recent_traces()[0]
        self.assertIn("InternalServerError", failed["error"])

    def test_turned_off(self):
        with patch.dict(os.environ, {"AGENT_TRACING": "off"}):
            self.agent("a", ([text("hi")], "end_turn")).chat("hello")
        self.assertEqual([], tracing.recent_traces())

    def test_a_broken_trace_store_never_breaks_the_chat(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        with patch.object(tracing, "_connect", side_effect=OSError("disk full")):
            self.assertEqual("hi", self.agent("a", ([text("hi")], "end_turn")).chat("hello").text)

    def test_cost_estimate(self):
        totals = tracing.Totals(model_calls=1, input_tokens=1_000_000, cache_read_tokens=1_000_000,
                                cache_write_tokens=0, output_tokens=100_000)
        self.assertIsNone(totals.cost())
        with patch.dict(os.environ, {"AGENT_PRICE_INPUT": "4", "AGENT_PRICE_OUTPUT": "20"}):
            self.assertAlmostEqual(4 + 0.4 + 2, totals.cost())
            self.assertIn("~$6.4000", totals.describe())


if __name__ == "__main__":
    unittest.main()

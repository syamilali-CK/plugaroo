"""Hooks (plugaroo/hooks.py): your own functions run on every reply and every tool result.
Uses the same fake model API as test_framework.py; no AWS access needed."""

import dataclasses
import re
import unittest

from pydantic import ValidationError

from plugaroo import HookContext, HookError, Hooks, ToolResult, tracing
from helpers import text, call, reply, City, weather
from tests import test_framework as base
from tests.test_framework import City, call, setUpModule, text, weather  # noqa: F401  (setUpModule: temp traces)


def upper(text: str, ctx: HookContext) -> str:
    return text.upper()


def footer(text: str, ctx: HookContext) -> str:
    return text + " | " + ctx.agent


def hide_city(result: ToolResult, ctx: HookContext) -> ToolResult:
    return dataclasses.replace(result, text=re.sub(r"Rome", "[city]", result.text))


class HooksTest(unittest.TestCase):
    agent = base.FrameworkTest.agent  # the fake model API
    tool_result = base.FrameworkTest.tool_result

    def test_off_by_default(self):
        agent = self.agent(([text("Hi")], "end_turn"))
        self.assertFalse(agent.hooks)
        self.assertEqual("Hi", agent.chat("hello").text)

    def test_on_reply_hooks_chain_in_order(self):
        agent = self.agent(([text("hi")], "end_turn"), hooks=Hooks(on_reply=[upper, footer]))
        self.assertEqual("HI | test", agent.chat("hello").text)
        # the model's own words stay in its history
        self.assertEqual("hi", agent.history.messages[-1]["content"][0]["text"])

    def test_single_function_is_allowed(self):
        self.assertEqual((upper,), Hooks(on_reply=upper).on_reply)

    def test_after_tool_changes_what_the_model_reads(self):
        seen = []

        def spy(result: ToolResult, ctx: HookContext) -> ToolResult:
            seen.append((result.name, result.input, result.text, result.is_error, ctx.agent, ctx.conversation_id))
            return result

        agent = self.agent(([call("weather", {"city": "Rome"})], "tool_use"), ([text("ok")], "end_turn"),
                           tools=[weather], hooks=Hooks(after_tool=[hide_city, spy]))
        agent.chat("weather?")
        self.assertEqual("Sunny in [city]", self.tool_result()["content"])
        self.assertEqual([("weather", {"city": "Rome"}, "Sunny in [city]", False, "test", agent.history.id)], seen)

    def test_after_tool_can_mark_an_error(self):
        def refuse(result, ctx):
            return dataclasses.replace(result, text="Blocked.", is_error=True)

        agent = self.agent(([call("weather", {"city": "Rome"})], "tool_use"), ([text("ok")], "end_turn"),
                           tools=[weather], hooks=Hooks(after_tool=refuse))
        agent.chat("weather?")
        self.assertEqual(("Blocked.", True), (self.tool_result()["content"], self.tool_result()["is_error"]))

    def test_failing_hook_stops_the_turn_and_is_forgotten(self):
        def broken(text, ctx):
            raise ValueError("bad")

        agent = self.agent(([text("hi")], "end_turn"), hooks=Hooks(on_reply=broken))
        with self.assertRaisesRegex(HookError, "broken failed: ValueError: bad"):
            agent.chat("hello")
        self.assertEqual([], agent.history.messages)

    def test_failing_tool_hook_stops_the_turn(self):
        agent = self.agent(([call("weather", {"city": "Rome"})], "tool_use"), tools=[weather],
                           hooks=Hooks(after_tool=lambda r, c: 1 / 0))
        with self.assertRaises(HookError):
            agent.chat("weather?")
        self.assertEqual([], agent.history.messages)

    def test_wrong_return_type_is_an_error(self):
        agent = self.agent(([text("hi")], "end_turn"), hooks=Hooks(on_reply=lambda t, c: None))
        with self.assertRaisesRegex(HookError, "must return str"):
            agent.chat("hello")
        agent = self.agent(([call("weather", {"city": "Rome"})], "tool_use"), tools=[weather],
                           hooks=Hooks(after_tool=lambda r, c: r.text))
        with self.assertRaisesRegex(HookError, "ToolResult"):
            agent.chat("weather?")
        agent = self.agent(([call("weather", {"city": "Rome"})], "tool_use"), tools=[weather],
                           hooks=Hooks(after_tool=lambda r, c: dataclasses.replace(r, name="other")))
        with self.assertRaisesRegex(HookError, "tool name"):
            agent.chat("weather?")

    def test_bad_setup_fails_at_startup(self):
        with self.assertRaises(TypeError):
            Hooks(on_reply=["not a function"])
        with self.assertRaises(TypeError):
            self.agent(hooks={"on_reply": upper})

    def test_output_schema_is_checked_after_the_hooks(self):
        rome = lambda t, c: t.replace("rome", "Rome")
        agent = self.agent(([text('{"city": "rome"}')], "end_turn"), output_schema=City, hooks=Hooks(on_reply=rome))
        self.assertEqual(City(city="Rome"), agent.chat("x").output)
        agent = self.agent(([text('{"city": "Rome"}')], "end_turn"), output_schema=City,
                           hooks=Hooks(on_reply=lambda t, c: "not json"))
        with self.assertRaises(ValidationError):
            agent.chat("x")

    def test_hook_runs_are_traced(self):
        agent = self.agent(([text("hi")], "end_turn"), hooks=Hooks(on_reply=upper))
        reply = agent.chat("hello")
        hooks = [s for s in tracing.load_trace(reply.trace_id) if s["kind"] == "hook"]
        self.assertEqual([("upper", "hi", "HI")], [(s["name"], s["input"], s["output"]) for s in hooks])

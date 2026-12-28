"""Run with: python -m unittest discover tests   (no AWS access needed)

Uses the real SDK against a fake HTTP server, so streaming and parsing are exercised too.
"""

import json
import logging
import os
import sys
import types
import tempfile
import re
import unittest
from pathlib import Path
from unittest.mock import patch

import anthropic
import httpx2
from pydantic import BaseModel, ValidationError

# Many tests send a server error to check what happens when a call fails: no retries, unless a
# test asks for them (AgentConfig(max_retries=...)). Set before any AgentConfig is made.
os.environ["AGENT_MAX_RETRIES"] = "0"

from framework import Agent, AgentConfig, History, HistoryStore, Specialist, ToolError, tool, tracing


def setUpModule():
    # Keep test traces out of data/traces.db.
    global _traces
    _traces = tempfile.TemporaryDirectory()
    target = patch.object(tracing, "DB_PATH", Path(_traces.name, "traces.db"))
    target.start()
    unittest.addModuleCleanup(target.stop)
    unittest.addModuleCleanup(_traces.cleanup)
from framework.prompt import render_prompt
from framework.agent import SAFETY

SAFE = "\n\n" + render_prompt(SAFETY)  # added to every agent's system prompt


def text(value):
    return {"type": "text", "text": value}


def call(name, args, id="toolu_1"):
    return {"type": "tool_use", "id": id, "name": name, "input": args}


def sse(blocks, stop_reason):
    events = [{"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "test", "content": [],
        "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 0, "cache_read_input_tokens": 5}}}]
    for i, block in enumerate(blocks):
        if block["type"] == "text":
            empty, delta = {**block, "text": ""}, {"type": "text_delta", "text": block["text"]}
        else:
            empty, delta = {**block, "input": {}}, {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        events += [{"type": "content_block_start", "index": i, "content_block": empty},
                   {"type": "content_block_delta", "index": i, "delta": delta},
                   {"type": "content_block_stop", "index": i}]
    events += [{"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": 3}}, {"type": "message_stop"}]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


class City(BaseModel):
    city: str


@tool
def weather(query: City) -> str:
    """Get the weather."""
    if query.city == "Atlantis":
        raise ToolError("No such city")
    if query.city == "Crash":
        raise RuntimeError("secret detail")
    return f"Sunny in {query.city}"


class FrameworkTest(unittest.TestCase):
    def agent(self, *replies, **kwargs):
        """An agent whose API returns `replies` in order; requests are kept in self.requests."""
        self.requests = []
        queue = list(replies)

        def handle(request):
            self.requests.append(json.loads(request.content))
            reply = queue.pop(0)
            if isinstance(reply, int):
                return httpx2.Response(reply, json={"type": "error", "error": {"type": "x", "message": "x"}})
            return httpx2.Response(200, text=sse(*reply), headers={"content-type": "text/event-stream"})

        client = anthropic.Anthropic(
            api_key="test", max_retries=0, http_client=httpx2.Client(transport=httpx2.MockTransport(handle)))
        kwargs.setdefault("prompt", "Be nice.")
        return Agent("test", client=client, config=AgentConfig(), **kwargs)

    def tool_result(self):
        return self.requests[1]["messages"][-1]["content"][0]

    def test_chat_streams_and_keeps_history(self):
        agent = self.agent(([text("Hi")], "end_turn"), ([text("Bye")], "end_turn"))
        seen = []
        reply = agent.chat("hello", seen.append)
        agent.chat("bye")
        self.assertEqual(("Hi", ["Hi"], 15, 3), (reply.text, seen, reply.input_tokens, reply.output_tokens))
        self.assertEqual(["user", "assistant", "user"], [m["role"] for m in self.requests[1]["messages"]])

    def test_tool_loop_returns_parallel_results_together(self):
        agent = self.agent(
            ([call("weather", {"city": "Rome"}, "a"), call("weather", {"city": "Oslo"}, "b")], "tool_use"),
            ([text("Both sunny")], "end_turn"), tools=[weather])
        reply = agent.chat("weather?")
        self.assertEqual("Both sunny", reply.text)
        self.assertEqual(30, reply.input_tokens)
        results = self.requests[1]["messages"][-1]["content"]
        self.assertEqual([("a", "Sunny in Rome"), ("b", "Sunny in Oslo")],
                         [(r["tool_use_id"], r["content"]) for r in results])

    def test_tool_errors_go_back_to_the_model(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        for args, expected in (({"city": "Atlantis"}, "No such city"), ({}, "Invalid input"),
                               ({"city": "Crash"}, "failed unexpectedly")):
            with self.subTest(args):
                agent = self.agent(([call("weather", args)], "tool_use"), ([text("ok")], "end_turn"), tools=[weather])
                agent.chat("weather?")
                self.assertTrue(self.tool_result()["is_error"])
                self.assertIn(expected, self.tool_result()["content"])
                self.assertNotIn("secret", self.tool_result()["content"])

    def test_tool_can_take_the_conversation(self):
        seen = []

        @tool
        def peek(query: City, history: History) -> str:
            """Peek."""
            seen.extend(history.transcript())
            return "ok"

        agent = self.agent(([call("peek", {"city": "Rome"})], "tool_use"), ([text("done")], "end_turn"), tools=[peek])
        agent.chat("look")
        self.assertEqual([("user", "look")], seen)
        self.assertEqual(["city"], list(self.requests[0]["tools"][0]["input_schema"]["properties"]))

    def test_specialist_with_a_wrong_path_fails_at_startup(self):
        with self.assertRaises(ModuleNotFoundError):
            Specialist("x", "agents.does_not_exist", "x").as_tool()

    def test_reset_can_reuse_a_conversation_id(self):
        agent = self.agent()
        agent.reset(conversation_id="abc")
        self.assertEqual("abc", agent.history.id)

    def test_tools_are_switched_off_on_the_last_step(self):
        agent = self.agent(([call("weather", {"city": "Rome"})], "tool_use"), ([text("ok")], "end_turn"),
                           tools=[weather], max_steps=2)
        agent.chat("weather?")
        self.assertNotIn("tool_choice", self.requests[0])
        self.assertEqual({"type": "none"}, self.requests[1]["tool_choice"])

    def test_output_schema(self):
        agent = self.agent(([text('{"city": "Rome"}')], "end_turn"), ([text("nope")], "end_turn"), output_schema=City)
        self.assertEqual(City(city="Rome"), agent.chat(City(city="rome")).output)
        self.assertEqual("json_schema", self.requests[0]["output_config"]["format"]["type"])
        self.assertEqual('{"city":"rome"}', self.requests[0]["messages"][0]["content"])
        with self.assertRaises(ValidationError):
            agent.chat("again")
        self.assertEqual(2, len(agent.history.messages))

    def test_unusable_turns_are_forgotten(self):
        tool_call = [call("weather", {"city": "Rome"})]
        for replies in ([([], "refusal")], [(tool_call, "max_tokens")], [([], "max_tokens")],
                        [(tool_call, "tool_use"), ([], "refusal")]):
            with self.subTest(replies):
                agent = self.agent(*replies, tools=[weather])
                agent.chat("hi")
                self.assertEqual([], agent.history.messages)

    def test_failed_request_rolls_back_the_whole_turn(self):
        agent = self.agent(([call("weather", {"city": "Rome"})], "tool_use"), 500, tools=[weather])
        with self.assertRaises(anthropic.APIStatusError):
            agent.chat("hi")
        self.assertEqual([], agent.history.messages)

    def test_interrupt_rolls_back(self):
        @tool
        def stop(query: City) -> str:
            """Stops."""
            raise KeyboardInterrupt
        agent = self.agent(([call("stop", {"city": "Rome"})], "tool_use"), tools=[stop])
        with self.assertRaises(KeyboardInterrupt):
            agent.chat("hi")
        self.assertEqual([], agent.history.messages)

    def test_prompt_edits_apply_on_reset(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "prompt.md")
            path.write_text("Hello {{ name }}", encoding="utf-8")
            agent = self.agent(prompt=path, variables={"name": lambda: "Sam"})
            self.assertEqual("Hello Sam" + SAFE, agent.history.system)
            path.write_text("Goodbye {{name}}", encoding="utf-8")
            self.assertEqual("Hello Sam" + SAFE, agent.history.system)
            agent.reset()
            self.assertEqual("Goodbye Sam" + SAFE, agent.history.system)

    def test_saved_conversation_resumes_exactly(self):
        with tempfile.TemporaryDirectory() as folder:
            store = HistoryStore(Path(folder, "sub", "history.db"))
            first = self.agent(([call("weather", {"city": "Rome"})], "tool_use"), ([text("Sunny é")], "end_turn"),
                               tools=[weather], store=store)
            first.chat("weather?")
            sent = first.history.messages
            id = first.history.id
            self.assertEqual([id], [row[0] for row in store.recent("test")])

            second = self.agent(([text("Yes")], "end_turn"), tools=[weather], store=store, prompt="New prompt")
            second.resume(id)
            self.assertEqual([("user", "weather?"), ("assistant", "Sunny é")], list(second.history.transcript()))
            second.chat("sure?")
            self.assertEqual("Be nice." + SAFE, self.requests[0]["system"])
            self.assertEqual(sent, self.requests[0]["messages"][:-1])
            self.assertEqual(6, len(store.load(id).messages))

            store.delete(id)
            with self.assertRaises(LookupError):
                second.resume(id)

    def test_forgotten_turns_are_not_saved(self):
        with tempfile.TemporaryDirectory() as folder:
            store = HistoryStore(Path(folder, "history.db"))
            self.agent(([], "refusal"), store=store).chat("hi")
            self.assertEqual([], store.recent("test"))

    def test_cannot_resume_another_agents_conversation(self):
        with tempfile.TemporaryDirectory() as folder:
            store = HistoryStore(Path(folder, "history.db"))
            agent = self.agent(([text("Hi")], "end_turn"), store=store)
            agent.chat("hi")
            agent.name = "other"
            with self.assertRaisesRegex(LookupError, "belongs to agent test"):
                agent.resume(agent.history.id)

    def test_guardrails_follow_the_prompt_and_reload_on_reset(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "guardrails.md")
            path.write_text("Never discuss {{ topic }}.", encoding="utf-8")
            agent = self.agent(guardrails=path, variables={"topic": "politics"})
            self.assertEqual("Be nice." + SAFE + "\n\nNever discuss politics.", agent.history.system)
            path.write_text("Be brief.", encoding="utf-8")
            agent.reset()
            self.assertEqual("Be nice." + SAFE + "\n\nBe brief.", agent.history.system)

    def test_every_agent_loads_its_guardrails(self):
        from importlib import import_module
        for name in ("main", "helper", "classifier"):
            with self.subTest(name):
                agent = import_module(f"agents.{name}.agent").build()
                self.assertIn("# Guardrails", agent.history.system)
                self.assertNotIn("{{", agent.history.system)

    def test_specialists_run_without_the_main_agent(self):
        import subprocess
        code = ("import sys, agents.helper.agent, agents.classifier.agent; "
                "sys.exit(any(m.startswith('agents.main') for m in sys.modules))")
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=Path(__file__).parents[1])
        self.assertEqual(0, result.returncode, "helper or classifier imports the main agent")

    def test_registries_plug_agents_in_as_tools(self):
        from agents.main.agent import build as build_main
        from agents.main.registry import AGENTS
        tool_names = set(build_main().tools)
        self.assertLessEqual({a.name for a in AGENTS}, tool_names)
        self.assertIn("helper", tool_names)

    def test_prompt_typo_is_reported(self):
        with self.assertRaisesRegex(ValueError, "no value for {{tody}}"):
            render_prompt("{{tody}}", {"today": "x"})

    def test_tool_needs_docstring_and_model(self):
        def undocumented(q: City): ...
        def untyped(q):
            """Doc."""
        for function in (undocumented, untyped):
            with self.assertRaises(TypeError):
                tool(function)



class PlugAndPlayTest(unittest.TestCase):
    """Adding or removing an agent should only ever mean editing registry.py."""

    def test_managers_never_name_their_team(self):
        # A team member is named only through {{name}}, so unplugging it can't leave the prompt
        # silently pointing at a missing agent (the {{name}} makes startup fail instead).
        from importlib import import_module
        for manager in ("main", "helper"):
            agent = import_module(f"agents.{manager}.agent").build()
            folder = Path("agents", manager)
            own_tools = [t for name, t in agent.tools.items() if name not in {m.name for m in agent.team}
                         and name not in ("create_task", "update_task", "list_tasks")]
            text = " ".join((folder / f).read_text(encoding="utf-8") for f in ("prompt.md", "guardrails.md"))
            text = re.sub(r"\{\{\s*\w+\s*\}\}", "", text) + json.dumps([t.definition() for t in own_tools])
            for member in agent.team:
                self.assertIsNone(re.search(rf"\b{member.name}\b", text, re.IGNORECASE),
                                  f"{manager} names {member.name} in plain text: use {{{{{member.name}}}}} instead")

    def team_agent(self, prompt, team=("triage",), **kwargs):
        from framework import Agent, Specialist
        members = [Specialist(n, "agents.classifier.agent", f"{n.title()} things.") for n in team]
        return Agent("boss", prompt, client=object(), team=members, task_list=False, **kwargs)

    def test_team_placeholders(self):
        agent = self.team_agent("Your team:\n{{team}}\nAlways use {{triage}} first.", team=("triage", "billing"))
        self.assertEqual("Your team:\n- triage: Triage things.\n- billing: Billing things.\n"
                         "Always use triage first." + SAFE, agent.history.system)
        self.assertEqual("(none)" + SAFE, self.team_agent("{{team}}", team=()).history.system)

    def test_placeholder_for_an_agent_not_in_the_registry_fails_at_startup(self):
        with self.assertRaisesRegex(ValueError, r"\{\{billing\}\}.*registry\.py"):
            self.team_agent("Use {{billing}}.")

    def test_variable_with_a_team_members_name_is_refused(self):
        with self.assertRaisesRegex(ValueError, "triage"):
            self.team_agent("x", variables={"triage": "y"})

    def test_unplugging_agents(self):
        from agents.main import agent as main
        from agents.helper import agent as helper
        with patch.object(main, "AGENTS", []):  # main's prompt names no one: still works
            self.assertNotIn("helper", main.build().tools)
        with patch.object(helper, "AGENTS", []), \
                self.assertRaisesRegex(ValueError, r"classifier.*registry\.py"):
            helper.build()  # its prompt uses classifier: refuses to start, says what to fix


if __name__ == "__main__":
    unittest.main()

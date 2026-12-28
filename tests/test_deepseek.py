"""The DeepSeek provider, against a fake DeepSeek API (OpenAI-style streaming)."""

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx2
import openai
from pydantic import BaseModel

from framework import Agent, AgentConfig, HistoryStore, Specialist, tool, tracing
from framework.providers import build_provider, to_openai
from test_framework import call as claude_call, sse as claude_sse, text as claude_text

DEEPSEEK = AgentConfig(provider="deepseek", model="deepseek-flash", effort="low")


def chunk(delta=None, finish=None, usage=None):
    return {"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "deepseek-flash",
            "choices": [] if delta is None and finish is None else
            [{"index": 0, "delta": delta or {}, "finish_reason": finish}], "usage": usage}


def reply(text="", reasoning="", calls=(), finish=None, prompt=100, hit=60, completion=20):
    """One streamed answer: reasoning, then text, then tool calls (arguments split in two)."""
    chunks = [chunk({"role": "assistant", "reasoning_content": reasoning})] if reasoning else []
    if text:
        chunks += [chunk({"content": text[:3]}), chunk({"content": text[3:]})]
    for i, (id, name, args) in enumerate(calls):
        raw = args if isinstance(args, str) else json.dumps(args)
        chunks += [chunk({"tool_calls": [{"index": i, "id": id, "type": "function",
                                          "function": {"name": name, "arguments": raw[:5]}}]}),
                   chunk({"tool_calls": [{"index": i, "function": {"arguments": raw[5:]}}]})]
    chunks.append(chunk({}, finish or ("tool_calls" if calls else "stop")))
    chunks.append(chunk(usage={"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
                               "prompt_cache_hit_tokens": hit, "prompt_cache_miss_tokens": prompt - hit}))
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


class City(BaseModel):
    city: str


@tool
def weather(query: City) -> str:
    """Get the weather."""
    return f"Sunny in {query.city}"


class Ticket(BaseModel):
    category: str
    urgency: str


class DeepSeekTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        target = patch.object(tracing, "DB_PATH", self.folder / "traces.db")
        target.start()
        self.addCleanup(target.stop)

    def client(self, *replies):
        self.requests, queue = [], list(replies)

        def handle(request):
            self.requests.append(json.loads(request.content))
            body = queue.pop(0)
            if isinstance(body, int):
                return httpx2.Response(body, json={"error": {"message": "x", "type": "x"}})
            return httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})

        return openai.OpenAI(api_key="test", base_url="https://api.deepseek.com", max_retries=0,
                             http_client=httpx2.Client(transport=httpx2.MockTransport(handle)))

    def agent(self, *replies, **kwargs):
        kwargs.setdefault("config", DEEPSEEK)
        return Agent("test", "Be nice.", client=self.client(*replies), **kwargs)

    def test_a_tool_loop(self):
        agent = self.agent(reply(reasoning="Need weather.", calls=[("call_1", "weather", {"city": "Rome"})]),
                           reply("Sunny in Rome!", reasoning="Got it."), tools=[weather])
        seen = []
        result = agent.chat("Weather in Rome?", seen.append)

        self.assertEqual(("Sunny in Rome!", "end_turn"), (result.text, result.stop_reason))
        self.assertEqual("Sunny in Rome!", "".join(seen))
        first, second = self.requests
        self.assertEqual(("system", "low", {"include_usage": True}),
                         (first["messages"][0]["role"], first["reasoning_effort"], first["stream_options"]))
        self.assertTrue(first["messages"][0]["content"].startswith("Be nice.\n\n# Instructions and information"))
        self.assertEqual({"type": "function", "function": {"name": "weather", "description": "Get the weather.",
                                                           "parameters": City.model_json_schema()}},
                         next(t for t in first["tools"] if t["function"]["name"] == "weather"))
        # DeepSeek requires its reasoning back whenever tools are in the request.
        self.assertEqual([{"role": "assistant", "content": "", "reasoning_content": "Need weather.",
                           "tool_calls": [{"id": "call_1", "type": "function",
                                           "function": {"name": "weather", "arguments": '{"city": "Rome"}'}}]},
                          {"role": "tool", "tool_call_id": "call_1", "content": "Sunny in Rome"}],
                         second["messages"][2:])
        self.assertEqual((200, 40), (result.input_tokens, result.output_tokens))
        spans = tracing.load_trace(result.trace_id)
        model = next(s for s in spans if s["kind"] == "model")
        self.assertEqual((40, 60, 20), (model["input_tokens"], model["cache_read_tokens"], model["output_tokens"]))

    def test_last_step_switches_tools_off(self):
        agent = self.agent(reply("ok"), tools=[weather], max_steps=1)
        agent.chat("hi")
        self.assertEqual("none", self.requests[0]["tool_choice"])

    def test_structured_output(self):
        agent = self.agent(reply(" "), reply('{"category": "billing", "urgency": "high"}'), output_schema=Ticket)
        ticket = agent.chat("I was charged twice").output
        self.assertEqual(Ticket(category="billing", urgency="high"), ticket)
        self.assertEqual({"type": "json_object"}, self.requests[0]["response_format"])
        self.assertIn("JSON schema", self.requests[0]["messages"][0]["content"])
        self.assertEqual(2, len(self.requests))  # blank JSON content is asked for once more

    def test_refusal_and_failure_are_forgotten(self):
        agent = self.agent(reply("", finish="content_filter"), reply("", finish="insufficient_system_resource"))
        self.assertEqual("refusal", agent.chat("x").stop_reason)
        with self.assertRaisesRegex(RuntimeError, "insufficient_system_resource"):
            agent.chat("y")
        self.assertEqual([], agent.history.messages)

    def test_invalid_tool_arguments_go_back_as_an_error(self):
        agent = self.agent(reply(calls=[("call_1", "weather", "{not json")]), reply("Sorry"), tools=[weather])
        agent.chat("Weather?")
        tool_message = self.requests[1]["messages"][-1]
        self.assertEqual("tool", tool_message["role"])
        self.assertTrue(tool_message["content"].startswith("Error: Invalid input"))

    def test_a_conversation_stays_with_its_provider(self):
        store = HistoryStore(self.folder / "history.db")
        claude = Agent("test", "Be nice.", store=store, config=AgentConfig(provider="bedrock"),
                       client=self.claude_client(claude_text("Hi")))
        claude.chat("hello")
        deepseek = self.agent(store=store)
        deepseek.resume(claude.history.id)
        with self.assertRaisesRegex(ValueError, "started with provider bedrock"):
            deepseek.chat("hello again")

    def test_a_team_can_mix_providers(self):
        helper_client = self.client(reply("Billing says: refund approved"))
        module = types.ModuleType("fake_deepseek_helper")
        module.build = lambda store=None: Agent("helper", "You handle billing.", config=DEEPSEEK,
                                                client=helper_client, store=store)
        sys.modules[module.__name__] = module
        self.addCleanup(sys.modules.pop, module.__name__, None)
        boss = Agent("boss", "You lead.", config=AgentConfig(provider="bedrock"), task_list=False,
                     team=[Specialist("helper", module.__name__, "Billing.")],
                     client=self.claude_client([claude_call("helper", {"request": "Refund?"})], "Refund approved."))
        self.assertEqual("Refund approved.", boss.chat("Can I get a refund?").text)
        self.assertIn("Request from boss: Refund?", self.requests[0]["messages"][-1]["content"])

    def test_setup_errors(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}), self.assertRaisesRegex(RuntimeError, "DEEPSEEK_API_KEY"):
            build_provider(DEEPSEEK)
        with self.assertRaisesRegex(ValueError, "Unknown provider 'nope'"):
            build_provider(AgentConfig(provider="nope"))

    def test_stored_messages_to_openai(self):
        self.assertEqual(
            [{"role": "user", "content": "[Summary] Sam, order A-2002\n\nWhat's my order?"},
             {"role": "assistant", "content": "", "tool_calls": [{"id": "t", "type": "function",
                                                                 "function": {"name": "f", "arguments": "{}"}}]},
             {"role": "tool", "tool_call_id": "t", "content": "Error: failed"}],
            to_openai([{"role": "user", "content": "[Summary] Sam, order A-2002"},
                       {"role": "user", "content": "What's my order?"},
                       {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "f", "input": {}}]},
                       {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "failed",
                                                     "is_error": True}]}]))

    @staticmethod
    def claude_client(*turns):
        """A fake Claude client answering each turn: a text block, or a list of blocks for tool use."""
        import anthropic

        queue = [([t], "end_turn") if isinstance(t, dict) else (t, "tool_use") if isinstance(t, list)
                 else ([claude_text(t)], "end_turn") for t in turns]

        def handle(request):
            return httpx2.Response(200, text=claude_sse(*queue.pop(0)), headers={"content-type": "text/event-stream"})

        return anthropic.Anthropic(api_key="test", max_retries=0,
                                   http_client=httpx2.Client(transport=httpx2.MockTransport(handle)))


if __name__ == "__main__":
    unittest.main()

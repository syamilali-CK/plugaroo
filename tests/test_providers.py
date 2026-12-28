"""The claude, openai and gemini providers, against fake APIs, and each provider's default model."""

import base64
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import anthropic
import httpx2
import openai

from framework import Agent, AgentConfig, File, files, tracing
from framework.providers import build_provider
from test_files import pdf
from test_deepseek import Ticket, chunk, reply, weather
from test_framework import sse as claude_sse, text as claude_text



def setUpModule():
    # Keep test data and traces out of data/.
    folder = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(folder.cleanup)
    for target in (patch.object(files, "DB_PATH", tracing.Path(folder.name, "files.db")),
                   patch.object(tracing, "DB_PATH", tracing.Path(folder.name, "traces.db"))):
        target.start()
        unittest.addModuleCleanup(target.stop)


PNG = base64.b64encode(b"\x89PNG fake").decode()


def openai_client(test, base_url, *replies):
    test.requests, queue = [], list(replies)

    def handle(request):
        test.requests.append(json.loads(request.content))
        return httpx2.Response(200, text=queue.pop(0), headers={"content-type": "text/event-stream"})

    return openai.OpenAI(api_key="test", base_url=base_url, max_retries=0,
                         http_client=httpx2.Client(transport=httpx2.MockTransport(handle)))


def signed_call(id, name, args, signature):
    """A streamed Gemini tool call carrying a thought signature, then the usage."""
    chunks = [chunk({"tool_calls": [{"index": 0, "id": id, "type": "function",
                                     "function": {"name": name, "arguments": json.dumps(args)},
                                     "extra_content": {"google": {"thought_signature": signature}}}]}),
              chunk({}, "tool_calls"),
              chunk(usage={"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55})]
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


def openai_usage_reply(text):
    chunks = [chunk({"content": text}), chunk({}, "stop"),
              chunk(usage={"prompt_tokens": 100, "completion_tokens": 7, "total_tokens": 107,
                           "prompt_tokens_details": {"cached_tokens": 80}})]
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"


class OpenAITest(unittest.TestCase):
    def agent(self, *replies, **kwargs):
        config = AgentConfig(provider="openai", model="gpt-test", effort="low", compact_at=None)
        return Agent("test", "Be nice.", config=config, store=None,
                     client=openai_client(self, "https://api.openai.com/v1", *replies), **kwargs)

    def test_request_and_cached_tokens(self):
        result = self.agent(openai_usage_reply("Hi!")).chat("hello")
        request = self.requests[0]
        self.assertEqual(("Hi!", 16000, "low"), (result.text, request["max_completion_tokens"], request["reasoning_effort"]))
        self.assertNotIn("max_tokens", request)
        self.assertEqual((20, 7), (result.input_tokens - 80, result.output_tokens))

    def test_structured_output_uses_the_schema(self):
        ticket = self.agent(openai_usage_reply('{"category": "billing", "urgency": "high"}'), output_schema=Ticket)
        self.assertEqual(Ticket(category="billing", urgency="high"), ticket.chat("charged twice").output)
        fmt = self.requests[0]["response_format"]
        self.assertEqual(("json_schema", "reply", False, Ticket.model_json_schema()),
                         (fmt["type"], fmt["json_schema"]["name"], fmt["json_schema"]["strict"], fmt["json_schema"]["schema"]))
        self.assertNotIn("JSON schema", self.requests[0]["messages"][0]["content"])

    def test_images_and_pdfs_are_sent_as_files(self):
        agent = self.agent(openai_usage_reply("A cat."))
        agent.chat("What's this?", files=[File("cat.png", "image/png", base64.b64decode(PNG)),
                                          File("a.pdf", "application/pdf", pdf("Order A-1001"))])
        parts = self.requests[0]["messages"][-1]["content"]
        self.assertEqual(["text", "image_url", "file"], [p["type"] for p in parts])
        self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual("a.pdf", parts[2]["file"]["filename"])
        self.assertTrue(parts[2]["file"]["file_data"].startswith("data:application/pdf;base64,"))


class GeminiTest(unittest.TestCase):
    def test_thought_signature_goes_back_with_the_tool_call(self):
        config = AgentConfig(provider="gemini", model="gemini-test", effort="low", compact_at=None)
        client = openai_client(self, config.gemini_base_url,
                               signed_call("c1", "weather", {"city": "Rome"}, "SIG"), reply("Sunny!"))
        result = Agent("test", "Be nice.", config=config, store=None, tools=[weather], client=client).chat("Rome?")
        self.assertEqual("Sunny!", result.text)
        first, second = self.requests
        self.assertEqual(16000, first["max_tokens"])
        call = second["messages"][2]["tool_calls"][0]
        self.assertEqual({"google": {"thought_signature": "SIG"}}, call["extra_content"])

    def test_reads_images_not_pdfs(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "x"}):
            provider = build_provider(AgentConfig(provider="gemini"))
        self.assertEqual(frozenset({"image"}), provider.reads)
        self.assertEqual("https://generativelanguage.googleapis.com/v1beta/openai/", str(provider.client.base_url))

    def test_key_required(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "", "OPENAI_API_KEY": ""}):
            for name, key in (("gemini", "GEMINI_API_KEY"), ("openai", "OPENAI_API_KEY")):
                with self.assertRaisesRegex(RuntimeError, key):
                    build_provider(AgentConfig(provider=name))


class ClaudeTest(unittest.TestCase):
    def client(self):
        self.requests = []

        def handle(request):
            self.requests.append((request.headers, json.loads(request.content)))
            return httpx2.Response(200, text=claude_sse([claude_text("Hi")], "end_turn"),
                                   headers={"content-type": "text/event-stream"})

        return anthropic.Anthropic(api_key="test", max_retries=0,
                                   http_client=httpx2.Client(transport=httpx2.MockTransport(handle)))

    def chat(self, **config):
        config = AgentConfig(provider="claude", effort="low", compact_at=None, **config)
        return Agent("test", "Be nice.", config=config, store=None, client=self.client()).chat("hello")

    def test_server_side_fallback(self):
        self.assertEqual("Hi", self.chat().text)
        headers, body = self.requests[0]
        self.assertEqual(("claude-opus-5-5", "default"), (body["model"], body["fallbacks"]))
        self.assertIn("server-side-fallback-2026-07-01", headers["anthropic-beta"])

        self.chat(fallback_model="claude-opus-4-8")
        self.assertEqual([{"model": "claude-opus-4-8"}], self.requests[0][1]["fallbacks"])

    def test_no_fallback(self):
        self.chat(fallback_model=None)
        headers, body = self.requests[0]
        self.assertNotIn("fallbacks", body)
        self.assertNotIn("server-side-fallback", headers.get("anthropic-beta", ""))


class DefaultModelTest(unittest.TestCase):
    def test_each_provider_has_its_own_default(self):
        env = {"AGENT_PROVIDER": "bedrock", "AGENT_MODEL": "global.anthropic.claude-sonnet-5-5",
               "AGENT_FALLBACK_MODEL": ""}
        with patch.dict(os.environ, env):
            self.assertEqual(("global.anthropic.claude-sonnet-5-5", None),
                             (AgentConfig().model, AgentConfig().fallback_model))  # .env's provider: .env's model
            for provider, model in (("claude", "claude-opus-5-5"), ("openai", "gpt-6.3-astra"),
                                    ("gemini", "gemini-4-carbon"), ("deepseek", "deepseek-flash")):
                self.assertEqual(model, AgentConfig(provider=provider).model)
            self.assertEqual("default", AgentConfig(provider="claude").fallback_model)
            self.assertEqual("mine", AgentConfig(provider="openai", model="mine").model)


if __name__ == "__main__":
    unittest.main()

"""Handing a conversation to another agent, and retrying model calls that fail for a passing reason."""

import json
import sys
import types
from unittest.mock import patch

import anthropic
import httpx2
import openai

from framework import Agent, AgentConfig, Specialist, ToolError, tool, tracing
from framework import agent as agent_module
from framework.providers import DeepSeek, TemporaryError
from test_framework import call, sse, text
from test_protection import Base, Note, fake_claude

# --- Handoffs ------------------------------------------------------------------------------------


class HandoffTest(Base):
    def specialist(self, *turns, name="support", handoff=True, tools=()):
        """A registry entry whose agent answers with `turns`; its requests go to self.seen."""
        self.seen = []
        module = types.ModuleType(f"fake_{name}_{id(self)}")
        client = fake_claude(*turns, log=self.seen)
        module.build = lambda store=None: Agent(name, f"You are {name}.", client=client, store=store, tools=tools,
                                                config=AgentConfig(compact_at=None))
        sys.modules[module.__name__] = module
        self.addCleanup(sys.modules.pop, module.__name__, None)
        return Specialist(name, module.__name__, f"Does {name}.", handoff=handoff)

    def boss(self, *turns, team, store=None):
        return self.agent(*turns, name="main", team=team, task_list=False, store=store)

    def last_text(self, request):
        content = request["messages"][-1]["content"]
        return content if isinstance(content, str) else content[0].get("text") or content[0].get("content")

    def test_the_specialist_takes_over_and_answers(self):
        boss = self.boss([call("support", {"request": "Order problem"})],
                         team=[self.specialist("Hi, support here. What's the order number?")])
        reply = boss.chat("My order is broken")
        self.assertEqual("Hi, support here. What's the order number?", reply.text)
        self.assertEqual(1, len(self.requests))  # main didn't write a reply of its own
        self.assertEqual("support", boss.history.meta["handed_to"])
        self.assertEqual([("user", "My order is broken"), ("assistant", "Hi, support here. What's the order number?")],
                         list(boss.history.transcript()))
        first = self.seen[0]
        self.assertIn("main handed this conversation over to you", self.last_text(first))
        self.assertIn("Why: Order problem", self.last_text(first))
        self.assertIn("Talking to the customer directly", json.dumps(first["system"]))
        self.assertIn("hand_back", [t["name"] for t in first.get("tools", [])])

    def test_the_customer_then_talks_to_it_directly(self):
        boss = self.boss([call("support", {"request": "Order problem"})],
                         team=[self.specialist("What's the order number?", "Thanks, A-1 is on its way.")])
        boss.chat("My order is broken")
        reply = boss.chat("It's A-1")
        self.assertEqual("Thanks, A-1 is on its way.", reply.text)
        self.assertEqual(1, len(self.requests))  # main's model wasn't called again
        message = self.last_text(self.seen[1])
        # Only what's new: not its own reply again.
        self.assertIn("New in the conversation since you were last asked:\nCustomer: It's A-1\n", message)
        self.assertIn("Reply to the customer's latest message.", message)
        self.assertEqual(["My order is broken", "What's the order number?", "It's A-1", "Thanks, A-1 is on its way."],
                         [t for _, t in boss.history.transcript()])

    def test_handing_back_lets_the_caller_answer(self):
        boss = self.boss([call("support", {"request": "Order problem"})], "Sure, here's a poem about cats.",
                         team=[self.specialist("What's the order number?",
                                               [call("hand_back", {"reason": "they want a poem now"})])])
        boss.chat("My order is broken")
        reply = boss.chat("Never mind, write me a poem")
        self.assertEqual("Sure, here's a poem about cats.", reply.text)
        self.assertNotIn("handed_to", boss.history.meta)
        note = self.last_text(self.requests[1])
        self.assertIn("is back with you now. support handed the conversation back: they want a poem now", note)
        self.assertEqual("Never mind, write me a poem", self.requests[1]["messages"][-2]["content"])

    def test_handing_straight_back_is_a_tool_error(self):
        boss = self.boss([call("support", {"request": "Order problem"})], "I can help with that myself.",
                         team=[self.specialist([call("hand_back", {"reason": "not a support question"})])])
        self.assertEqual("I can help with that myself.", boss.chat("Hi").text)
        result = self.last_text(self.requests[1])
        self.assertEqual("support handed the conversation back: not a support question", result)
        self.assertNotIn("handed_to", boss.history.meta)

    def test_a_handed_over_chat_survives_a_restart(self):
        team = [self.specialist("What's the order number?", "Got it.")]
        boss = self.boss([call("support", {"request": "Order problem"})], team=team, store=self.store)
        boss.chat("My order is broken")
        again = self.boss(team=team, store=self.store)
        again.resume(boss.history.id)
        self.assertEqual("Got it.", again.chat("A-1").text)

    def test_a_failure_while_handed_over_keeps_the_handoff(self):
        boss = self.boss([call("support", {"request": "Order problem"})],
                         team=[self.specialist("What's the order number?", 400)], store=self.store)
        boss.chat("My order is broken")
        before = list(boss.history.messages)
        with patch.object(Agent, "_run_turn", side_effect=KeyboardInterrupt):  # main would answer: stop it
            with self.assertRaises(KeyboardInterrupt):
                boss.chat("A-1")
        self.assertEqual(before, boss.history.messages)
        self.assertEqual("support", boss.history.meta["handed_to"])

    def test_without_handoff_it_is_asked_as_before(self):
        boss = self.boss([call("support", {"request": "Order?"})], "Support says it's shipped.",
                         team=[self.specialist("It's shipped.", handoff=False)])
        self.assertEqual("Support says it's shipped.", boss.chat("Where's my order?").text)
        self.assertNotIn("handed_to", boss.history.meta)
        self.assertNotIn("hand_back", [t["name"] for t in self.seen[0].get("tools", [])])

    def test_an_agent_with_its_own_hand_back_tool_cant_take_handoffs(self):
        @tool
        def hand_back(note: Note) -> str:
            """Its own tool."""
            return "x"

        boss = self.boss([call("support", {"request": "x"})], "ok", team=[self.specialist("hi", tools=[hand_back])])
        boss.chat("Hi")
        self.assertIn("The tool failed unexpectedly.", self.last_text(self.requests[1]))


# --- Retries -------------------------------------------------------------------------------------

def claude(*answers, log=None):
    """A Claude client: each answer is a reply string, an (HTTP status, headers) pair, or "drop"
    for an error event in the middle of a stream."""
    queue = list(answers)

    def handle(request):
        if log is not None:
            log.append(json.loads(request.content))
        answer = queue.pop(0)
        if answer == "drop":
            body = ('event: message_start\ndata: {"type": "message_start", "message": {"id": "m", "type": "message", '
                    '"role": "assistant", "model": "test", "content": [], "stop_reason": null, "stop_sequence": null, '
                    '"usage": {"input_tokens": 1, "output_tokens": 0}}}\n\n'
                    'event: error\ndata: {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}\n\n')
            return httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})
        if isinstance(answer, tuple):
            status, headers = answer
            return httpx2.Response(status, json={"type": "error", "error": {"type": "x", "message": "x"}},
                                   headers=headers)
        return httpx2.Response(200, text=sse([text(answer)], "end_turn"), headers={"content-type": "text/event-stream"})

    return anthropic.Anthropic(api_key="test", max_retries=0,
                               http_client=httpx2.Client(transport=httpx2.MockTransport(handle)))


class RetryTest(Base):
    def setUp(self):
        super().setUp()
        self.waits = []
        target = patch.object(agent_module, "_sleep", self.waits.append)
        target.start()
        self.addCleanup(target.stop)

    def agent(self, *answers, retries=3, **kwargs):
        return Agent("test", "Be nice.", client=claude(*answers, log=self.requests),
                     config=AgentConfig(compact_at=None, max_retries=retries), **kwargs)

    def test_a_passing_failure_is_tried_again(self):
        reply = self.agent((529, {}), (500, {}), "Hello!").chat("hi")
        self.assertEqual("Hello!", reply.text)
        self.assertEqual(3, len(self.requests))
        self.assertEqual(2, len(self.waits))
        self.assertTrue(0.5 <= self.waits[0] <= 1 and 1 <= self.waits[1] <= 2)  # longer each time
        model_span = next(s for s in tracing.load_trace(reply.trace_id) if s["kind"] == "model")
        self.assertTrue(model_span["output"].startswith("(retried after OverloadedError, InternalServerError)"))

    def test_waits_as_long_as_the_server_asks(self):
        self.agent((429, {"retry-after": "7"}), "Hello!").chat("hi")
        self.assertEqual([7.0], self.waits)
        self.agent((429, {"retry-after": "600"}), "Hello!").chat("hi")
        self.assertEqual(30, self.waits[-1])  # never more than MAX_WAIT

    def test_a_stream_cut_halfway_is_tried_again(self):
        self.assertEqual("Hello!", self.agent("drop", "Hello!").chat("hi").text)

    def test_gives_up_after_max_retries(self):
        agent = self.agent((500, {}), (500, {}), (500, {}), retries=2)
        with self.assertRaises(anthropic.InternalServerError):
            agent.chat("hi")
        self.assertEqual((3, []), (len(self.requests), agent.history.messages))

    def test_a_bad_request_is_not_tried_again(self):
        with self.assertRaises(anthropic.BadRequestError):
            self.agent((400, {}), "never").chat("hi")
        self.assertEqual(1, len(self.requests))

    def test_tools_are_never_retried(self):
        runs = []

        @tool
        def refund(note: Note) -> str:
            """Refund."""
            runs.append(note.text)
            raise RuntimeError("payment system down")

        client = fake_claude([call("refund", {"text": "$5"})], "It failed, sorry.", log=self.requests)
        agent = Agent("test", "Be nice.", client=client, tools=[refund], config=AgentConfig(compact_at=None, max_retries=3))
        self.assertEqual("It failed, sorry.", agent.chat("refund").text)
        self.assertEqual(["$5"], runs)

    def test_which_deepseek_errors_are_tried_again(self):
        provider = DeepSeek(AgentConfig(provider="deepseek", model="deepseek-flash"), client=object())
        self.assertTrue(provider.retryable(TemporaryError("cut stream")))
        self.assertTrue(provider.retryable(openai.APIConnectionError(request=httpx2.Request("POST", "https://x"))))
        self.assertFalse(provider.retryable(ValueError("bug")))
        self.assertFalse(provider.retryable(ToolError("no")))

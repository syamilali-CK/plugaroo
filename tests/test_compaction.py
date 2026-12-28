"""Compaction: long conversations are summarised, and nothing is lost."""

import json
import logging
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import anthropic
import httpx2

from plugaroo import Agent, AgentConfig, History, HistoryStore, tracing
from plugaroo.compaction import GUIDE, SUMMARY_HEADER, search
from plugaroo.prompt import render_prompt
from plugaroo import db
from helpers import call, sse, FakeAgent, asks, says, reply

# Every fake reply reports 10 input + 5 cached + 3 output tokens: an 18-token conversation.
SMALL = AgentConfig(compact_at=10)


class CompactionTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        target = patch.object(tracing, "DB_PATH", self.folder / "traces.db")
        target.start()
        self.addCleanup(target.stop)

    def agent(self, *replies, config=SMALL, **kwargs):
        self.requests, queue = [], list(replies)

        def handle(request):
            self.requests.append(json.loads(request.content))
            reply = queue.pop(0)
            if isinstance(reply, int):
                return httpx2.Response(reply, json={"type": "error", "error": {"type": "x", "message": "x"}})
            return httpx2.Response(200, text=sse(*reply), headers={"content-type": "text/event-stream"})

        client = anthropic.Anthropic(api_key="test", max_retries=0,
                                     http_client=httpx2.Client(transport=httpx2.MockTransport(handle)))
        return Agent("test", "Be nice.", client=client, config=config, **kwargs)

    def test_a_long_conversation_is_summarised_and_nothing_is_lost(self):
        store = HistoryStore(self.folder / "history.db")
        agent = self.agent(says("Noted, order A-2002."), says("Order A-2002."), says("It's A-2002."),
                           says("Orders A-2002 and B-7."), says("Both noted."), store=store)
        agent.chat("My order is A-2002")
        agent.chat("What's my order?")  # starts by summarising

        summary_request = self.requests[1]
        self.assertEqual(render_prompt(GUIDE), summary_request["system"])
        self.assertNotIn("tools", summary_request)
        self.assertEqual("Customer: My order is A-2002\nAssistant: Noted, order A-2002.",
                         summary_request["messages"][0]["content"])
        self.assertEqual([{"role": "user", "content": SUMMARY_HEADER + "Order A-2002."},
                          {"role": "user", "content": "What's my order?"}], self.requests[2]["messages"])
        self.assertEqual("summary", next(agent.history.transcript())[0])

        agent.chat("Add order B-7")  # summarises again, folding in the first summary
        self.assertIn(SUMMARY_HEADER + "Order A-2002.", self.requests[3]["messages"][0]["content"])

        everything = [("user", "My order is A-2002"), ("assistant", "Noted, order A-2002."),
                      ("user", "What's my order?"), ("assistant", "It's A-2002."),
                      ("user", "Add order B-7"), ("assistant", "Both noted.")]
        self.assertEqual(everything, list(agent.history.full_transcript()))
        saved = store.load(agent.history.id)
        self.assertEqual((everything, 2), (list(saved.full_transcript()), saved.meta["compactions"]))

    def test_no_summary_below_the_limit_or_when_switched_off(self):
        for config in (AgentConfig(compact_at=1000), AgentConfig(compact_at=None)):
            with self.subTest(compact_at=config.compact_at):
                agent = self.agent(says("a"), says("b"), config=config)
                agent.chat("one")
                agent.chat("two")
                self.assertEqual(2, len(self.requests))
        self.assertNotIn("search_earlier_chat", agent.tools)  # nothing to search when it never compacts

    def test_a_failed_summary_never_blocks_the_reply(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        agent = self.agent(says("a"), 500, says("b"))
        agent.chat("one")
        self.assertEqual("b", agent.chat("two").text)
        self.assertFalse(agent.history.compacted)
        self.assertEqual(4, len(agent.history.messages))

    def test_the_agent_can_look_up_earlier_details(self):
        agent = self.agent(says("Noted."), says("Customer has an order."),
                           ([call("search_earlier_chat", {"query": "order number"})], "tool_use"), says("A-2002"))
        agent.chat("My order number is A-2002")
        agent.chat("What was my order number?")
        result = self.requests[-1]["messages"][-1]["content"][0]
        self.assertEqual("Message 1:\nCustomer: My order number is A-2002\n\nMessage 2:\nAssistant: Noted.",
                         result["content"])

    def test_search(self):
        history = History("test", "")
        self.assertIn("already in front of you", search(history, "order"))
        history.archive = [{"role": "user", "content": "Email me at sam@example.com"},
                           {"role": "assistant", "content": [
                               {"type": "tool_use", "id": "t", "name": "escalate", "input": {"reason": "refund"}}]},
                           {"role": "user", "content": [
                               {"type": "tool_result", "tool_use_id": "t", "content": "Ticket T-0001 is open."}]}]
        self.assertEqual("Message 1:\nCustomer: Email me at sam@example.com\n\n"
                         "Message 2:\n(Assistant used escalate: {\"reason\": \"refund\"})", search(history, "email"))
        self.assertEqual("Message 3:\n(Result: Ticket T-0001 is open.)", search(history, "ticket"))
        self.assertIn("Nothing about 'pizza'", search(history, "pizza"))
        history.archive.append({"role": "assistant", "content": "The team will email you."})
        self.assertIn("Nothing about 'the'", search(history, "the"))  # common words alone match nothing

    def test_search_returns_whole_messages_and_the_reply(self):
        history = History("test", "")
        history.archive = [{"role": "user", "content": "Write a poem about cats"},
                           {"role": "assistant", "content": "Soft paws pad across the floor,\nA twitching tail, a sleepy snore,"},
                           {"role": "user", "content": "Something about the floor plan of my office"}]
        found = search(history, "poem")
        self.assertIn("A twitching tail, a sleepy snore,", found)  # the whole reply, not one line
        self.assertTrue(search(history, "soft paws pad across the floor").startswith("Message 2:"))  # phrase first

    def test_a_specialist_is_told_when_the_chat_was_summarised(self):
        helper = FakeAgent(self, "helper", says("Checked order 1"), says("Checked order 2"))
        boss = FakeAgent(self, "boss", asks("helper", "Check order 1"), says("ok"),
                         says("Customer asked about order 1."),  # the summary
                         asks("helper", "Check order 2"), says("done"), config=SMALL, team=[helper.member()])
        agent = boss.build()
        agent.chat("Check order 1")
        agent.chat("Now order 2")
        self.assertEqual("The conversation was summarised since you were last asked. Here it is now:\n"
                         f"Summary of the earlier conversation: {SUMMARY_HEADER}Customer asked about order 1.\n"
                         "Customer: Now order 2\n\nRequest from boss: Check order 2", helper.received[1])

    @unittest.skipIf(db.using_postgres(), "upgrades an old SQLite file")
    def test_a_store_from_before_compaction_is_upgraded(self):
        path = self.folder / "old.db"
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE conversations (id TEXT, agent TEXT, system TEXT, messages TEXT, meta TEXT, "
                       "updated_at TEXT, PRIMARY KEY (id, agent))")
            db.execute("INSERT INTO conversations VALUES ('abc', 'main', 'x', '[]', '{}', '2026-01-01')")
        db.close()
        self.assertEqual([], HistoryStore(path).load("abc").archive)


if __name__ == "__main__":
    unittest.main()

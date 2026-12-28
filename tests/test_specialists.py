"""Specialists: what they're sent, what they remember, and undoing it with the caller's turn."""

import json
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import anthropic
import httpx2

from framework import Agent, AgentConfig, HistoryStore, Specialist, tracing
from test_framework import call, sse, text


class FakeAgent:
    """An importable agent folder (module with build()) whose model replies come from a queue,
    shared by every agent it builds. The user messages it receives are kept in self.received."""

    def __init__(self, test, name, *replies, **kwargs):
        self.name, self.queue, self.kwargs, self.received = name, list(replies), kwargs, []
        module = types.ModuleType(f"fake_{name}")
        module.build = self.build
        sys.modules[module.__name__] = module
        test.addCleanup(sys.modules.pop, module.__name__, None)
        self.path = module.__name__

    def build(self, store=None):
        def handle(request):
            body = json.loads(request.content)
            last = body["messages"][-1]
            if last["role"] == "user" and isinstance(last["content"], str):
                self.received.append(last["content"])
            reply = self.queue.pop(0)
            if isinstance(reply, int):
                return httpx2.Response(reply, json={"type": "error", "error": {"type": "x", "message": "x"}})
            return httpx2.Response(200, text=sse(*reply), headers={"content-type": "text/event-stream"})

        client = anthropic.Anthropic(api_key="test", max_retries=0,
                                     http_client=httpx2.Client(transport=httpx2.MockTransport(handle)))
        team = self.kwargs.get("team", [])
        rest = {k: v for k, v in self.kwargs.items() if k not in ("team", "config")}
        return Agent(self.name, f"You are {self.name}.", client=client, config=self.kwargs.get("config", AgentConfig()),
                     store=store, task_list=False, team=team, **rest)

    def member(self):
        return Specialist(self.name, self.path, f"{self.name.title()} things.")


def asks(name, request, id="toolu_1"):
    return [call(name, {"request": request}, id)], "tool_use"


def says(value):
    return [text(value)], "end_turn"


class SpecialistTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        target = patch.object(tracing, "DB_PATH", self.folder / "traces.db")
        target.start()
        self.addCleanup(target.stop)

    def store(self):
        return HistoryStore(self.folder / "history.db")

    @staticmethod
    def bookkeeping(history):
        return {k: history.meta[k] for k in ("called_by", "seen") if k in history.meta}

    def test_the_customer_chat_is_passed_down_unwrapped(self):
        leaf = FakeAgent(self, "leaf", says("sorted"))
        mid = FakeAgent(self, "mid", asks("leaf", "Sort it"), says("done"), team=[leaf.member()])
        boss = FakeAgent(self, "boss", asks("mid", "Handle it"), says("All done"), team=[mid.member()])
        boss.build().chat("My order is late")

        self.assertEqual("Conversation so far:\nCustomer: My order is late\n\nRequest from boss: Handle it",
                         mid.received[0])
        self.assertEqual("Conversation so far:\nCustomer: My order is late\n\nRequest from mid: Sort it",
                         leaf.received[0])

    def check_memory(self, store):
        helper = FakeAgent(self, "helper", says("Looked at order 1"), says("Order 1 is fine, order 2 too"))
        boss = FakeAgent(self, "boss", asks("helper", "Check order 1"), says("Checked"),
                         asks("helper", "Now order 2"), says("Both fine"), team=[helper.member()])
        agent = boss.build(store)
        agent.chat("Check order 1")
        agent.chat("And order 2?")

        self.assertEqual("New in the conversation since you were last asked:\nAssistant: Checked\n"
                         "Customer: And order 2?\n\nRequest from boss: Now order 2", helper.received[1])
        return agent

    def test_a_specialist_remembers_earlier_calls(self):
        self.check_memory(store=None)

    def test_a_specialist_s_memory_is_saved_with_the_chat(self):
        store = self.store()
        agent = self.check_memory(store)
        memory = store.load(agent.history.id, "helper")
        self.assertEqual(({"called_by": "boss", "seen": 3}, 4), (self.bookkeeping(memory), len(memory.messages)))
        self.assertEqual("boss", store.load(agent.history.id).agent)  # the chat itself
        self.assertEqual([agent.history.id], [row[0] for row in store.recent("boss")])
        self.assertEqual([], store.recent("helper"))  # a memory isn't a chat to resume
        with self.assertRaises(LookupError):
            FakeAgent(self, "helper").build(store).resume(agent.history.id)
        store.delete(agent.history.id)
        with self.assertRaises(LookupError):
            store.load(agent.history.id, "helper")

    def test_keep_memory_false_starts_fresh_every_call(self):
        judge = FakeAgent(self, "judge", says("high"), says("low"), keep_memory=False)
        boss = FakeAgent(self, "boss", asks("judge", "Rate"), says("ok"), asks("judge", "Rate again"), says("ok"),
                         team=[judge.member()])
        store = self.store()
        agent = boss.build(store)
        agent.chat("Help")
        agent.chat("More help")
        self.assertTrue(judge.received[1].startswith("Conversation so far:\nCustomer: Help\nAssistant: ok\n"
                                                     "Customer: More help"))
        with self.assertRaises(LookupError):
            store.load(agent.history.id, "judge")

    def test_an_undone_turn_is_undone_in_the_specialist_s_memory_too(self):
        for store in (None, self.store()):
            with self.subTest(store=bool(store)):
                helper = FakeAgent(self, "helper", says("noted"), says("noted again"))
                boss = FakeAgent(self, "boss", asks("helper", "Note it"), 500,  # the turn fails after the call
                                 asks("helper", "Note it"), says("Done"), team=[helper.member()])
                agent = boss.build(store)
                with self.assertRaises(anthropic.InternalServerError):
                    agent.chat("Remember this")
                if store:
                    with self.assertRaises(LookupError):
                        store.load(agent.history.id, "helper")
                agent.chat("Remember this")
                self.assertTrue(helper.received[1].startswith("Conversation so far:"), helper.received[1])

    def test_a_kept_memory_is_rolled_back_to_where_it_was(self):
        store = self.store()
        helper = FakeAgent(self, "helper", says("one"), says("two"))
        boss = FakeAgent(self, "boss", asks("helper", "First"), says("ok"), asks("helper", "Second"), ([], "refusal"),
                         team=[helper.member()])
        agent = boss.build(store)
        agent.chat("Hi")
        agent.chat("Again")  # refused: forgotten by boss, so by helper too
        memory = store.load(agent.history.id, "helper")
        self.assertEqual(({"called_by": "boss", "seen": 1}, 2), (self.bookkeeping(memory), len(memory.messages)))


class HistoryStoreUpgradeTest(unittest.TestCase):
    def test_a_store_from_before_memories_is_upgraded(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "history.db")
            with sqlite3.connect(path) as db:
                db.execute("CREATE TABLE conversations (id TEXT PRIMARY KEY, agent TEXT, system TEXT, "
                           "messages TEXT, updated_at TEXT)")
                db.execute("INSERT INTO conversations VALUES ('abc', 'main', 'Be nice.', '[]', '2026-01-01')")
            db.close()
            store = HistoryStore(path)
            self.assertEqual(("main", {"revision": 0}), (store.load("abc").agent, store.load("abc").meta))
            self.assertEqual([("abc", "2026-01-01")], store.recent("main"))


if __name__ == "__main__":
    unittest.main()

"""Rules checked in code, customer data protection, and many conversations at once."""

import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
import types
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import anthropic
import httpx2
from pydantic import BaseModel

import manage_data
from framework import Agent, AgentConfig, HistoryStore, SaveConflict, Specialist, approvals, files, tasks, tool, tracing
from framework.history import History
from framework.privacy import DataKeyError, mask_cards, new_key, seal, unseal
from test_framework import call, sse, text

CARD = "4242 4242 4242 4242"
KEY, OTHER_KEY = new_key(), new_key()


def fake_claude(*turns, delay=0.0, log=None):
    """A Claude client answering in order: a str is a reply, a list of blocks is tool use, an int an
    HTTP error. Request bodies go into `log`."""
    queue, lock = list(turns), threading.Lock()

    def handle(request):
        time.sleep(delay)
        if log is not None:
            log.append(json.loads(request.content))
        with lock:
            turn = queue.pop(0)
        if isinstance(turn, int):
            return httpx2.Response(turn, json={"type": "error", "error": {"type": "x", "message": "x"}})
        body = sse(turn, "tool_use") if isinstance(turn, list) else sse([text(turn)], "end_turn")
        return httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})

    return anthropic.Anthropic(api_key="test", max_retries=0,
                               http_client=httpx2.Client(transport=httpx2.MockTransport(handle)))


class Note(BaseModel):
    text: str


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for module, name in ((tracing, "traces.db"), (tasks, "tasks.db"),
                             (approvals, "approvals.db"), (files, "files.db")):
            target = patch.object(module, "DB_PATH", self.folder / name)
            target.start()
            self.addCleanup(target.stop)
        target = patch.object(manage_data, "HISTORY_DB", self.folder / "history.db")
        target.start()
        self.addCleanup(target.stop)
        self.store = HistoryStore(self.folder / "history.db")
        self.requests = []
        environment = patch.dict(os.environ)  # tests start without the key from .env
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("AGENT_DATA_KEY", None)

    def agent(self, *turns, name="test", **kwargs):
        kwargs.setdefault("config", AgentConfig(compact_at=None))
        return Agent(name, "Be nice.", client=fake_claude(*turns, log=self.requests), **kwargs)

    def key(self, value=KEY):
        target = patch.dict(os.environ, {"AGENT_DATA_KEY": value})
        target.start()
        self.addCleanup(target.stop)

    def raw(self, db, sql):
        with closing(sqlite3.connect(self.folder / db)) as connection:
            return connection.execute(sql).fetchall()


# --- Rules checked in code -----------------------------------------------------------------------

sorted_calls = []


@tool
def sort_it(note: Note) -> str:
    """Sort the problem."""
    sorted_calls.append(note.text)
    return "billing, high"


@tool
def escalate(note: Note) -> str:
    """Hand over to a person."""
    return "Ticket T-0001 is open."


class RulesTest(Base):
    def test_a_required_tool_must_run_first(self):
        agent = self.agent([call("escalate", {"text": "x"})],
                           [call("sort_it", {"text": "x"})],
                           [call("escalate", {"text": "billing, high"})],
                           "Your ticket is T-0001.",
                           tools=[sort_it, escalate], requires={"escalate": ["sort_it"]})
        self.assertEqual("Your ticket is T-0001.", agent.chat("I need a person").text)
        refused, _, allowed = (self.requests[i]["messages"][-1]["content"][0] for i in (1, 2, 3))
        self.assertEqual((True, "Not allowed yet: use sort_it first, then call escalate again with what it returns."),
                         (refused["is_error"], refused["content"]))
        self.assertEqual((False, "Ticket T-0001 is open."), (allowed["is_error"], allowed["content"]))

    def test_a_rule_naming_a_missing_tool_fails_at_startup(self):
        with self.assertRaisesRegex(ValueError, r"\['triage'\].*registry\.py"):
            self.agent(tools=[escalate], requires={"escalate": ["triage"]})

    def test_only_the_final_reply_is_shown(self):
        shown = []
        agent = self.agent([text("Let me sort that out first."), call("sort_it", {"text": "x"})], "All sorted.",
                           tools=[sort_it])
        agent.chat("help", shown.append)
        self.assertEqual(["All sorted."], shown)

    def test_a_manager_cannot_reply_with_open_tasks(self):
        shown = []
        agent = self.agent([call("create_task", {"title": "Sort it", "assignee": "test"})],
                           "Done!",  # a draft: the task is still open
                           [call("update_task", {"task_id": 1, "status": "done", "note": "sorted"})],
                           "All done, it's sorted.",
                           task_list=True)
        reply = agent.chat("help", shown.append)
        self.assertEqual(("All done, it's sorted.", ["All done, it's sorted."]), (reply.text, shown))
        note = self.requests[2]["messages"][-1]
        self.assertEqual("user", note["role"])
        self.assertIn("your reply was not sent", note["content"][0]["text"])
        self.assertIn("#1 [open] Sort it", note["content"][0]["text"])
        # The customer's view of the chat leaves out the draft and the note.
        self.assertEqual([("user", "help"), ("assistant", "All done, it's sorted.")],
                         list(agent.history.transcript()))

    def test_the_open_task_check_happens_once(self):
        agent = self.agent([call("create_task", {"title": "Wait for the customer", "assignee": "test"})],
                           "Draft", "I'll wait for your answer.", task_list=True)
        self.assertEqual("I'll wait for your answer.", agent.chat("help").text)
        self.assertEqual(3, len(self.requests))

    def test_replies_never_show_a_card_number(self):
        agent = self.agent(f"I see card {CARD} on file.")
        self.assertEqual("I see card [card ending 4242] on file.", agent.chat("which card?").text)


# --- Customer data -------------------------------------------------------------------------------

class MaskingTest(unittest.TestCase):
    def test_card_numbers(self):
        self.assertEqual("[full card number removed when saved, ending 4242] and [full card number removed when saved, ending 0005] and [full card number removed when saved, ending 4444], exp 1228",
                         mask_cards(f"{CARD} and 3782-822463-10005 and 5555555555554444, exp 1228"))
        self.assertEqual("[full card number removed when saved, ending 4242]", mask_cards(f"{CARD} 12"))  # extra digits after a card number
        for keep in ("4242 4242 4242 4241", "+60 12-345 6789", "order A-2002", "ticket T-0001", "2026-12-24"):
            self.assertEqual(keep, mask_cards(keep))

    def test_security_codes(self):
        self.assertEqual("CVV: [removed], security code is [removed]",
                         mask_cards("CVV: 123, security code is 4567"))


class EncryptionTest(Base):
    def test_seal_and_unseal(self):
        self.assertEqual("hello", seal("hello"))  # no key: saved as it is
        self.key()
        sealed = seal("hello")
        self.assertTrue(sealed.startswith("enc1:"))
        self.assertEqual(("hello", "plain from before"), (unseal(sealed), unseal("plain from before")))
        with patch.dict(os.environ, {"AGENT_DATA_KEY": OTHER_KEY}), self.assertRaisesRegex(DataKeyError, "doesn't match"):
            unseal(sealed)
        with patch.dict(os.environ, {"AGENT_DATA_KEY": ""}), self.assertRaisesRegex(DataKeyError, "set AGENT_DATA_KEY"):
            unseal(sealed)
        with patch.dict(os.environ, {"AGENT_DATA_KEY": f"{OTHER_KEY},{KEY}"}):  # changing keys
            self.assertEqual("hello", unseal(sealed))

    def test_saved_chats_are_masked_and_encrypted(self):
        self.key()
        agent = self.agent("Thanks, noted.", store=self.store)
        agent.chat(f"My card is {CARD}, email sam@example.com")
        self.assertIn(CARD, self.requests[0]["messages"][0]["content"])  # the model saw it

        (messages,), = self.raw("history.db", "SELECT messages FROM conversations")
        self.assertTrue(messages.startswith("enc1:"))
        self.assertNotIn("sam@example.com", messages)
        saved = self.store.load(agent.history.id)
        self.assertEqual("My card is [full card number removed when saved, ending 4242], email sam@example.com", saved.messages[0]["content"])
        self.assertTrue(saved.meta["masked"])

    def test_reasoning_is_left_out_of_masked_chats(self):
        thinking = {"type": "thinking", "thinking": "", "signature": "sig"}
        history = History("test", "Be nice.", [{"role": "user", "content": "hi"},
                                               {"role": "assistant", "content": [thinking, text("Hello")]}])
        self.store.save(history)
        self.assertIn(thinking, self.store.load(history.id).messages[1]["content"])  # nothing masked: kept
        history.add("user", f"card {CARD}")
        self.store.save(history)
        self.assertEqual([text("Hello")], self.store.load(history.id).messages[1]["content"])

    def test_traces_and_tasks_are_encrypted(self):
        self.key()
        agent = self.agent([call("create_task", {"title": "Refund sam@example.com", "assignee": "test"})],
                           [call("update_task", {"task_id": 1, "status": "done", "note": f"card {CARD}"})],
                           "Done.", task_list=True)
        reply = agent.chat("refund me")

        # Every saved text is encrypted. (Not "doesn't contain 4242": encrypted text can, by chance.)
        for db, sql in (("traces.db", "SELECT input, output FROM spans"), ("tasks.db", "SELECT title, note FROM tasks")):
            for row in self.raw(db, sql):
                for value in row:
                    self.assertTrue(not value or value.startswith("enc1:"), (db, value))
        self.assertEqual(("Refund sam@example.com", "card [full card number removed when saved, ending 4242]"),
                         (tasks.find_tasks()[0]["title"], tasks.find_tasks()[0]["note"]))
        self.assertIn("refund me", [s["input"] for s in tracing.load_trace(reply.trace_id)])


class ManageDataTest(Base):
    def test_delete_one_conversation_everywhere(self):
        keep, gone = History("test", "x", [{"role": "user", "content": "a"}]), History("test", "x", [{"role": "user", "content": "b"}])
        for history in (keep, gone):
            self.store.save(history)
            tasks.save_task(history.id, "test", "t", "test")
            with tracing.span("agent", "test", agent="test", conversation_id=history.id):
                pass
        self.assertEqual({"chats": 1, "traces": 1, "tasks": 1, "approvals": 0, "files": 0}, manage_data.delete(gone.id))
        self.assertEqual([keep.id], [t["conversation_id"] for t in tasks.find_tasks()])
        self.store.load(keep.id)

    def test_purge_old_data(self):
        old = History("test", "x", [{"role": "user", "content": "old"}])
        self.store.save(old)
        tasks.save_task(old.id, "test", "t", "test")
        later = datetime.now(timezone.utc) + timedelta(days=31)
        with patch.object(manage_data, "datetime", types.SimpleNamespace(now=lambda tz: later)):
            self.assertEqual({"chats": 1, "traces": 0, "tasks": 1, "approvals": 0, "files": 0}, manage_data.purge(30))
        self.assertEqual({"chats": 0, "traces": 0, "tasks": 0, "approvals": 0, "files": 0}, manage_data.purge(30))

    def test_encrypt_what_was_saved_before(self):
        history = History("test", "x", [{"role": "user", "content": f"card {CARD}"}])
        self.store.save(history)  # no key yet
        tasks.save_task(history.id, "test", "sam@example.com", "test")
        with self.assertRaisesRegex(DataKeyError, "Set AGENT_DATA_KEY"):
            manage_data.encrypt()
        self.key()
        manage_data.encrypt()
        self.assertTrue(self.raw("history.db", "SELECT messages FROM conversations")[0][0].startswith("enc1:"))
        self.assertTrue(self.raw("tasks.db", "SELECT title FROM tasks")[0][0].startswith("enc1:"))
        self.assertEqual("card [full card number removed when saved, ending 4242]", self.store.load(history.id).messages[0]["content"])

        self.key(f"{OTHER_KEY},{KEY}")  # change keys: new key first, then encrypt again
        manage_data.encrypt()
        self.key(OTHER_KEY)
        self.assertEqual("sam@example.com", tasks.find_tasks()[0]["title"])


# --- Many conversations at once ------------------------------------------------------------------

class ConcurrencyTest(Base):
    def test_different_tools_run_at_the_same_time(self):
        running, most = [], [0]

        def slow(name):
            def run(note: Note) -> str:
                running.append(name)
                most[0] = max(most[0], len(running))
                time.sleep(0.3)
                running.remove(name)
                return f"{name}: {note.text}"
            run.__name__, run.__doc__ = name, "Slow."
            return tool(run)

        agent = self.agent([call("a", {"text": "1"}, "t1"), call("b", {"text": "2"}, "t2"), call("a", {"text": "3"}, "t3")],
                           "ok", tools=[slow("a"), slow("b")])
        reply = agent.chat("go")
        results = self.requests[1]["messages"][-1]["content"]
        self.assertEqual([("t1", "a: 1"), ("t2", "b: 2"), ("t3", "a: 3")],
                         [(r["tool_use_id"], r["content"]) for r in results])  # in the order asked
        self.assertEqual(2, most[0])  # a and b together, never a twice at once
        spans = tracing.load_trace(reply.trace_id)
        root = next(s for s in spans if s["kind"] == "agent")
        self.assertEqual({root["id"]}, {s["parent_id"] for s in spans if s["kind"] == "tool"})

    def specialist(self, name, *turns):
        module = types.ModuleType(f"fake_{name}_{id(self)}")
        client = fake_claude(*turns, delay=0.3)
        module.build = lambda store=None: Agent(name, f"You are {name}.", client=client, store=store,
                                                config=AgentConfig(compact_at=None))
        sys.modules[module.__name__] = module
        self.addCleanup(sys.modules.pop, module.__name__, None)
        return Specialist(name, module.__name__, f"Does {name}.")

    def test_specialists_asked_together_are_undone_together(self):
        team = [self.specialist("billing", "Refund is possible."), self.specialist("tech", "App is fixed.")]
        boss = self.agent([call("billing", {"request": "Refund?"}, "t1"), call("tech", {"request": "App?"}, "t2")],
                          500, name="boss", team=team, task_list=False, store=self.store)
        with self.assertRaises(anthropic.InternalServerError):
            boss.chat("Refund me and fix the app")
        (start_1, end_1), (start_2, end_2) = self.raw(
            "traces.db", "SELECT started_at, started_at + duration_ms / 1000.0 FROM spans WHERE kind = 'tool'")
        self.assertLess(max(start_1, start_2), min(end_1, end_2))  # both specialists worked at the same time
        self.assertEqual([], self.raw("history.db", "SELECT agent FROM conversations"))  # both forgotten

    def test_two_messages_in_one_chat_take_turns(self):
        first = self.agent("Hi!", store=self.store)
        first.chat("hello")
        id = first.history.id
        a, b = (Agent("test", "Be nice.", client=fake_claude(reply, delay=0.2), store=self.store,
                      config=AgentConfig(compact_at=None)) for reply in ("Answer A", "Answer B"))
        a.resume(id)
        b.resume(id)
        threads = [threading.Thread(target=agent.chat, args=(message,)) for agent, message in ((a, "one"), (b, "two"))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        said = [text for role, text in self.store.load(id).transcript() if role == "user"]
        self.assertEqual("hello", said[0])
        self.assertEqual({"one", "two"}, set(said[1:]))  # neither message lost

    def test_save_refuses_to_overwrite_a_newer_copy(self):
        # Two server processes don't share the conversation lock: the revision check is what stops one
        # from overwriting the other's answer.
        saved = History("test", "Be nice.")
        saved.add("user", "hello")
        self.store.save(saved)
        one, two = self.store.load(saved.id), self.store.load(saved.id)
        one.add("assistant", "from process one")
        self.store.save(one)
        two.add("assistant", "from process two")
        with self.assertRaises(SaveConflict):
            self.store.save(two)
        self.assertEqual("from process one", list(self.store.load(saved.id).transcript())[-1][1])
        self.store.save(one)  # the copy that won can keep saving
        with self.assertRaises(SaveConflict):  # a new record never replaces an existing one
            self.store.save(History("test", "Be nice.", id=saved.id))
        self.store.delete(saved.id)
        with self.assertRaises(SaveConflict):  # nor does a turn bring back a deleted chat
            self.store.save(one)

    def test_turn_saved_elsewhere_meanwhile_is_not_overwritten(self):
        first = self.agent("Hi!", store=self.store)
        first.chat("hello")
        id = first.history.id

        @tool
        def other_process(note: Note) -> str:
            """Meanwhile another process answers in the same chat."""
            other = self.store.load(id)
            other.add("user", "from elsewhere")
            other.add("assistant", "answered elsewhere")
            self.store.save(other)
            return "done"

        agent = Agent("test", "Be nice.", client=fake_claude([call("other_process", {"text": "x"})], "Answer"),
                      store=self.store, tools=[other_process], config=AgentConfig(compact_at=None))
        agent.resume(id)
        with self.assertRaises(SaveConflict):
            agent.chat("my question")
        self.assertEqual(2, len(agent.history.messages))  # the turn is forgotten in memory
        said = [t for _, t in self.store.load(id).transcript()]
        self.assertEqual(["hello", "Hi!", "from elsewhere", "answered elsewhere"], said)

    def test_a_stale_agent_catches_up(self):
        first = self.agent("Hi!", store=self.store)
        first.chat("hello")
        stale = self.agent("Sure.", store=self.store)
        stale.resume(first.history.id)
        other = Agent("test", "Be nice.", client=fake_claude("Noted."), store=self.store, config=AgentConfig(compact_at=None))
        other.resume(first.history.id)
        other.chat("my order is A-2002")
        self.requests.clear()
        stale.chat("what's my order?")
        sent = [m["content"] for m in self.requests[0]["messages"] if m["role"] == "user"]
        self.assertEqual(["hello", "my order is A-2002", "what's my order?"], sent)


if __name__ == "__main__":
    unittest.main()

"""Shared fakes and fixtures for the tests: fake model APIs, a test base with its own data folder,
and the example project (examples/support-team) on the import path."""

import json
import os
import re
import sqlite3
import sys
import tempfile
import threading
import time
import types
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import anthropic
import httpx2
from pydantic import BaseModel

# Many tests send a server error to check what happens when a call fails: no retries, unless a
# test asks for them (AgentConfig(max_retries=...)). Set before any AgentConfig is made.
os.environ["AGENT_MAX_RETRIES"] = "0"

# The example project's agents are imported as agents.<name>.agent, like `plugaroo` does in a project.
EXAMPLE = Path(__file__).parents[1] / "examples" / "support-team"
sys.path.insert(0, str(EXAMPLE))

from plugaroo import Agent, AgentConfig, HistoryStore, Specialist, approvals, db, files, tasks, tool, tracing
from plugaroo.commands import data as manage_data
from plugaroo.privacy import new_key

db_module = db  # Base.raw() takes a parameter named db

if db.shared():
    # Run against Postgres or DynamoDB (AGENT_DATABASE_URL set): every test folder gets its own
    # schema or table names, so tests never see each other's rows, as with their own SQLite files.
    import hashlib

    db.schema = lambda path: "t_" + hashlib.sha1(str(Path(path).resolve().parent).encode()).hexdigest()[:16]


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


def pdf(text: str) -> bytes:
    """A one-page PDF with this text (no PDF library needed)."""
    stream = f"BT /F1 18 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
               b"/Resources << /Font << /F1 5 0 R >> >> >>",
               b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    return out + b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objects) + 1, xref)


CARD = "4242 4242 4242 4242"


KEY, OTHER_KEY = new_key(), new_key()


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
        """Fields as saved (encrypted), in any database: `SELECT a, b FROM table`."""
        if not db_module.shared():
            with closing(sqlite3.connect(self.folder / db)) as connection:
                return connection.execute(sql).fetchall()
        from plugaroo import approvals, files, history, tasks, tracing
        from plugaroo.storage import table

        fields, name = re.fullmatch(r"SELECT (.+) FROM (\w+)", sql).groups()
        schema = {s.name: s for s in (history.CONVERSATIONS, tasks.TASKS, approvals.APPROVALS, files.FILES,
                                      tracing.SPANS)}[name]
        fields = tuple(f.strip() for f in fields.split(","))
        return [tuple(r[f] for f in fields) for r in table(schema, self.folder / db).find(fields=fields)]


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


class Note(BaseModel):
    text: str


sorted_calls = []


@tool
def sort_it(note: Note) -> str:
    """Sort the problem."""
    sorted_calls.append(note.text)
    return "billing, high"


class City(BaseModel):
    city: str


@tool
def weather(query: City) -> str:
    """Get the weather."""
    return f"Sunny in {query.city}"


class Ticket(BaseModel):
    category: str
    urgency: str

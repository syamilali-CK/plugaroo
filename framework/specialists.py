"""Plugging agents into another agent.

A `Specialist` names an agent folder and says when to use it. `as_tool()` turns it into a tool:
the calling agent sends a request, the specialist gets the customer's conversation plus that
request, and its reply comes back as the tool result.

- The specialist always sees the customer's own conversation, however deep it sits in the team
  (main -> support -> triage): never a copy of a copy.
- An agent with keep_memory=True (the default) remembers its earlier calls in the same
  conversation, and is only sent what's new since then. Its memory is saved next to the
  caller's chat, so it survives a restart. With keep_memory=False it starts fresh every call.
- If the caller's turn is undone (an error, Ctrl+C, a refusal), the specialist's memory of that
  turn is undone too, so caller and specialist never disagree about what happened.
- Specialists asked in the same step run at the same time (see Agent._run_tools); one specialist's
  memory of a conversation is only ever worked on by one call at a time.

Handoffs: with handoff=True in the registry entry, calling the specialist hands the conversation
over instead of asking it something. Its reply goes straight to the customer, and the customer's
next messages go to it directly, until it calls hand_back; then the caller answers again.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path

from pydantic import BaseModel, Field

from .history import History, HistoryStore, conversation_lock, files_in
from .tools import Tool, ToolError


class SpecialistRequest(BaseModel):
    request: str = Field(description="What the specialist should do or answer, with any details the customer gave")


class HandBack(BaseModel):
    reason: str = Field(description="Why, e.g. what the customer wants now that's outside your role")


HANDOFF_GUIDE = Path(__file__).with_name("handoff.md")  # added to the prompt of agents that take handoffs
_hand_back: ContextVar[list[str] | None] = ContextVar("hand_back", default=None)  # set while a handed-to agent works


def hand_back_tool(caller: str) -> Tool:
    def hand_back(request: HandBack) -> str:
        reasons = _hand_back.get()
        if reasons is not None:
            reasons.append(request.reason)
        return f"Handed back to {caller}."

    return Tool("hand_back", f"Hand the conversation back to {caller}, which then answers the customer's "
                f"latest message. Use it when the customer wants something outside your role.",
                HandBack, hand_back, ends_turn=True)


# --- The message being answered, shared by every agent working on it ----------------------------

@dataclass
class _Run:
    store: HistoryStore | None  # where specialists keep their memory: the customer-facing agent's store
    customer_chat: Callable[[], Iterable[tuple[str, str]]]  # the conversation the customer sees
    chat_version: Callable[[], int]  # goes up each time that conversation is summarised
    customer_files: Callable[[], list[dict]] = list  # file references the customer sent, in order
    lock: threading.Lock = field(default_factory=threading.Lock)  # specialists working at once share the undo logs


UndoLog = dict[tuple[str, str], Callable[[], None]]  # (conversation id, agent): how to undo its memory changes

_run: ContextVar[_Run | None] = ContextVar("run", default=None)
_turn_log: ContextVar[UndoLog | None] = ContextVar("turn_log", default=None)  # the innermost turn's undo log


@contextmanager
def caller_turn(agent) -> Iterator[Callable[[], None]]:
    """Wrap one turn of an agent that may call specialists. Yields `undo`, which puts every
    specialist memory changed during the turn back as it was. Used by Agent.chat."""
    run = _run.get()
    token = None
    if run is None:  # the agent the customer talks to
        history = agent.history
        run = _Run(agent.store, history.transcript, lambda: history.meta.get("compactions", 0),
                   lambda: files_in(history.archive + history.messages))
        token = _run.set(run)
    parent = _turn_log.get() if token is None else None
    log: UndoLog = {}
    log_token = _turn_log.set(log)

    def undo() -> None:
        with run.lock:
            restores = list(log.values())
            log.clear()
        for restore in reversed(restores):
            restore()

    try:
        yield undo
    finally:
        _turn_log.reset(log_token)
        if parent is not None:  # kept changes can still be undone if the caller's turn is
            with run.lock:
                for key, restore in log.items():
                    parent.setdefault(key, restore)
        if token:
            _run.reset(token)


SPEAKERS = {"user": "Customer", "assistant": "Assistant", "summary": "Summary of the earlier conversation"}


def _lines(chat: Iterable[tuple[str, str]]) -> str:
    return "\n".join(f"{SPEAKERS[role]}: {text}" for role, text in chat)


# --- Specialists ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class Specialist:
    name: str  # also the tool name, and the {{placeholder}} in the manager's prompt
    path: str  # the agent's module, e.g. "agents.support.agent"; it must have a build() function
    description: str  # tells the calling agent when to use this specialist
    # True: calling it hands the conversation over (it talks to the customer until it hands back),
    # instead of asking it something and passing its answer on.
    handoff: bool = False

    def as_tool(self) -> Tool:
        build = import_module(self.path).build  # fails at startup if the path is wrong
        unsaved: dict[str, object] = {}  # memories by conversation id, when there's no store

        def ask(request: SpecialistRequest, history: History) -> str:
            run = _run.get()
            store = run.store if run else None
            chat = list(run.customer_chat() if run else history.transcript())
            version = run.chat_version() if run else history.meta.get("compactions", 0)
            agent = build(store)
            if self.handoff:
                agent.take_handoffs(history.agent)
            if not agent.keep_memory:
                agent.store = None  # nothing to remember, nothing to save
            # Its memory of this conversation: one call at a time, from loading it to saving it.
            with conversation_lock(history.id, agent.name) if agent.keep_memory else nullcontext():
                if not self.handoff:
                    return _ask(agent, request, history, run, store, chat, version, unsaved)
                reasons: list[str] = []
                token = _hand_back.set(reasons)
                try:
                    text = _ask(agent, request, history, run, store, chat, version, unsaved, handoff=True)
                finally:
                    _hand_back.reset(token)
            if reasons:  # the caller takes the conversation back
                raise ToolError(f"{self.name} handed the conversation back: {reasons[-1]}")
            return text

        description = self.description
        if self.handoff:
            description += (f" Calling it hands the conversation over: {self.name} then talks to the customer "
                            "directly and its reply goes straight to them, until it hands back. Say why in the request.")
        return Tool(self.name, description, SpecialistRequest, ask, takes_history=True,
                    ends_turn=self.handoff, handoff=self.handoff)


def _ask(agent, request: SpecialistRequest, history: History, run: _Run | None, store: HistoryStore | None,
         chat: list[tuple[str, str]], version: int, unsaved: dict, handoff: bool = False) -> str:
    remembered = False
    if agent.keep_memory and store:
        try:
            agent._start(store.load(history.id, agent.name))
            remembered = True
        except LookupError:
            pass
    elif agent.keep_memory and history.id in unsaved:
        agent = unsaved[history.id]
        remembered = True
    if not remembered:
        # Same conversation id, so whatever it does (e.g. a ticket) points to this chat.
        agent.reset(conversation_id=history.id)
        agent.history.meta["called_by"] = history.agent

    log = _turn_log.get()
    if agent.keep_memory and run and log is not None:
        with run.lock:
            key = (history.id, agent.name)
            if key not in log:
                log[key] = _undo_for(agent, store, unsaved, remembered)

    seen = agent.history.meta.get("seen", 0) if remembered else 0
    summarised = remembered and agent.history.meta.get("chat_version", 0) != version
    if summarised:  # the caller's chat was summarised since: positions changed, send it again
        context = f"The conversation was summarised since you were last asked. Here it is now:\n{_lines(chat)}"
    elif not seen:
        context = f"Conversation so far:\n{_lines(chat)}"
    elif chat[seen:]:
        context = f"New in the conversation since you were last asked:\n{_lines(chat[seen:])}"
    else:
        context = "Nothing new in the conversation since you were last asked."

    if not handoff:
        message = f"{context}\n\nRequest from {history.agent}: {request.request}"
    elif history.meta.get("handed_to") == agent.name:  # already talking to the customer
        message = f"{context}\n\nReply to the customer's latest message."
    else:
        message = (f"{context}\n\n{history.agent} handed this conversation over to you: you're now talking "
                   f"to the customer directly. Why: {request.request}\nReply to the customer.")

    # Files the customer sent that this agent hasn't been given yet: the files themselves, so it
    # reads them as well as its own model can.
    given = set(agent.history.meta.get("files_seen", [])) if remembered else set()
    sent = run.customer_files() if run else files_in(history.archive + history.messages)
    new_files = [f for f in sent if f["file_id"] not in given]

    before = len(agent.history.messages)
    reply = agent.chat(message, files=new_files)
    if agent.keep_memory and len(agent.history.messages) > before:
        agent.history.meta["files_seen"] = sorted(given | {f["file_id"] for f in new_files})
        # A handed-over reply goes into the customer's chat as the next line: it has seen that too.
        shown = handoff and bool(reply.text) and not _hand_back.get()
        agent.history.meta["seen"] = len(chat) + shown
        agent.history.meta["chat_version"] = version
        if store:
            store.save(agent.history)
        else:
            unsaved[history.id] = agent
    return reply.text


def _undo_for(agent, store: HistoryStore | None, unsaved: dict, remembered: bool) -> Callable[[], None]:
    """How to put this specialist's memory back as it is now."""
    conversation_id, name = agent.history.id, agent.name
    if not remembered:  # it didn't remember anything yet: forget it again
        if store:
            return lambda: store.delete(conversation_id, name)
        return lambda: unsaved.pop(conversation_id, None)

    # A full snapshot, so it also undoes a compaction of the specialist's memory.
    messages, archive, meta = list(agent.history.messages), list(agent.history.archive), dict(agent.history.meta)

    def restore() -> None:
        try:
            history = store.load(conversation_id, name) if store else agent.history
        except LookupError:  # deleted meanwhile
            return
        current = history.meta.get("revision")
        history.messages, history.archive, history.meta = list(messages), list(archive), dict(meta)
        if current is not None:  # put the content back, as a new save of the current record
            history.meta["revision"] = current
        if store:
            store.save(history)

    return restore

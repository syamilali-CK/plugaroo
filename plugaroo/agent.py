"""The agent: one prompt + tools + optional output schema, holding one conversation at a time.

Build one Agent per conversation; it's cheap. An Agent holds one conversation's state, so don't
share one between threads. Different Agents can work at the same time: two working on the same
conversation take turns, and the second continues from what the first saved.
"""

from __future__ import annotations

import asyncio
import base64
import contextvars
import json
import logging
import random
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from . import approvals, compaction, files, privacy, tasks, tracing
from .config import AgentConfig
from .files import File
from .history import History, HistoryStore, SaveConflict, conversation_lock
from .hooks import HookContext, Hooks, ToolResult, run_after_tool, run_on_reply
from .prompt import Variable, render_prompt
from .providers import ModelResponse, build_provider, retry_after
from .specialists import HANDOFF_GUIDE, Specialist, caller_turn, hand_back_tool
from .tools import Tool

OnText = Callable[[str], None]
log = logging.getLogger(__name__)
SAFETY = Path(__file__).with_name("safety.md")  # added to every agent's system prompt
MAX_PARALLEL_TOOLS = 8
MAX_WAIT = 30  # seconds, longest wait between retries of a model call
_sleep = time.sleep  # replaced in tests


@dataclass
class AgentReply:
    text: str
    output: BaseModel | None  # set when the agent has an output_schema and finished normally
    stop_reason: str | None
    model: str
    input_tokens: int  # totals across this agent's own API calls in the turn, cached tokens included
    output_tokens: int
    trace_id: str = ""  # everything this turn did, sub-agents included: plugaroo trace <id>


class Agent:
    def __init__(
        self,
        name: str,
        prompt: str | Path,
        *,
        guardrails: str | Path | None = None,
        variables: Mapping[str, Variable] | None = None,
        tools: Sequence[Tool] = (),
        team: Sequence[Specialist] = (),
        task_list: bool | None = None,
        requires: Mapping[str, Sequence[str]] | None = None,
        approval: Sequence[str] = (),
        parallel_tools: bool = True,
        keep_memory: bool = True,
        output_schema: type[BaseModel] | None = None,
        store: HistoryStore | None = None,
        config: AgentConfig | None = None,
        client=None,  # replaces the provider's SDK client, e.g. a fake one in tests
        max_steps: int = 10,
        hooks: Hooks | None = None,
    ):
        self.name = name
        self.prompt = prompt
        self.guardrails = guardrails  # rules added after the prompt
        # A team (the agents in its registry) gives this agent one tool per member, named as in the registry.
        # task_list: True or False switches the task list on or off. None (the default) means
        # on if the agent has a team, off if not.
        self.team = list(team)
        # Prompts can name the team: {{team}} is the whole list, {{<name>}} one member (e.g.
        # {{triage}}). A prompt naming an agent that isn't in the registry fails at startup, so it
        # can't silently point at a missing agent.
        team_variables = {"team": "\n".join(f"- {s.name}: {s.description}" for s in self.team) or "(none)"}
        team_variables |= {s.name: s.name for s in self.team}
        clash = team_variables.keys() & (variables or {}).keys()
        if clash:
            raise ValueError(f"Agent {name}: variables {sorted(clash)} have the same name as its team placeholders")
        self.variables = {**team_variables, **(variables or {})}
        self.task_list = bool(self.team) if task_list is None else task_list
        config = config or AgentConfig()
        own_tools = {t.name for t in tools}  # from its tools.py, not added by the framework
        tools = [*tools, *(s.as_tool() for s in self.team)]
        if self.task_list:
            tools += tasks.task_tools(name, (s.name for s in self.team))
        if config.compact_at:  # long chats get summarised; this finds details in the full chat
            tools.append(compaction.search_tool())
        self.tools = {t.name: t for t in tools}
        if len(self.tools) != len(tools):
            raise ValueError(f"Agent {name} has two tools with the same name")
        # Rules checked in code, not left to the prompt: a tool named here only runs once each tool
        # it requires has worked earlier in the same turn, e.g. {"escalate_to_human": ["triage"]}.
        self.requires = {tool: list(needed) for tool, needed in (requires or {}).items()}
        unknown = sorted({n for tool, needed in self.requires.items() for n in [tool, *needed]} - self.tools.keys())
        if unknown:
            raise ValueError(f"Agent {name}: requires names {unknown}, which it doesn't have as tools. "
                             "If it's an agent, add it to this agent's registry.py")
        # Tools that only run once a person approves: the call is queued (see plugaroo/approvals.py).
        self.approval = set(approval)
        wrong = sorted(self.approval - own_tools)
        if wrong:
            raise ValueError(f"Agent {name}: approval names {wrong}, which aren't tools from its tools.py. "
                             "Approval works for tools, not for agents in its registry.py")
        for tool_name in self.approval:
            approvals.check(self.tools[tool_name])
        # Calls to different tools in one step run at the same time; calls to the same tool, in order.
        self.parallel_tools = parallel_tools
        # When another agent calls this one: True remembers earlier calls in the same conversation
        # (saved with the caller's chat), False starts fresh each call, e.g. to judge every case anew.
        self.keep_memory = keep_memory
        self.output_schema = output_schema
        self.store = store  # None: conversations are not saved
        self.config = config
        self.provider = build_provider(config, client)  # the model API: see plugaroo/providers.py
        # Turns files this agent's model can't read into text (see plugaroo/files.py).
        self.file_reader = build_provider(config.file_reader) if config.file_reader else None
        if self.file_reader and not self.file_reader.reads:
            raise ValueError(f"Agent {name}: its file_reader ({config.file_reader.provider}) can't read files either")
        self._file_blocks: dict[str, dict] = {}  # files as sent to the model, by file id
        self.max_steps = max_steps  # API calls allowed per turn
        # Your own functions run at fixed points of every turn (see plugaroo/hooks.py). Off by default.
        if hooks is not None and not isinstance(hooks, Hooks):
            raise TypeError(f"Agent {name}: hooks must be a Hooks(...), not {type(hooks).__name__}")
        self.hooks = hooks or Hooks()
        self.handoffs_from: str | None = None  # set by take_handoffs
        self.reset()

    def take_handoffs(self, caller: str) -> None:
        """Let `caller` hand conversations to this agent: adds the hand_back tool and the handoff
        guide to its prompt. Called by Specialist for registry entries with handoff=True."""
        if "hand_back" in self.tools and self.handoffs_from is None:
            raise ValueError(f"Agent {self.name} has its own tool named hand_back, which handoffs need")
        self.handoffs_from = caller
        self.tools["hand_back"] = hand_back_tool(caller)
        self.reset()

    def reset(self, conversation_id: str | None = None) -> None:
        """Start a new conversation, picking up any edits to the prompt and guardrails files."""
        system = render_prompt(self.prompt, self.variables)
        if self.task_list:
            system += "\n\n" + render_prompt(tasks.GUIDE)
        system += "\n\n" + render_prompt(SAFETY)
        if self.handoffs_from:
            system += "\n\n" + render_prompt(HANDOFF_GUIDE, {"caller": self.handoffs_from})
        if self.guardrails:
            system += "\n\n" + render_prompt(self.guardrails, self.variables)
        history = History(self.name, system, meta={"provider": self.provider.name})
        if conversation_id:
            history.id = conversation_id
        self._start(history)

    def resume(self, conversation_id: str) -> None:
        """Continue a saved conversation, with the prompt it was started with. Only conversations
        the customer had with this agent: a specialist's memory is continued by its caller."""
        if self.store is None:
            raise LookupError(f"Agent {self.name} has no history store")
        history = self.store.load(conversation_id)
        if history.agent != self.name:
            raise LookupError(f"Conversation {conversation_id} belongs to agent {history.agent}, not {self.name}")
        self._start(history)

    def _start(self, history: History) -> None:
        self.history = history
        self.provider.start_conversation()

    def chat(self, user_input: str | BaseModel, on_text: OnText | None = None,
             files: Sequence[File | dict] = ()) -> AgentReply:
        """Run one user turn, including any tool calls. `on_text` gets the final reply once it's
        ready, never the notes an agent writes to itself between tool calls. `files`: images,
        PDFs or text files sent with the message (File.from_path(...)); see plugaroo/files.py."""
        for file in files:
            if isinstance(file, File):
                file.check()  # before anything is saved
        with conversation_lock(self.history.id, self.name):
            reply = self._chat(user_input, files)
        if on_text and reply.text:
            on_text(reply.text)
        return reply

    async def achat(self, user_input: str | BaseModel, on_text: OnText | None = None,
                    files: Sequence[File | dict] = ()) -> AgentReply:
        """chat() for async code (FastAPI, aiohttp, a bot framework): `await agent.achat(...)`.
        The turn runs in a worker thread, so the event loop keeps serving other requests while the
        model thinks. Same arguments, result and behaviour as chat(); on_text is called from that
        thread. Use one Agent per conversation at a time, as with chat()."""
        return await asyncio.to_thread(self.chat, user_input, on_text, files)

    def _catch_up(self) -> None:
        """If another Agent saved this conversation since this one loaded it (e.g. two messages for
        the same chat handled at once), continue from the saved version."""
        if self.store is None:
            return
        saved = self.store.revision(self.history.id, self.name)
        if saved is not None and saved != self.history.meta.get("revision"):
            self._start(self.store.load(self.history.id, self.name))

    def _chat(self, user_input: str | BaseModel, attached: Sequence[File | dict] = ()) -> AgentReply:
        self._catch_up()
        started_with = self.history.meta.get("provider")
        if started_with and started_with != self.provider.name:
            # Each provider keeps its own reasoning in the history, which no other provider can read.
            raise ValueError(f"Conversation {self.history.id} was started with provider {started_with}, but "
                             f"{self.name} now uses {self.provider.name}. Start a new conversation.")
        if self._should_compact():
            self._compact()
        start = len(self.history.messages)
        content = user_input.model_dump_json() if isinstance(user_input, BaseModel) else user_input
        if attached:  # kept apart; the history holds references (a file passed on by a caller already is)
            refs = [files.save(self.history.id, f) if isinstance(f, File) else
                    {k: f[k] for k in ("type", "file_id", "name", "media_type", "kind")} for f in attached]
            self.history.add("user", ([{"type": "text", "text": content}] if content else []) + refs)
        else:
            self.history.add("user", content)
        told = self.history.meta.get("approvals_told", [])
        news, covered = approvals.news(self.history.id, told)
        if news:  # requests that needed approval were decided since this agent's last turn
            self.history.add("user", [{"type": "text", "text": news}])
        handed_to = self.history.meta.get("handed_to")  # an agent this one handed the conversation to
        with caller_turn(self) as undo_specialists, \
                tracing.span("agent", self.name, agent=self.name, conversation_id=self.history.id, input=content) as step:
            try:
                reply = self._pass_on(handed_to) if handed_to else None
                if reply is None:
                    reply = self._run_turn(start)
            except BaseException:  # including Ctrl+C
                self.history.undo_to(start)  # keep history valid so the user can retry
                undo_specialists()  # and forget it in the specialists' memory too
                if handed_to:
                    self.history.meta["handed_to"] = handed_to
                raise
            if len(self.history.messages) <= start:  # the turn was forgotten (refused or cut off)
                undo_specialists()
            step.output = reply.text
            if reply.stop_reason in ("refusal", "max_tokens"):
                step.error = f"stopped: {reply.stop_reason}"
        reply.trace_id = step.trace_id
        if covered and len(self.history.messages) > start:  # it was told (the turn wasn't forgotten)
            self.history.meta["approvals_told"] = told + covered
        if self.store and len(self.history.messages) > start:
            try:
                self.store.save(self.history)
            except SaveConflict:  # another process saved this chat meanwhile: its version wins
                self.history.undo_to(start)
                raise
        return reply

    def _pass_on(self, name: str) -> AgentReply | None:
        """The conversation was handed to `name`: it answers the customer. Returns None if it
        handed the conversation back, so this agent answers instead."""
        if name not in self.tools:  # unplugged from the registry since: take the conversation back
            del self.history.meta["handed_to"]
            return None
        call = {"name": name, "input": {"request": "Reply to the customer's latest message."}}
        with tracing.span("tool", name, agent=self.name, conversation_id=self.history.id,
                          input="(handed over: the customer's message goes to it directly)") as step:
            text, is_error = self.tools[name].run(call["input"], self.history)
            step.output = text
        if is_error:  # handed back, or it failed: this agent takes the conversation again
            del self.history.meta["handed_to"]
            self.history.add("user", [{"type": "text", "text": (
                f"Automatic note: the conversation was handed over to {name}, and is back with you now. "
                f"{text}\nReply to the customer's latest message.")}])
            return None
        self.history.add("assistant", [{"type": "text", "text": text}])
        return AgentReply(text, None, "end_turn", f"(handed to {name})", 0, 0)

    def _should_compact(self) -> bool:
        limit = self.config.compact_at
        return bool(limit) and self.history.meta.get("context_tokens", 0) >= limit and len(self.history.messages) > 1

    def _compact(self) -> None:
        """Replace the conversation with a summary. Runs between turns, never inside a tool round.
        If it fails, the turn goes ahead with the full conversation."""
        history = self.history
        with tracing.span("compact", self.name, agent=self.name, conversation_id=history.id,
                          input=f"{len(history.messages)} messages") as step:
            try:
                response = self._request(
                    system=render_prompt(compaction.GUIDE),
                    messages=[{"role": "user", "content": compaction.render(history.messages)}],
                    tools=[], allow_tools=False, output_schema=None)
                summary = response.text.strip()
                if response.stop_reason != "end_turn" or not summary:
                    raise RuntimeError(f"no summary (stop reason: {response.stop_reason})")
            except Exception as e:
                step.error = f"{type(e).__name__}: {e}"
                log.warning("Could not compact conversation %s, carrying on in full: %s", history.id, e)
                return
            # New lists, not edits: snapshots of the old ones (e.g. for undo) stay valid.
            history.archive = history.archive + (history.messages[1:] if history.compacted else history.messages)
            history.messages = [{"role": "user", "content": compaction.SUMMARY_HEADER + summary}]
            history.meta = {**history.meta, "compactions": history.meta.get("compactions", 0) + 1, "context_tokens": 0}
            step.output = summary
        if self.store:
            self.store.save(history)

    def _run_turn(self, start: int) -> AgentReply:
        input_tokens = output_tokens = 0
        succeeded: set[str] = set()  # tools that worked this turn, for self.requires
        reminded = False
        for step in range(1, self.max_steps + 1):
            # On the last step tools are switched off, so the model has to answer.
            response = self._call_model(allow_tools=step < self.max_steps)
            input_tokens += response.usage.all_input_tokens
            output_tokens += response.usage.output_tokens
            # The full content (incl. the provider's reasoning blocks), not just the text.
            self.history.add("assistant", response.content)
            if response.stop_reason == "tool_use":
                results = self._run_tools(response.tool_calls, succeeded)
                self.history.add("user", results)
                ender = next(((call, result) for call, result in zip(response.tool_calls, results)
                              if not result["is_error"] and self.tools.get(call["name"]) and
                              self.tools[call["name"]].ends_turn), None)
                if ender:  # handed over or back: that tool's result is the reply
                    call, result = ender
                    if self.tools[call["name"]].handoff:
                        self.history.meta["handed_to"] = call["name"]
                    text = result["content"]
                    if text and self.hooks.on_reply:
                        text = run_on_reply(self.hooks, text, self._hook_context())
                    if text:
                        self.history.add("assistant", [{"type": "text", "text": text}])
                    return AgentReply(text, None, "end_turn", response.model, input_tokens, output_tokens)
                continue
            if response.stop_reason == "end_turn" and self.task_list and not reminded and step < self.max_steps:
                note = tasks.reminder(self.history.id, self.name)
                if note:  # it tried to reply with work unfinished: send the reply back, once
                    reminded = True
                    self.history.add("user", [{"type": "text", "text": note}])
                    continue
            break

        text = response.text
        output = None
        if response.stop_reason == "refusal":
            text = "Sorry, I can't help with that request."
        else:
            text = privacy.mask_cards(text, privacy.SHOWN)  # never show a full card number
            if text and self.hooks.on_reply:  # before the output schema is checked: hooks can't break it
                text = run_on_reply(self.hooks, text, self._hook_context())
            if self.output_schema and response.stop_reason == "end_turn":
                output = self.output_schema.model_validate_json(text)

        # A refused turn, or one cut off before any text or during a tool call,
        # can't be continued from. Forget it.
        cut_off = response.stop_reason == "max_tokens" and (not text or response.tool_calls)
        if response.stop_reason == "refusal" or cut_off:
            self.history.undo_to(start)

        return AgentReply(text, output, response.stop_reason, response.model, input_tokens, output_tokens)

    def _call_model(self, allow_tools: bool) -> ModelResponse:
        response = self._request(
            system=self.history.system, messages=self._with_files(self.history.messages),
            tools=[t.definition() for t in self.tools.values()], allow_tools=allow_tools,
            output_schema=self.output_schema)
        # The size of the next request, to know when to compact.
        self.history.meta["context_tokens"] = response.usage.all_input_tokens + response.usage.output_tokens
        return response

    def _with_files(self, messages: list[dict]) -> list[dict]:
        """The messages with each file reference replaced by what this agent's model can take: the
        file itself if its provider reads that kind, otherwise the file as text."""
        if not any(m["role"] == "user" and isinstance(m["content"], list) and
                   any(b["type"] == "file" for b in m["content"]) for m in messages):
            return messages
        out = []
        for m in messages:
            if m["role"] == "user" and isinstance(m["content"], list) and any(b["type"] == "file" for b in m["content"]):
                m = {**m, "content": [self._file_block(b) if b["type"] == "file" else b for b in m["content"]]}
            out.append(m)
        return out

    def _file_block(self, ref: dict) -> dict:
        block = self._file_blocks.get(ref["file_id"])
        if block is None:
            try:
                if ref["kind"] in self.provider.reads:
                    block = {**ref, "data": base64.b64encode(files.load(ref["file_id"])).decode()}
                else:
                    text = files.as_text(ref, self._describe if self.file_reader else None)
                    block = {"type": "text", "text": (
                        f"[The customer sent {ref['name']}. You can't open it yourself; here is its content "
                        f"as text:]\n{text}" if text else
                        f"[The customer sent {ref['name']} ({ref['kind']}), which you can't open. If you need "
                        "to know what it shows, ask them to describe it.]")}
            except LookupError:
                block = {"type": "text", "text": f"[The customer sent {ref['name']}, which is no longer kept.]"}
            self._file_blocks[ref["file_id"]] = block
        return block

    def _describe(self, ref: dict, data: bytes) -> str | None:
        """Ask the file reader to turn a file into text. None if it can't."""
        reader = self.file_reader
        if ref["kind"] not in reader.reads:
            return None
        with tracing.span("model", self.config.file_reader.model, agent=self.name, conversation_id=self.history.id,
                          input=f"read {ref['name']}") as step:
            try:
                file = {**ref, "data": base64.b64encode(data).decode()}
                response = reader.complete(
                    system="You read files for a customer support team.",
                    messages=[{"role": "user", "content": [file, {"type": "text", "text": files.describe_prompt(ref)}]}],
                    tools=[], allow_tools=False, output_schema=None, on_text=None)
            except Exception as e:  # the agent still works, without the file's content
                step.error = f"{type(e).__name__}: {e}"
                log.warning("%s: the file reader could not read %s: %s", self.name, ref["name"], e)
                return None
            step.provider, step.name = reader.name, response.model
            step.input_tokens, step.output_tokens = response.usage.input_tokens, response.usage.output_tokens
            step.output = response.text
        return response.text.strip() if response.stop_reason == "end_turn" else None

    def _request(self, *, system: str, messages: list[dict], tools: list[dict], allow_tools: bool,
                 output_schema: type[BaseModel] | None) -> ModelResponse:
        """One model call through the provider, traced. A failure that may pass (rate limit, server
        error, dropped connection) is tried again up to config.max_retries times, waiting longer
        each time, or as long as the server asks."""
        with tracing.span("model", self.config.model, agent=self.name, conversation_id=self.history.id,
                          input=f"{len(messages)} messages") as step:
            failures = []
            while True:
                try:
                    response = self.provider.complete(system=system, messages=messages, tools=tools,
                                                      allow_tools=allow_tools, output_schema=output_schema, on_text=None)
                    break
                except Exception as e:
                    if len(failures) >= self.config.max_retries or not self.provider.retryable(e):
                        raise
                    failures.append(type(e).__name__)
                    wait = retry_after(e)
                    wait = min(wait if wait is not None else 2 ** (len(failures) - 1) * random.uniform(0.5, 1.0), MAX_WAIT)
                    log.warning("%s: model call failed (%s), retry %d of %d in %.1fs", self.name, e,
                                len(failures), self.config.max_retries, wait)
                    _sleep(wait)
            usage = response.usage
            step.provider = self.provider.name
            step.name = response.model  # the model that answered, e.g. the fallback after a refusal
            step.input_tokens, step.output_tokens = usage.input_tokens, usage.output_tokens
            step.cache_read_tokens, step.cache_write_tokens = usage.cache_read_tokens, usage.cache_write_tokens
            calls = [b["name"] for b in response.tool_calls]
            step.output = f"[{response.stop_reason}] " + (f"calls {', '.join(calls)}. " if calls else "") + response.text
            if failures:
                step.output = f"(retried after {', '.join(failures)}) " + step.output
            return response

    def _hook_context(self) -> HookContext:
        return HookContext(agent=self.name, conversation_id=self.history.id)

    def _run_tools(self, calls: list[dict], succeeded: set[str]) -> list[dict]:
        """Run every tool call in the reply; all results go back in one message. Calls to different
        tools run at the same time, calls to the same tool one after another in the order given."""
        done_before = set(succeeded)  # requirements are met by tools from earlier steps only
        results: list[tuple[str, bool, bool]] = [("", True, False)] * len(calls)
        groups: dict[str, list[int]] = {}
        for i, call in enumerate(calls):
            groups.setdefault(call["name"], []).append(i)

        def run_group(indexes: list[int]) -> None:
            for i in indexes:
                results[i] = self._run_tool(calls[i], done_before)

        if not self.parallel_tools or len(groups) == 1:
            run_group(list(range(len(calls))))
        else:
            with ThreadPoolExecutor(max_workers=min(MAX_PARALLEL_TOOLS, len(groups))) as pool:
                # Each thread starts from this turn's context, so traces and specialists' memory
                # know which turn the call belongs to.
                futures = [pool.submit(contextvars.copy_context().run, run_group, indexes)
                           for indexes in groups.values()]
                try:
                    for future in futures:
                        future.result()
                except BaseException:  # e.g. Ctrl+C: don't start the rest; running ones finish first
                    for future in futures:
                        future.cancel()
                    raise

        for call, (_, is_error, ran) in zip(calls, results):
            if ran and not is_error:
                succeeded.add(call["name"])
        return [{"type": "tool_result", "tool_use_id": call["id"], "content": text, "is_error": is_error}
                for call, (text, is_error, _) in zip(calls, results)]

    def _run_tool(self, call: dict, done_before: set[str]) -> tuple[str, bool, bool]:
        """Returns (result text, is_error, whether the tool actually ran)."""
        with tracing.span("tool", call["name"], agent=self.name, conversation_id=self.history.id,
                          input=json.dumps(call["input"], ensure_ascii=False)) as step:
            missing = [n for n in self.requires.get(call["name"], []) if n not in done_before]
            ran = False
            if missing:
                text, is_error = (f"Not allowed yet: use {', '.join(missing)} first, then call "
                                  f"{call['name']} again with what it returns."), True
            elif call["name"] in self.approval:  # queued for a person, not run now
                text = approvals.request(self.history.id, self.name, self.tools[call["name"]], call["input"])
                is_error = text.startswith("Invalid input")
            elif call["name"] in self.tools:
                text, is_error = self.tools[call["name"]].run(call["input"], self.history)
                ran = True
                if self.hooks.after_tool:
                    result = run_after_tool(self.hooks, ToolResult(call["name"], call["input"], text, is_error),
                                            self._hook_context())
                    text, is_error = result.text, result.is_error
            else:
                text, is_error = f"Unknown tool: {call['name']}", True
            step.output = text
            if is_error:
                step.error = text
        return text, is_error, ran

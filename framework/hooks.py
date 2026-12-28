"""Hooks: your own Python functions, run by the agent at fixed points of every turn.

Optional and off by default. Set them in an agent's agent.py:

    Agent(..., hooks=Hooks(on_reply=[mask_ids, add_footer], after_tool=[drop_internal_fields]))

Two hook points, each with a fixed contract (the same type in and out, so hooks chain: each one
gets the previous one's result, in the order listed):

    on_reply(text: str, ctx: HookContext) -> str
        The agent's final reply, before it is returned (to the customer, or to the agent that
        called this one). Its saved history keeps what the model wrote: that's what the model
        remembers, and editing a model's own words can break its saved reasoning.
    after_tool(result: ToolResult, ctx: HookContext) -> ToolResult
        Every tool result (MCP tools and team members included) before the model reads it. What
        it returns is what the model sees and what is saved.

A hook that raises, or returns the wrong type, stops the turn with HookError: a hook that masks
data must never be skipped quietly. Each hook run is traced as a "hook" step.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from . import tracing


class HookError(RuntimeError):
    """A hook failed or returned the wrong type. The turn is stopped and forgotten."""


@dataclass(frozen=True)
class HookContext:
    """The same for every hook: where it is running."""
    agent: str
    conversation_id: str


@dataclass(frozen=True)
class ToolResult:
    name: str  # the tool's name as the model sees it
    input: dict[str, Any]  # what the model sent
    text: str  # the result the model will read
    is_error: bool


OnReply = Callable[[str, HookContext], str]
AfterTool = Callable[[ToolResult, HookContext], ToolResult]


def _as_list(value, point: str) -> tuple:
    hooks = (value,) if callable(value) else tuple(value or ())
    for hook in hooks:
        if not callable(hook):
            raise TypeError(f"Hooks.{point}: {hook!r} is not a function")
    return hooks


@dataclass(frozen=True)
class Hooks:
    on_reply: Sequence[OnReply] | OnReply = field(default=())
    after_tool: Sequence[AfterTool] | AfterTool = field(default=())

    def __post_init__(self):
        object.__setattr__(self, "on_reply", _as_list(self.on_reply, "on_reply"))
        object.__setattr__(self, "after_tool", _as_list(self.after_tool, "after_tool"))

    def __bool__(self) -> bool:
        return bool(self.on_reply or self.after_tool)


def _name(hook) -> str:
    return getattr(hook, "__name__", type(hook).__name__)


def run_on_reply(hooks: Hooks, text: str, ctx: HookContext) -> str:
    for hook in hooks.on_reply:
        with tracing.span("hook", _name(hook), agent=ctx.agent, conversation_id=ctx.conversation_id,
                          input=text) as step:
            try:
                new = hook(text, ctx)
            except Exception as e:
                step.error = f"{type(e).__name__}: {e}"
                raise HookError(f"on_reply hook {_name(hook)} failed: {type(e).__name__}: {e}") from e
            if not isinstance(new, str):
                step.error = f"returned {type(new).__name__}"
                raise HookError(f"on_reply hook {_name(hook)} must return str, not {type(new).__name__}")
            step.output = new
        text = new
    return text


def run_after_tool(hooks: Hooks, result: ToolResult, ctx: HookContext) -> ToolResult:
    for hook in hooks.after_tool:
        with tracing.span("hook", _name(hook), agent=ctx.agent, conversation_id=ctx.conversation_id,
                          input=f"{result.name}: {result.text}") as step:
            try:
                new = hook(result, ctx)
            except Exception as e:
                step.error = f"{type(e).__name__}: {e}"
                raise HookError(f"after_tool hook {_name(hook)} failed on {result.name}: "
                                f"{type(e).__name__}: {e}") from e
            if not isinstance(new, ToolResult) or not isinstance(new.text, str):
                step.error = f"returned {type(new).__name__}"
                raise HookError(f"after_tool hook {_name(hook)} must return a ToolResult with text, "
                                f"not {type(new).__name__}")
            if new.name != result.name:
                raise HookError(f"after_tool hook {_name(hook)} changed the tool name; only text and is_error can change")
            step.output = new.text
        result = new
    return result

"""Turn a typed Python function into a tool Claude can call.

    class OrderQuery(BaseModel):
        order_id: str = Field(description="Order number, e.g. A-1001")

    @tool
    def lookup_order(query: OrderQuery) -> str:
        '''Look up the status of a customer's order.'''
        ...

The function name, docstring and input model are what Claude sees.

A tool that needs the conversation so far, e.g. to pass it to another agent, can take it as a
second argument: `def escalate(request: Escalation, history: History) -> str`.
"""

from __future__ import annotations

import inspect
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, get_type_hints

from pydantic import BaseModel, ValidationError

from .history import History

log = logging.getLogger(__name__)


class ToolError(Exception):
    """Raise inside a tool to tell Claude what went wrong, e.g. ToolError("No such order")."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    function: Callable[..., Any]
    takes_history: bool = False
    # Set by the framework, not by tools you write: the calling agent's turn ends when this tool
    # works, with its result as the reply (handing a conversation over or back).
    ends_turn: bool = False
    handoff: bool = False  # it hands the conversation to another agent (see framework/specialists.py)

    def definition(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_model.model_json_schema(),
        }

    def run(self, raw_input: object, history: History) -> tuple[str, bool]:
        """Validate the input and run the function. Returns (result text, is_error)."""
        try:
            args = self.input_model.model_validate(raw_input)
        except ValidationError as e:
            return f"Invalid input: {e}", True
        try:
            result = self.function(args, history) if self.takes_history else self.function(args)
            if isinstance(result, BaseModel):
                return result.model_dump_json(), False
            return (result if isinstance(result, str) else json.dumps(result, default=str)), False
        except ToolError as e:
            return str(e), True
        except Exception:
            # Log the details, but keep internals out of the conversation.
            log.exception("Tool %s failed", self.name)
            return "The tool failed unexpectedly.", True


def tool(function: Callable[..., Any]) -> Tool:
    name = function.__name__
    params = list(inspect.signature(function).parameters)
    hints = get_type_hints(function)
    types = [hints.get(p) for p in params]
    model = types[0] if types else None
    if not (inspect.isclass(model) and issubclass(model, BaseModel)) or types[1:] not in ([], [History]):
        raise TypeError(f"Tool {name} must take one argument typed as a pydantic model, then optionally a History")
    description = inspect.getdoc(function)
    if not description:
        raise TypeError(f"Tool {name} needs a docstring: it tells Claude when to use the tool")
    return Tool(name, description, model, function, takes_history=len(params) == 2)

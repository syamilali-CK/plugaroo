"""Tools the helper agent can use. See framework/tools.py for how to write one.

The agents it can call come from registry.py, not from here.
"""

from typing import Literal

from pydantic import BaseModel, Field

from connectors.notes import read_note
from framework import Tool, ToolError, tool


class NoteQuery(BaseModel):
    topic: Literal["framework", "agents", "tools"] = Field(description="Which note to read")


@tool
def lookup_note(query: NoteQuery) -> str:
    """Read a note about this project. Answer only from what it says."""
    text = read_note(query.topic)
    if text is None:
        raise ToolError(f"No note about {query.topic}.")
    return text


TOOLS: list[Tool] = [lookup_note]

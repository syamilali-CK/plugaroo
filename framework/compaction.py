"""Keeping long conversations small: our own compaction, using only normal Claude calls.

When a request reaches the agent's `compact_at` tokens, the next turn starts by asking Claude to
summarise the conversation (instructions in compaction.md). The agent then carries on from that
summary alone. Nothing older is sent again, so Claude's saved reasoning stays valid.

Nothing is lost: the replaced messages move to History.archive, saved with the chat. The
customer and the team still see the whole conversation (History.full_transcript), and the agent
can look up exact details in it with the search_earlier_chat tool.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

from .history import History, is_note
from .tools import Tool

GUIDE = Path(__file__).with_name("compaction.md")

SUMMARY_HEADER = (
    "[Summary of the earlier part of this conversation. The full messages are saved: use "
    "search_earlier_chat to look up exact details that aren't here.]\n\n"
)


def render(messages: list[dict]) -> str:
    """The conversation as plain text for the summariser, tool calls and results included,
    since they hold details like ticket numbers. Thinking is left out."""
    return "\n".join(entry for entry in map(_render_message, messages) if entry)


def _render_message(message: dict) -> str:
    content = message["content"]
    blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
    speaker = "Note to the assistant" if is_note(message) else "Customer" if message["role"] == "user" else "Assistant"
    parts = []
    for block in blocks:
        if block["type"] == "text" and block["text"].strip():
            parts.append(f"{speaker}: {block['text']}")
        elif block["type"] == "file":
            parts.append(f"(Customer sent a file: {block['name']}, {block['kind']})")
        elif block["type"] == "tool_use":
            parts.append(f"(Assistant used {block['name']}: {json.dumps(block['input'], ensure_ascii=False)})")
        elif block["type"] == "tool_result":
            result = block["content"] if isinstance(block["content"], str) else json.dumps(block["content"])
            parts.append(f"(Result: {result})")
    return "\n".join(parts)


# --- Looking up earlier details ------------------------------------------------------------------

class SearchQuery(BaseModel):
    query: str = Field(description="Words or an exact phrase to look for, e.g. 'order number' or 'email'")


MAX_RESULTS = 4  # messages, each with the reply that followed it
MAX_CHARS = 1500  # per message
COMMON = set("a an and are as at be but by can did do for from had has have he her his how i in is it its "
             "me my of on or our she so that the their them they this to was we were what when where which "
             "who why will with you your".split())


def search(history: History, query: str) -> str:
    """Whole messages from the archive that match the query: an exact phrase first, then the most
    matching words. A matching customer message comes with the reply that followed it."""
    if not history.archive:
        return "Nothing earlier: the whole conversation is already in front of you."
    entries = [(n, _render_message(m)) for n, m in enumerate(history.archive, 1)]
    entries = [(n, e) for n, e in entries if e]
    phrase = " ".join(query.lower().split())
    words = {w for w in re.findall(r"\w+", phrase) if w not in COMMON and len(w) > 1}
    if not words:  # only common words like "the": they'd match everything
        return f"Nothing about {query!r} in the earlier part of the conversation. Use more specific words."

    def score(entry: str) -> int:
        lower = entry.lower()
        return (100 if phrase in lower else 0) + sum(w in lower for w in words)

    hits = sorted((i for i, (_, e) in enumerate(entries) if score(e)), key=lambda i: -score(entries[i][1]))
    shown: list[int] = []
    for i in hits[:MAX_RESULTS]:
        follow = [i + 1] if entries[i][1].startswith("Customer:") and i + 1 < len(entries) else []
        shown += [j for j in [i, *follow] if j not in shown]
    if not shown:
        return f"Nothing about {query!r} in the earlier part of the conversation."
    return "\n\n".join(f"Message {entries[j][0]}:\n{entries[j][1][:MAX_CHARS]}" for j in sorted(shown))


def search_tool() -> Tool:
    def search_earlier_chat(q: SearchQuery, history: History) -> str:
        return search(history, q.query)

    return Tool(
        "search_earlier_chat",
        "Search the earlier part of this conversation, which was replaced by a summary, for exact "
        "details such as an order number, an email address or what was said about something.",
        SearchQuery, search_earlier_chat, takes_history=True,
    )

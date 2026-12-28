"""Tools from an MCP server (Model Context Protocol), e.g. a knowledge base, a ticket system or docs.

Opt-in per agent, in its tools.py:

    from plugaroo.mcp import MCPServer, mcp_tools

    KNOWLEDGE = MCPServer("knowledge", command="python", args=["connectors/knowledge_server.py"])
    # or a remote server:  MCPServer("knowledge", url="https://kb.example.com/mcp",
    #                                headers={"Authorization": f"Bearer {os.environ['KB_TOKEN']}"})
    # headers can also be a function, called before every HTTP request: for tokens that expire,
    # e.g. headers=lambda: {"Authorization": f"Bearer {fresh_token()}"}

    TOOLS = [lookup_order, *mcp_tools(KNOWLEDGE, include=["search_articles", "get_article"])]

- The server's tools become ordinary tools of that agent: same tracing, parallel calls and error
  handling as @tool functions. Its descriptions and input schemas are what Claude sees.
- One connection per server per process, opened when tools.py is imported (startup fails loudly
  if the server can't be reached or `include` names a tool it doesn't have), reopened on the next
  call if it drops. A call is never retried (a retry could do something twice).
- Results are text: text blocks, text resources and links are kept; images and audio are
  replaced by a short note; long results are cut at `max_chars`.
- Needs the optional package: pip install 'plugaroo[mcp]'
"""

from __future__ import annotations

import asyncio
import atexit
import json
import logging
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict

from .history import History
from .tools import Tool

log = logging.getLogger(__name__)

NAME = re.compile(r"[^a-zA-Z0-9_-]")  # characters model APIs don't accept in tool names


class MCPConnectionError(RuntimeError):
    """The MCP server can't be reached or started."""


@dataclass(frozen=True)
class MCPServer:
    """How to reach one MCP server: a command to start (stdio) or a URL (Streamable HTTP)."""

    name: str  # unique in the process; used in logs and error messages
    command: str | None = None
    args: tuple[str, ...] | list[str] = ()
    env: dict[str, str] | None = field(default=None, hash=False)  # extra environment for the command
    cwd: str | None = None
    url: str | None = None
    # e.g. Authorization. A function returning the headers is called before every request (tokens
    # that expire); if it raises, that request fails and the model is told the service is unavailable.
    headers: dict[str, str] | Callable[[], dict[str, str]] | None = field(default=None, hash=False, repr=False)
    timeout: float = 30.0  # seconds to connect, and for each call

    def __post_init__(self):
        if bool(self.command) == bool(self.url):
            raise ValueError(f"MCP server {self.name!r}: give either command (stdio) or url (HTTP), not both")
        if self.url and not re.match(r"^https?://", self.url):
            raise ValueError(f"MCP server {self.name!r}: url must start with http:// or https://")


def _FreshHeaders(make: Callable[[], dict[str, str]]):
    """An httpx auth step that sets the headers from make() on every request."""
    import httpx2

    class FreshHeaders(httpx2.Auth):
        def auth_flow(self, request):
            request.headers.update(make())
            yield request

    return FreshHeaders()


class _AnyInput(BaseModel):
    """MCP tools bring their own JSON schema; the server checks the input."""
    model_config = ConfigDict(extra="allow")


# --- One event loop in a background thread runs every connection -------------------------------

class _Loop:
    _instance: _Loop | None = None
    _guard = threading.Lock()

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, name="mcp", daemon=True).start()

    @classmethod
    def get(cls) -> asyncio.AbstractEventLoop:
        with cls._guard:
            if cls._instance is None:
                cls._instance = _Loop()
            return cls._instance.loop

    @staticmethod
    def run(coro, timeout: float):
        return asyncio.run_coroutine_threadsafe(coro, _Loop.get()).result(timeout)


class _Connection:
    """A live session with one server, held open by a task on the background loop."""

    def __init__(self, server: MCPServer):
        self.server = server
        self.client = None
        self.stop: asyncio.Event | None = None
        self.lock = threading.Lock()

    def _target(self):
        if self.server.url:
            from mcp.client.streamable_http import streamable_http_client
            from mcp.shared._httpx_utils import create_mcp_http_client
            headers = self.server.headers
            if not headers:
                return self.server.url
            if callable(headers):
                return streamable_http_client(self.server.url, http_client=create_mcp_http_client(auth=_FreshHeaders(headers)))
            return streamable_http_client(self.server.url, http_client=create_mcp_http_client(headers=headers))
        from mcp.client.stdio import StdioServerParameters
        return StdioServerParameters(command=self.server.command, args=list(self.server.args),
                                     env=self.server.env, cwd=self.server.cwd)

    async def _hold(self, ready: asyncio.Future) -> None:
        from mcp import Client
        stop = self.stop = asyncio.Event()  # this session's own: a newer session gets its own
        held = None
        try:
            async with Client(self._target(), read_timeout_seconds=self.server.timeout) as client:
                held = self.client = client
                ready.set_result(None)
                await stop.wait()
        except BaseException as e:  # noqa: BLE001 - reported to the caller waiting on ready, or logged
            if not ready.done():
                ready.set_exception(e)
            else:
                log.warning("MCP server %s disconnected: %s", self.server.name, e)
        finally:
            if held is not None and self.client is held:  # not a newer session opened meanwhile
                self.client = None

    def open(self):
        """The live client, connecting first if needed."""
        with self.lock:
            if self.client is not None:
                return self.client

            async def start():
                ready = asyncio.get_running_loop().create_future()
                asyncio.ensure_future(self._hold(ready))
                await asyncio.wait_for(ready, self.server.timeout)

            try:
                _Loop.run(start(), self.server.timeout + 5)
            except ImportError:
                raise
            except BaseException as e:  # noqa: BLE001
                raise MCPConnectionError(f"Can't connect to MCP server {self.server.name!r}: "
                                         f"{type(e).__name__}: {e}") from None
            return self.client

    def close(self) -> None:
        """Stop this session. Forgotten at once, so the next call opens a fresh one even while this
        one is still shutting down (a stdio server can take a while to exit)."""
        with self.lock:
            stop, self.client, self.stop = self.stop, None, None
        if stop is not None:
            _Loop.get().call_soon_threadsafe(stop.set)

    def list_tools(self) -> list:
        client = self.open()

        async def all_pages():
            tools, cursor = [], None
            while True:
                page = await client.list_tools(cursor=cursor)
                tools += page.tools
                cursor = page.next_cursor
                if not cursor:
                    return tools

        return _Loop.run(all_pages(), self.server.timeout + 5)

    def call(self, name: str, arguments: dict):
        client = self.open()
        try:
            return _Loop.run(client.call_tool(name, arguments, read_timeout_seconds=self.server.timeout),
                             self.server.timeout + 5)
        except Exception:
            self.close()  # the next call starts a fresh connection; this one is not retried
            raise


_connections: dict[str, _Connection] = {}
_connections_guard = threading.Lock()


def _connection(server: MCPServer) -> _Connection:
    with _connections_guard:
        found = _connections.get(server.name)
        if found is None:
            found = _connections[server.name] = _Connection(server)
        elif found.server != server or found.server.env != server.env or found.server.headers != server.headers:
            raise ValueError(f"Two different MCP servers are named {server.name!r}: give each its own name")
        return found


@atexit.register
def close_all() -> None:
    """Close every connection (stops stdio servers). Runs at exit."""
    with _connections_guard:
        connections = list(_connections.values())
        _connections.clear()
    for c in connections:
        c.close()


# --- Results ------------------------------------------------------------------------------------

def result_text(result, max_chars: int) -> str:
    """An MCP tool result as text for the model."""
    parts = []
    for block in result.content or []:
        kind = getattr(block, "type", "")
        if kind == "text":
            parts.append(block.text)
        elif kind == "resource":
            res = block.resource
            text = getattr(res, "text", None)
            parts.append(f"[{res.uri}]\n{text}" if text is not None else f"[binary resource {res.uri} not shown]")
        elif kind == "resource_link":
            parts.append(f"[link: {getattr(block, 'name', '')} {block.uri}]")
        else:
            parts.append(f"[{kind or 'content'} not shown: {getattr(block, 'mime_type', '') or 'unknown type'}]")
    if not parts and result.structured_content is not None:
        parts.append(json.dumps(result.structured_content, ensure_ascii=False, default=str))
    text = "\n\n".join(p for p in parts if p) or ("The tool failed." if result.is_error else "(empty result)")
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n…(cut: {len(text) - max_chars} more characters)"
    return text


@dataclass(frozen=True)
class MCPTool(Tool):
    """A tool that runs on an MCP server. Made by mcp_tools(), not by hand."""

    server: MCPServer | None = None
    remote_name: str = ""
    schema: dict = field(default_factory=dict, hash=False)
    max_chars: int = 20_000

    def definition(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.schema}

    def run(self, raw_input: object, history: History) -> tuple[str, bool]:
        if not isinstance(raw_input, dict):
            return "Invalid input: expected an object", True
        try:
            result = _connection(self.server).call(self.remote_name, raw_input)
        except MCPConnectionError:
            log.exception("MCP tool %s: can't connect", self.name)
            return f"The {self.server.name} service is unavailable right now.", True
        except Exception as e:
            from mcp.shared.exceptions import MCPError
            # MCP errors (unknown tool, bad input) are short and meant for the caller; others stay in the log.
            log.warning("MCP tool %s failed: %s: %s", self.name, type(e).__name__, e)
            message = str(e) if isinstance(e, MCPError) else "The tool failed unexpectedly."
            return message[:500], True
        return result_text(result, self.max_chars), bool(result.is_error)


def mcp_tools(server: MCPServer, *, include: list[str] | None = None, exclude: list[str] = (),
              prefix: str = "", max_chars: int = 20_000) -> list[Tool]:
    """The server's tools as tools for an agent.

    include: only these (by the server's names); startup fails if one doesn't exist.
    exclude: all but these. prefix: added to each name, to avoid clashes (e.g. "kb_").
    max_chars: longest result passed to the model."""
    try:
        listed = _connection(server).list_tools()
    except ImportError:
        raise ImportError("MCP tools need the mcp package: pip install 'plugaroo[mcp]'") from None
    by_name = {t.name: t for t in listed}
    if include is not None:
        missing = sorted(set(include) - by_name.keys())
        if missing:
            raise ValueError(f"MCP server {server.name!r} has no tool {missing}. It has: {', '.join(sorted(by_name))}")
    tools = []
    for remote in listed:
        if (include is not None and remote.name not in include) or remote.name in exclude:
            continue
        name = NAME.sub("_", prefix + remote.name)[:64]
        description = remote.description or remote.title or f"{remote.name} (from {server.name})"
        schema = remote.input_schema or {"type": "object", "properties": {}}

        def function(args, _remote=remote.name):  # for code that inspects a tool's function
            raise RuntimeError(f"{_remote} runs on the MCP server {server.name!r}")

        function.__module__ = __name__
        tools.append(MCPTool(name, description, _AnyInput, function, server=server, remote_name=remote.name,
                             schema=schema, max_chars=max_chars))
    return tools

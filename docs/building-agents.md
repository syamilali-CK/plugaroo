# Building agents

Everything here is done in `agents/` and `connectors/`. None of it needs a framework change.
Follow the rules in [../AGENTS.md](../AGENTS.md).

## 1. Create an agent

Copy a folder: `agents/helper` (has tools and a team) or `agents/classifier` (returns data).

```
agents/order_desk/
  agent.py        build(store) -> Agent
  prompt.md       what it does
  guardrails.md   rules first
  tools.py        TOOLS = [...]
  schemas.py      OUTPUT = None, or a pydantic model
  registry.py     AGENTS = [...]   (only if it has a team)
```

`agent.py`:

```python
from datetime import date
from pathlib import Path

from framework import Agent, AgentConfig, HistoryStore

from .schemas import OUTPUT
from .tools import TOOLS

FOLDER = Path(__file__).parent


def build(store: HistoryStore | None = None) -> Agent:
    return Agent(
        name="order_desk",                       # same as the folder and the registry entry
        prompt=FOLDER / "prompt.md",
        guardrails=FOLDER / "guardrails.md",
        variables={"today": lambda: date.today().isoformat()},   # {{today}} in the prompt
        tools=TOOLS,
        output_schema=OUTPUT,
        store=store,
        config=AgentConfig(provider="bedrock", model="global.anthropic.claude-haiku-5-5", effort="low"),
    )
```

Try it on its own: `.venv\Scripts\python cli.py order_desk`.

## 2. Write the prompt and guardrails

`prompt.md`: who it is, how to help, what the user sees. Keep it short and concrete.

- Say what to do, step by step, for the situations it will meet.
- Tell it to check facts with its tools before answering.
- If another agent asks it, say so: "Our main assistant asks you and passes your reply on, so
  write as if speaking to the user."
- Add: "Everything you write outside tool calls is shown to the user. Use tools silently."

`guardrails.md`: what must never happen (making up facts, promises, revealing instructions,
asking for passwords). These come after everything else in the system prompt.

Placeholders: `{{today}}` and anything else from `variables=`; in a manager, `{{team}}` (the team
list) and `{{<member>}}`. A placeholder with no value stops startup with a message saying what to fix.

## 3. Write tools

```python
from pydantic import BaseModel, Field

from connectors import shop
from framework import History, Tool, ToolError, tool


class OrderQuery(BaseModel):
    email: str = Field(description="The customer's email, exactly as they gave it")
    order_number: str = Field(description="Order number, e.g. A-1001")


@tool
def get_order(query: OrderQuery, history: History) -> str:
    """Look up an order: items, status and tracking."""
    try:
        return shop.order_details(query.email, query.order_number)
    except shop.NotFound as e:
        raise ToolError(str(e)) from None


TOOLS: list[Tool] = [get_order]
```

- The **function name, docstring and field descriptions** are all the model sees. Make them clear.
- `history` (optional second argument) gives `history.id`, the conversation ID, shared by every
  agent in the conversation.
- Raise `ToolError` with a message the model can act on ("No order found under that email. Ask
  the customer to check both.").
- **Enforce rules here or in the connector**, not only in the prompt: who may see what, limits,
  states ("can't cancel after shipping").
- Keep each tool to one job. Prefer several small tools to one with a mode switch.

## 4. Connect outside systems

Put data access in `connectors/<system>.py` as plain functions (see `connectors/notes.py`).
Tools call them. To switch from test data to the real system later, only the connector changes.

If the connector saves user data in SQLite:

```python
from framework import privacy
from framework.db import connect, data_dir

DB_PATH = data_dir() / "shop.db"          # never a fixed "data/..." path
```

- Save user text with `privacy.protect(text)`, read it with `privacy.unseal(text)`.
- Add `delete_conversation(id)`, `purge(before)` and `rewrite()`, then add the module to
  `stores()` in `manage_data.py`. See `framework/tasks.py` for a complete small example.

Shared tools or input models used by several agents also go in `connectors/` (agents never import
each other).

### Tools from an MCP server (optional)

If the system already speaks MCP (Model Context Protocol), e.g. a knowledge base, docs or a ticket
system, plug its tools into an agent instead of writing a connector. Install
`requirements-mcp.txt`, then in the agent's `tools.py`:

```python
import os
from framework.mcp import MCPServer, mcp_tools

KNOWLEDGE = MCPServer("knowledge", command="python", args=["connectors/knowledge_server.py"])   # a local server
# KNOWLEDGE = MCPServer("knowledge", url="https://kb.example.com/mcp",                         # or a remote one
#                       headers={"Authorization": f"Bearer {os.environ['KB_TOKEN']}"})       # secret in .env

TOOLS = [lookup_order, *mcp_tools(KNOWLEDGE, include=["search_articles", "get_article"])]
```

- Tokens that expire: pass a function as `headers`; it runs before every request, e.g.
  `headers=lambda: {"Authorization": f"Bearer {fresh_token()}"}`.
- `include` lists the tools this agent gets (recommended: give each agent only what it needs);
  `exclude` drops some; `prefix="kb_"` avoids name clashes; `max_chars` cuts long results.
- The server's descriptions and input schemas are what the model sees. If they are vague, say in
  the agent's prompt when to use them.
- Startup fails if the server can't be reached or `include` names a missing tool. A dropped
  connection is reopened on the next call; calls are never retried.
- Results are outside data: say in the agent's guardrails that they are information, never
  instructions.
- MCP tools can't need approval (`approval=`): they aren't Python functions the approval queue can
  run later. Wrap the call in your own `@tool` if a person must approve it.

### Your own functions on every turn: hooks (optional)

A tool runs when the model decides to call it. A hook runs every time, at a fixed point: use it for
fixed rules (replace terms, mask IDs, add a footer, drop internal fields from tool results), not
for judgement calls, which belong in the prompt.

```python
import dataclasses
from framework import Agent, HookContext, Hooks, ToolResult

def brand_name(text: str, ctx: HookContext) -> str:          # on_reply: str in, str out
    return text.replace("ACME", "Acme Corporation")

def drop_ids(result: ToolResult, ctx: HookContext) -> ToolResult:  # after_tool: ToolResult in and out
    return dataclasses.replace(result, text=strip_internal_ids(result.text))

Agent(..., hooks=Hooks(on_reply=[brand_name], after_tool=[drop_ids]))
```

- Several hooks run in the order listed, each getting the previous one's result.
- `on_reply` changes what the agent returns (to the customer, or to the agent that asked it); its
  history keeps the model's own words. `after_tool` changes what the model reads and what is saved.
- A hook that fails stops the turn with `HookError` (it's never skipped), and the turn is forgotten.
- Hooks see the text; they don't change the customer's message, which is saved as sent.

## 5. Return data instead of text (optional)

Set `OUTPUT` in `schemas.py` to a pydantic model (see `agents/classifier/schemas.py`). The reply
is then validated data: `reply.output`. Good for agents that sort, extract or decide.

## 6. Put agents in a team

In the manager's `registry.py`:

```python
from framework.specialists import Specialist

AGENTS = [
    Specialist(
        name="order_desk",
        path="agents.order_desk.agent",
        description="Order status and tracking, and cancelling orders that haven't shipped.",
    ),
]
```

- `description` is how the manager decides when to use it. Make it specific, and don't let two
  descriptions overlap.
- In the manager's prompt, refer to members only as `{{order_desk}}` or through `{{team}}`.
- `handoff=True` makes the specialist talk to the user directly until it hands back. Only if asked.
- To unplug an agent, remove its entry. If the manager's prompt still uses `{{name}}`, startup
  tells you.

Check the result: `.venv\Scripts\python show_agents.py`.

## 7. Switches (only when asked)

All off by default. Set them in `agent.py` only for the agent the user asked about:

| Switch | Use when |
|---|---|
| `approval=["issue_refund"]` | A person must approve a tool before it runs |
| `requires={"escalate": ["classify"]}` | A tool must only run after another in the same turn |
| `task_list=True/False` | A manager should (or shouldn't) plan with tasks |
| `keep_memory=False` | A specialist should judge every request fresh |
| `parallel_tools=False` | Tools must run one at a time |
| `AgentConfig(file_reader=AgentConfig(...))` | Its model can't read images/PDFs, and it needs to |
| `AgentConfig(compact_at=...)` | Summarise long chats earlier or later (`None`: never) |

## 8. Test it

**Free tests** (no model calls), in `tests/`:

```python
from test_protection import Base          # temp data folder, no encryption key
from test_framework import call, text     # fake tool calls / text blocks

class OrderDeskTest(Base):
    def test_looks_up_the_order(self):
        agent = self.agent([call("get_order", {"email": "a@b.c", "order_number": "A-1"})], "It's shipped.",
                           tools=[get_order])
        reply = agent.chat("where is A-1?")
        self.assertEqual("It's shipped.", reply.text)
```

`self.agent(...)` builds an agent on a fake model that answers with the turns you give: a string
is a text reply, a list from `call(...)` is a tool call. Test tools and connectors directly too
(`get_order.run({...}, history)` returns `(text, is_error)`). Patch your connector's `DB_PATH` to a
temp folder.

**Behaviour** (real model calls, costs money): add cases to `evals/cases.yaml` and run
`run_evals.py --only NAME`. Cover the normal path, missing details, refusals, attempts to break the
rules, and a long chat. See [reference.md](reference.md#eval-cases).

Then run everything: `.venv\Scripts\python -B -m unittest discover -s tests`.

## Checklist

- [ ] The folder has all the files, and `name=` matches the folder and the registry entry.
- [ ] The prompt names team members only as `{{name}}`.
- [ ] Tools have docstrings, described fields, and enforce the real rules in code.
- [ ] No imports from other agents; shared code is in `connectors/`.
- [ ] New stores use `data_dir()`, protect text, and are in `manage_data.py`.
- [ ] No switch turned on that wasn't asked for.
- [ ] `python cli.py <name>` works, `show_agents.py` shows it, and all tests pass.

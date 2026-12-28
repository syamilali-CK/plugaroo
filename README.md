# Plugaroo 🦘

*Hop in an agent.*

A plug-and-play framework for building teams of AI agents. Each agent is a folder: an editable
prompt, typed tools and its switches. A manager agent plugs its team in through a registry, and
memory, tracing, evals, approvals and data protection are built in. Runs on one server with
SQLite; no web server needed. Works with Claude (Bedrock or Anthropic's API), OpenAI, Gemini and
DeepSeek.

**Documentation:** start with [AGENTS.md](AGENTS.md) (the rules), then [docs/](docs/README.md):
how it works, building agents, changing the framework, and a full reference.

## Install

```powershell
pip install "plugaroo @ git+https://github.com/syamilali-CK/plugaroo"
pip install "plugaroo[mcp,otel] @ git+https://github.com/syamilali-CK/plugaroo"   # with MCP tools and OpenTelemetry
```

## Try the example

```powershell
git clone https://github.com/syamilali-CK/plugaroo
cd plugaroo
python -m venv .venv
.venv\Scripts\pip install -e ".[mcp,otel]"
cd examples\support-team
copy ..\..\.env.example .env           # region, model, effort, keys
..\..\.venv\Scripts\plugaroo chat           # chat with the main agent
..\..\.venv\Scripts\plugaroo chat helper    # any agent on its own
```

Run `plugaroo` in your project folder (the one with `agents/`, `.env` and `data/`); `plugaroo`
alone lists its commands: `chat`, `agents`, `trace`, `tasks`, `approvals`, `data`, `evals`, `judge`.

Tests (no model calls, no keys needed): `.venv\Scripts\python -m unittest discover -s tests`

## Layout

```
plugaroo/                 the library (and plugaroo/commands/: the plugaroo command)
examples/support-team/    an example project: agents/, connectors/, evals/
tests/                    the framework's tests
docs/                     how it works, building agents, reference
```

Your own project looks like the example: `agents/`, optional `connectors/` and `evals/`, a `.env`,
and `data/` (created when it runs). Your own app (a web server, a worker) calls
`dotenv.load_dotenv()` itself: the library never reads `.env` on its own.

Credentials, for the providers your agents use:
- **Bedrock (Claude):** the normal AWS login (`~/.aws`, `AWS_PROFILE`, SSO, IAM role), or a
  Bedrock API key in `AWS_BEARER_TOKEN_BEDROCK`. The model must be enabled in your account.
- **Claude (Anthropic API):** `ANTHROPIC_API_KEY`, or sign in once with `ant auth login`.
- **OpenAI:** `OPENAI_API_KEY` (`OPENAI_BASE_URL` for Azure OpenAI, Ollama or another compatible server).
- **Gemini:** `GEMINI_API_KEY` (from Google AI Studio).
- **DeepSeek:** `DEEPSEEK_API_KEY`.

Each provider has a default model (see `DEFAULT_MODELS` in `plugaroo/config.py`); set `model=` to choose.

The example team in `examples/support-team/agents/` (main → helper → classifier) shows every part.

## An agent is a folder

```
agents/<name>/
  agent.py        build(store): the Agent, its model and its switches
  prompt.md       what it does ({{today}}, {{team}}, {{<member>}} placeholders)
  guardrails.md   rules that come before everything else
  tools.py        TOOLS: its own tools
  schemas.py      OUTPUT: None for a text reply, or a pydantic model for data back
  registry.py     AGENTS: its team (only if it has one)
```

To add an agent, copy a folder. To plug it into another agent, add a `Specialist` to that
agent's `registry.py`; it becomes one tool with the same name. Remove the entry to unplug it.
A prompt names team members only as `{{name}}`, so unplugging one makes startup fail with a clear
message instead of leaving a prompt pointing at nothing.

Settings in `agent.py`, all optional and off unless you set them:

| Setting | What it does |
|---|---|
| `config=AgentConfig(provider=, model=, effort=)` | Model per agent: `"bedrock"`, `"claude"`, `"openai"`, `"gemini"` or `"deepseek"` |
| `config=AgentConfig(file_reader=AgentConfig(...))` | A model that reads images/PDFs for an agent whose model can't |
| `task_list=True/False` | Plans work as tasks (default: on if it has a team) |
| `requires={"tool": ["other_tool"]}` | A tool is refused until another ran first in the same turn |
| `approval=["tool"]` | A tool waits for a person to approve it (`plugaroo approvals`) |
| `keep_memory=False` | Starts fresh every time it's asked |
| `parallel_tools=False` | Runs its tools one at a time |
| `max_steps=` | Most model calls in one turn |

In a registry: `Specialist(..., handoff=True)` lets that agent talk to the user directly until it
calls `hand_back`.

## Tools

```python
class OrderQuery(BaseModel):
    order_id: str = Field(description="Order number, e.g. A-1001")

@tool
def lookup_order(query: OrderQuery) -> str:
    """Look up an order's status."""
    ...
```

The function name, docstring and input model are what the model sees. Raise `ToolError("...")`
to tell the model what went wrong. Add `history: History` as a second argument to get the
conversation (e.g. `history.id`). Put calls to outside systems in `connectors/`, so tools don't
change when the system behind them does. Enforce real rules (limits, permissions) in the tool or
connector, not only in the prompt.

## Files

`agent.chat("look", files=[File.from_path("photo.jpg")])`, or `/attach PATH` in the chat. Images,
PDFs and text files. Each agent gets the file itself if its model reads that kind, otherwise a text
version (made once, kept in `data/files.db`). Specialists get the user's files too.

## Memory and long chats

Chats are saved in `data/history.db` (`plugaroo chat --list`, `--resume ID`). Specialists remember their
part of each conversation. Long chats are summarised at `AGENT_COMPACT_AT` tokens; the full chat
stays saved and agents can search it with `search_earlier_chat`.

## Tools from MCP servers

An agent can use the tools of any MCP server (a knowledge base, docs, a ticket system) next to
its own: `TOOLS = [..., *mcp_tools(MCPServer("kb", url=...), include=[...])]` in its `tools.py`.
Optional (`pip install "plugaroo[mcp]"`); see
[building agents](docs/building-agents.md#tools-from-an-mcp-server-optional).

## Hooks: your own functions on every turn

`Agent(..., hooks=Hooks(on_reply=[...], after_tool=[...]))` runs your Python functions on every
final reply and every tool result: replace terms, mask data, clean MCP results. Same type in and
out, so they chain. Off by default; see
[building agents](docs/building-agents.md#your-own-functions-on-every-turn-hooks-optional).

## In a web app (async)

In async code (FastAPI, aiohttp, a bot framework) use `await agent.achat(...)`, never `agent.chat()`:
`chat()` would freeze the whole server until the model answers. `achat()` runs the same turn in a
worker thread, so other requests carry on. Build one agent per conversation, per request:

```python
from dotenv import load_dotenv
from fastapi import FastAPI
from plugaroo import HistoryStore
from agents.main.agent import build

load_dotenv()  # the library never reads .env itself
app, store = FastAPI(), HistoryStore("data/history.db")

@app.post("/chat/{conversation_id}")
async def chat(conversation_id: str, message: str):
    agent = build(store)
    if store.revision(conversation_id, agent.name) is not None:  # a saved chat
        agent.resume(conversation_id)
    else:
        agent.reset(conversation_id)
    reply = await agent.achat(message)
    return {"reply": reply.text}
```

One server handles a few hundred conversations at once this way. Add auth, HTTPS and rate limits
before it faces the internet.

## Where data is kept: SQLite, Postgres or DynamoDB

By default everything is saved in SQLite files in `data/`: nothing to install, right for a laptop
or one server. To run several servers (more traffic, or no downtime when one fails), on a host
that wipes its disk on restart, or on AWS Lambda, set one line in `.env`:

| `AGENT_DATABASE_URL` | Database |
|---|---|
| (not set) | SQLite files in `data/` |
| `postgresql://user:password@host:5432/dbname` | Postgres: RDS, Aurora, Cloud SQL, Supabase... (`pip install "plugaroo[postgres]"`) |
| `dynamodb://ap-southeast-1/mybot` | DynamoDB: tables `mybot_conversations`, `mybot_tasks`... (AWS credentials as usual) |

Nothing else changes: agents, tools and commands work the same, tables are created on first use,
and two servers never answer the same chat at once (they take turns through the database).
Encryption, masking and `plugaroo data` work on all three. On DynamoDB, values over its 400 KB
item limit (long chats, PDFs) are split into pieces automatically. The IAM role needs
`dynamodb:CreateTable` once (or create the tables yourself), then read and write on `mybot_*`.

Another database: write one class with eight operations (`plugaroo/storage/`), nothing else.

## Seeing what happened

- `plugaroo trace`: every agent, model call and tool call per message, with tokens and time.
- `plugaroo tasks`: task lists. `plugaroo agents`: the team as text, SVG and a draw.io file.
- Set `OTEL_EXPORTER_OTLP_ENDPOINT` to send traces to Langfuse or any OpenTelemetry backend
  (`pip install "plugaroo[otel]"`).

## Evals

```powershell
plugaroo evals                 # every case in evals/cases.yaml
plugaroo evals --only "poem"   # some cases
plugaroo judge grade         # grade chats yourself, then: plugaroo judge report
```

- `evals/cases.yaml`: scripted chats or an AI-played user, with checks (by code), rules (judged)
  and metrics.
- `evals/metrics.yaml`: your own grades.
- `evals/settings.yaml`: the agent, the judge model and the user model.

Each run gets its own data folder in `evals/results/`, and is compared with the previous run.

## Data protection

- Full card numbers are masked before anything is saved.
- With `AGENT_DATA_KEY` set (`plugaroo data new-key`), everything saved is encrypted.
- `plugaroo data delete ID` removes one conversation everywhere; `purge` removes old data
  (`AGENT_RETENTION_DAYS`).
- A connector that saves user data adds itself to `stores()` in `plugaroo/commands/data.py`.

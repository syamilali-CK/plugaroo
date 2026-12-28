# Agent framework

A small framework for building teams of AI agents: editable prompts, typed tools, agents that
plug into each other through a registry, and memory, tracing, evals and data protection built in.
Runs on one server with SQLite; no web server needed.

**Documentation:** start with [AGENTS.md](AGENTS.md) (the rules), then [docs/](docs/README.md):
how it works, building agents, changing the framework, and a full reference.

## Run

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env                     # region, model, effort, keys
.venv\Scripts\python cli.py                # chat with the main agent
.venv\Scripts\python cli.py helper         # any agent on its own
.venv\Scripts\python -m unittest discover -s tests   # no model calls, no keys needed
```

Credentials, for the providers your agents use:
- **Bedrock (Claude):** the normal AWS login (`~/.aws`, `AWS_PROFILE`, SSO, IAM role), or a
  Bedrock API key in `AWS_BEARER_TOKEN_BEDROCK`. The model must be enabled in your account.
- **Claude (Anthropic API):** `ANTHROPIC_API_KEY`, or sign in once with `ant auth login`.
- **OpenAI:** `OPENAI_API_KEY` (`OPENAI_BASE_URL` for Azure OpenAI, Ollama or another compatible server).
- **Gemini:** `GEMINI_API_KEY` (from Google AI Studio).
- **DeepSeek:** `DEEPSEEK_API_KEY`.

Each provider has a default model (see `DEFAULT_MODELS` in `framework/config.py`); set `model=` to choose.

The example team in `agents/` (main → helper → classifier) shows every part. Replace it with yours.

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
| `approval=["tool"]` | A tool waits for a person to approve it (`manage_approvals.py`) |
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

Chats are saved in `data/history.db` (`cli.py --list`, `--resume ID`). Specialists remember their
part of each conversation. Long chats are summarised at `AGENT_COMPACT_AT` tokens; the full chat
stays saved and agents can search it with `search_earlier_chat`.

## Tools from MCP servers

An agent can use the tools of any MCP server (a knowledge base, docs, a ticket system) next to
its own: `TOOLS = [..., *mcp_tools(MCPServer("kb", url=...), include=[...])]` in its `tools.py`.
Optional (`pip install -r requirements-mcp.txt`); see
[building agents](docs/building-agents.md#tools-from-an-mcp-server-optional).

## Hooks: your own functions on every turn

`Agent(..., hooks=Hooks(on_reply=[...], after_tool=[...]))` runs your Python functions on every
final reply and every tool result: replace terms, mask data, clean MCP results. Same type in and
out, so they chain. Off by default; see
[building agents](docs/building-agents.md#your-own-functions-on-every-turn-hooks-optional).

## Seeing what happened

- `show_trace.py`: every agent, model call and tool call per message, with tokens and time.
- `show_tasks.py`: task lists. `show_agents.py`: the team as text, SVG and a draw.io file.
- Set `OTEL_EXPORTER_OTLP_ENDPOINT` to send traces to Langfuse or any OpenTelemetry backend
  (`pip install -r requirements-otel.txt`).

## Evals

```powershell
.venv\Scripts\python run_evals.py                 # every case in evals/cases.yaml
.venv\Scripts\python run_evals.py --only "poem"   # some cases
.venv\Scripts\python check_judge.py grade         # grade chats yourself, then: check_judge.py report
```

- `evals/cases.yaml`: scripted chats or an AI-played user, with checks (by code), rules (judged)
  and metrics.
- `evals/metrics.yaml`: your own grades.
- `evals/settings.yaml`: the agent, the judge model and the user model.

Each run gets its own data folder in `evals/results/`, and is compared with the previous run.

## Data protection

- Full card numbers are masked before anything is saved.
- With `AGENT_DATA_KEY` set (`manage_data.py new-key`), everything saved is encrypted.
- `manage_data.py delete ID` removes one conversation everywhere; `purge` removes old data
  (`AGENT_RETENTION_DAYS`).
- A connector that saves user data adds itself to `stores()` in `manage_data.py`.

## Layout

| Path | What |
|---|---|
| `framework/` | The framework: agent loop, providers, tools, specialists, memory, tracing, evals |
| `agents/` | Your agents (an example team to start from) |
| `connectors/` | Outside systems your tools use (an example) |
| `evals/` | Cases, metrics, judge settings |
| `tests/` | Framework tests, with a fake model |
| `data/` | Saved chats, traces, tasks, approvals, files (created on first use) |

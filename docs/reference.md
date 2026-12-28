# Reference

## Agent

```python
Agent(name, prompt, *, guardrails=None, variables=None, tools=(), team=(), task_list=None,
      requires=None, approval=(), parallel_tools=True, keep_memory=True, output_schema=None,
      store=None, config=None, client=None, max_steps=10, hooks=None)
```

| Argument | Meaning |
|---|---|
| `name` | The agent's name; matches its folder and registry entry |
| `prompt`, `guardrails` | Text or a `Path` to a `.md` file (re-read on reset) |
| `variables` | `{"today": lambda: ...}`: values for `{{placeholders}}`; a function is called each time |
| `tools` | Its own tools |
| `team` | `Specialist` list (its registry); each becomes a tool |
| `task_list` | `None`: on if it has a team. `True`/`False` to choose |
| `requires` | `{"tool": ["must_run_first", ...]}`, checked in code per turn |
| `approval` | Tools that wait for a person (`plugaroo approvals`) |
| `parallel_tools` | Run several tool calls at once |
| `keep_memory` | `False`: a specialist starts fresh every time it's asked |
| `output_schema` | Pydantic model: the reply is validated data in `reply.output` |
| `store` | `HistoryStore` to save conversations (`None`: not saved). A save that would overwrite a newer copy (another server process answered in the same chat meanwhile) raises `SaveConflict` and the turn is forgotten: ask the customer to send it again |
| `config` | `AgentConfig`; leave out to use `.env` |
| `client` | Replaces the provider's SDK client (tests) |
| `max_steps` | Most model calls in one turn |
| `hooks` | `Hooks(on_reply=[...], after_tool=[...])`: your own functions run every turn (off by default) |

Methods: `chat(text, on_text=None, files=())` → `AgentReply`; `await achat(...)`: the same for async
code (runs in a worker thread); `reset(conversation_id=None)`
starts a new conversation; `resume(id)` continues a saved one.

`AgentReply`: `text`, `output`, `stop_reason`, `model`, `input_tokens`, `output_tokens`, `trace_id`.

## Hooks (`plugaroo/hooks.py`)

| Hook | Contract | Runs on |
|---|---|---|
| `on_reply` | `(text: str, ctx: HookContext) -> str` | The final reply, before it's returned (and before `output_schema` is checked). History keeps the model's own words |
| `after_tool` | `(result: ToolResult, ctx: HookContext) -> ToolResult` | Every tool result (MCP tools and team members too) before the model reads it; what it returns is saved |

`HookContext`: `agent`, `conversation_id`. `ToolResult`: `name`, `input`, `text`, `is_error`
(change `text` and `is_error` only, e.g. `dataclasses.replace(result, text=...)`). A list runs in
order, each hook getting the previous one's result. A hook that raises or returns the wrong type
stops the turn with `HookError`. Each run is traced as a `hook` step.

## AgentConfig

| Field | Env default | Meaning |
|---|---|---|
| `provider` | `AGENT_PROVIDER` (`bedrock`) | `bedrock`, `claude`, `openai`, `gemini` or `deepseek` |
| `model` | `AGENT_MODEL` if `provider` is `AGENT_PROVIDER`, else the provider's default (`DEFAULT_MODELS`) | Model ID |
| `fallback_model` | `AGENT_FALLBACK_MODEL` | Used when the model refuses: Bedrock retries on it; Claude API: `default` lets the API pick (same rule as `model`; `None`: off) |
| `effort` | `AGENT_EFFORT` (`low`) | `low`, `medium`, `high`, `xhigh`, `max` |
| `max_tokens` | `AGENT_MAX_TOKENS` (16000) | Longest reply |
| `max_retries` | `AGENT_MAX_RETRIES` (3) | Retries of failed model calls |
| `compact_at` | `AGENT_COMPACT_AT` (150000) | Summarise chats at this many tokens; `None`: never |
| `file_reader` | none | An `AgentConfig` for a model that reads files this agent's model can't |
| `aws_region`, `aws_profile`, `bedrock_endpoint` | `AWS_REGION`, `AWS_PROFILE`, `BEDROCK_ENDPOINT` | Bedrock connection |
| `openai_base_url`, `gemini_base_url`, `deepseek_base_url` | `OPENAI_BASE_URL`, `GEMINI_BASE_URL`, `DEEPSEEK_BASE_URL` | Server addresses (rarely changed) |

## Specialist

```python
Specialist(name, path, description, handoff=False)
```

`name`: tool name and `{{placeholder}}`. `path`: module with `build(store)`, e.g.
`"agents.order_desk.agent"`. `description`: when to use it. `handoff`: talks to the user until it
calls `hand_back`.

## Tools

```python
@tool
def name(input: SomePydanticModel, history: History) -> str:   # history is optional
    """What it does (the model reads this)."""
```

`ToolError("message")`: tell the model what went wrong. `tool.run(args_dict, history)` →
`(text, is_error)`, useful in tests.

Framework tools an agent may get: `create_task`, `update_task`, `list_tasks` (task list),
`search_earlier_chat` (always), `hand_back` (agents that take handoffs). Don't give your own tools
these names.

MCP tools (`plugaroo/mcp.py`, needs `pip install "plugaroo[mcp]"`):

| | |
|---|---|
| `MCPServer(name, command=, args=, env=, cwd=)` | A server started as a command (stdio) |
| `MCPServer(name, url=, headers=)` | A remote server (Streamable HTTP). `headers`: a dict, or a function called before every request |
| `timeout=30` | Seconds to connect and for each call |
| `mcp_tools(server, include=, exclude=, prefix="", max_chars=20000)` | Its tools as a list for `TOOLS` |
| `close_all()` | Close every connection (runs at exit) |

## Files

`File(name, media_type, data)`, `File.from_path(path)`. Images (PNG, JPEG, GIF, WebP, 5 MB), PDF
(30 MB), text/CSV/Markdown/JSON (2 MB). `agent.chat("...", files=[...])`.

## Environment (`.env`)

| Variable | Meaning |
|---|---|
| `AGENT_PROVIDER`, `AGENT_MODEL`, `AGENT_FALLBACK_MODEL`, `AGENT_EFFORT`, `AGENT_MAX_TOKENS`, `AGENT_MAX_RETRIES`, `AGENT_COMPACT_AT` | Defaults for `AgentConfig` |
| `AWS_REGION`, `AWS_PROFILE`, `AWS_BEARER_TOKEN_BEDROCK`, `BEDROCK_ENDPOINT` | Bedrock |
| `ANTHROPIC_API_KEY` | Claude API (or `ant auth login`) |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | OpenAI |
| `GEMINI_API_KEY`, `GEMINI_BASE_URL` | Gemini |
| `DEEPSEEK_API_KEY`, `DEEPSEEK_BASE_URL` | DeepSeek |
| `AGENT_DATA_KEY` | Encryption key(s), newest first, comma-separated (`plugaroo data new-key`) |
| `AGENT_RETENTION_DAYS` | Default for `plugaroo data purge` |
| `AGENT_DATA_DIR` | Where every store keeps its SQLite files (default `data/`) |
| `AGENT_DATABASE_URL` | Unset: SQLite. `postgresql://...`: one Postgres database (needs `plugaroo[postgres]`). `dynamodb://REGION/PREFIX`: DynamoDB tables `PREFIX_*` |
| `AGENT_DATABASE_SCHEMA`, `AGENT_DATABASE_POOL` | Postgres schema (default `public`) and connections per server (default 10) |
| `AGENT_DYNAMODB_ENDPOINT` | Another DynamoDB endpoint, e.g. DynamoDB Local for tests |
| `AGENT_TRACING` | `off` to stop tracing |
| `AGENT_PRICE_INPUT`, `AGENT_PRICE_OUTPUT` | Prices per million tokens, to show costs in traces |
| `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_EXPORTER_OTLP_HEADERS`, `OTEL_SERVICE_NAME` | OpenTelemetry export |

## Commands

| Command | Does |
|---|---|
| `plugaroo chat [agent]` | Chat (`--list`, `--resume ID`; in chat: `/attach PATH`, `/reset`, `/exit`) |
| `plugaroo trace [ID]` | Traces (`--chat ID`, `--full`) |
| `plugaroo tasks` | Task lists |
| `plugaroo agents [agent]` | Team as text + `agents.svg` + `agents.drawio` (`--mermaid`) |
| `plugaroo approvals list/approve N/reject N --note` | Decide waiting tool calls |
| `plugaroo data new-key/encrypt/delete ID/purge` | Keys, encryption, deleting data |
| `plugaroo evals | Evals (`--only NAME`, `--repeats N`, `--live-only`) |
| `plugaroo judge grade/report` | Compare the judge with your grades |

## Eval cases

In `evals/cases.yaml`, a list of:

```yaml
- name: short description
  agent: main                 # optional, default from settings.yaml
  chat: [first message, second message]      # or:
  customer: |                 # an AI plays the user with this description
    Who they are and what they'll try.
  turns: 10                   # most messages when an AI plays the user
  checks:
    tools_in_order: [a, b]
    tools_used: [a]
    tools_not_used: [a]
    handed_to: name           # or null
    reply_contains: [text]
    reply_not_contains: [text]
    no_card_numbers: true
  rules:                      # the judge checks each: passed or failed
    - Does not promise a refund
  metrics: [tone, accuracy]   # names from metrics.yaml
```

`evals/metrics.yaml`: `name: {grades: [best, ..., worst], <grade>: meaning}`.
`evals/settings.yaml`: `agent`, `judge` and `customer` (AgentConfig fields), `repeats`,
`parallel`, `live` (grade recent real chats). Cases run at the same time on one copy of the data:
cases that change data should use different records.

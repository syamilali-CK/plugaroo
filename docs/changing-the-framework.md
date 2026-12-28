# Changing the framework

Most work doesn't need this: agents, tools and connectors are built without touching
`plugaroo/` ([building-agents.md](building-agents.md)). Change the framework only when a task
really needs it, say so before you start, and keep the change small.

## Map of `plugaroo/`

| File | What it does | Main entry points |
|---|---|---|
| `agent.py` | The agent loop: system prompt, model calls, tools, retries, turn rollback, handoff routing, files | `Agent`, `AgentReply`, `Agent.chat/reset/resume/take_handoffs` |
| `providers.py` | Model APIs. The only place with provider-specific code | `Provider`, `BedrockClaude`, `Claude`, `OpenAIChat`, `Gemini`, `DeepSeek`, `PROVIDERS`, `build_provider` |
| `config.py` | Model and connection settings, defaults from env | `AgentConfig` |
| `tools.py` | Typed functions as tools | `tool`, `Tool`, `ToolError` |
| `specialists.py` | Agents as tools; asking vs handing over; specialist memory | `Specialist`, `hand_back_tool`, `HANDOFF_GUIDE` |
| `history.py` | Conversations and their store; locking per conversation | `History`, `HistoryStore`, `SaveConflict`, `conversation_lock`, `is_note`, `files_in` |
| `prompt.py` | `{{placeholder}}` rendering | `render_prompt` |
| `tasks.py` + `tasks.md` | Task lists for managers | `task_tools`, `find_tasks`, `GUIDE` |
| `compaction.py` + `compaction.md` | Summarising long chats; searching the full chat | `search_tool`, `render` |
| `approvals.py` | Tool calls waiting for a person | `check`, `request`, `decide`, `news` |
| `files.py` | User files: storage and text versions | `File`, `save`, `as_text` |
| `hooks.py` | Your functions on every reply and tool result | `Hooks`, `HookContext`, `ToolResult`, `HookError`, `run_on_reply`, `run_after_tool` |
| `mcp.py` | Tools from MCP servers: one connection per server on a background event loop | `MCPServer`, `mcp_tools`, `MCPTool`, `close_all` |
| `tracing.py`, `otel.py` | Spans in `data/traces.db`; optional OpenTelemetry export | `span`, `load_trace`, `Totals` |
| `privacy.py` | Card masking and encryption | `protect`, `unseal`, `mask_cards`, `new_key` |
| `storage/` | Where stores keep records: the `Table` interface (8 operations), picking the database, leases so servers take turns, `reseal` | `Schema`, `Table`, `table`, `take_lease` |
| `storage/sql.py`, `storage/dynamodb.py` | The SQLite/Postgres and DynamoDB tables (big values split into parts) | `SQLTable`, `DynamoTable` |
| `db.py` | SQL connections: SQLite files, or Postgres (SQL translation, connection pool) | `connect`, `data_dir`, `shared` |
| `evals.py`, `judge_check.py` | Evals and checking the judge | `load_cases`, `run`, `compare` |
| `diagram.py` | Picture of the agent team | `describe`, `to_text`, `to_svg`, `to_drawio` |
| `safety.md`, `handoff.md` | Text added to system prompts | |
| `cli.py` + `commands/` | The `plugaroo` command: `chat`, `agents`, `trace`, `tasks`, `approvals`, `data`, `evals`, `judge` (it loads `.env`; the library never does) | `main` |

Scripts at the top level (`plugaroo chat`, `plugaroo data`, `plugaroo evals`, ...) only use these.

## Invariants: never break these

1. **History is append-only.** Never change, reorder or remove earlier messages or
   `history.system`. Thinking blocks and the prompt cache need an unchanged prefix. To tell the
   model something mid-conversation, add a note at the end.
2. **Message shapes.** User messages are a string, or `[text block] + file references`. Framework
   notes are user messages whose content is a list of text blocks only. `is_note()` depends on
   this; transcripts, specialists and compaction rely on it.
3. **A failed turn leaves no trace in the saved conversation.** The turn is rolled back
   (`undo_to`), and meta changes are restored. New per-turn state must be undone the same way.
4. **One conversation ID for every agent in it.** Specialists use the caller's ID, so tasks,
   approvals, files and connector records all point to the same chat.
5. **Every store uses `data_dir()`** and has `delete_conversation`, `purge`, `rewrite`; user text
   goes through `privacy.protect`/`unseal`. Tests and evals redirect stores by patching `DB_PATH`
   or setting `AGENT_DATA_DIR`.
6. **Provider-neutral outside `providers.py`.** Messages use Claude-style blocks as the internal
   format; each provider converts at the edge (see `to_openai`, `_claude_files`). Files are
   neutral `{"type": "file", ...}` blocks until then.
7. **Tools are never retried; model calls are** (`max_retries`, only for temporary errors).
8. **Features default to off.** A new feature is a switch an agent opts into, never on for everyone.
9. **Agents are built per conversation** and hold state; don't share one across threads. Two agents
   on the same conversation take turns via `conversation_lock` (one process; with Postgres or DynamoDB, every
   server, through a lease in the database). As a last guard,
   `HistoryStore.save` only writes if the record's `revision` is still the one loaded, else it
   raises `SaveConflict`: never write a conversation with `INSERT OR REPLACE`.
10. **Startup fails loudly on mistakes** (unknown placeholder, a rule naming a missing tool, an
    approval tool that can't be imported). Keep new configuration checked the same way.
11. **Stores never write SQL.** Declare the table as a `Schema` and use `storage.table(...)`'s
    eight operations, so it runs on SQLite, Postgres and DynamoDB alike. A new database is one new
    `Table` class (`test_database.py` says what it must do). The suite runs on all three in CI.

## Common changes

### Add a provider
In `providers.py`: subclass `Provider`, set `name` and `reads` (file kinds its model reads), and
implement `complete(...)` (one call, streaming text to `on_text`, returning a `ModelResponse`) and
`retryable(error)`. Convert messages, tools and file blocks to the API's format inside the class.
Build its SDK client with `max_retries=0` (the agent does the retrying). Add it to `PROVIDERS`,
and its default model to `DEFAULT_MODELS` in `config.py`. An OpenAI-style API only needs a
subclass of `OpenAIChat` that sets `name`, `KEY` and `base_url()` (see `Gemini`).
Test it with a fake HTTP client like `tests/test_deepseek.py`.

### Add an agent switch
Add a keyword argument to `Agent.__init__` with a default that changes nothing. Validate it at
startup. If it adds tools, add them like the task list does; if it adds prompt text, add it in
`reset()` (never mid-conversation). Document it in [reference.md](reference.md) and
[building-agents.md](building-agents.md#7-switches-only-when-asked).

### Add a store
Follow `tasks.py`: `DB_PATH = data_dir() / "x.db"`, protected text, the three cleanup functions,
added to `stores()` in `plugaroo data and to the patched list in `tests/test_protection.Base`.

### Change what goes into the system prompt
Edit `Agent.reset()`. Remember it's fixed for the whole conversation: changes apply to new
conversations only.

## Testing framework changes

- Run everything: `.venv\Scripts\python -B -m unittest discover -s tests` (about 20 seconds, no
  model calls). All must pass.
- Tests use fake model clients: `fake_claude(...)` in `tests/test_protection.py` (Claude over a
  fake HTTP transport), `call()` / `text()` in `tests/test_framework.py`. Use `Base` for anything
  that saves data.
- Add a test for every behaviour you add, and for every bug you fix.
- `tests/test_framework.py` sets `AGENT_MAX_RETRIES=0` so failures don't wait for retries.

| Test file | Covers |
|---|---|
| `test_framework.py` | Agent loop, tools, prompts, placeholders, plug-and-play rules |
| `test_specialists.py`, `test_handoffs.py` | Teams, specialist memory, handoffs, retries |
| `test_tasks.py`, `test_compaction.py` | Task lists, long chats |
| `test_protection.py` | Rules in code, masking, encryption, data management, concurrency |
| `test_approvals.py`, `test_files.py` | Approvals, files |
| `test_tracing.py`, `test_otel.py` | Tracing and export |
| `test_mcp.py` (+ `mcp_test_server.py`) | MCP tools over stdio and HTTP |
| `test_hooks.py` | Hooks: order, contracts, failures, tracing |
| `test_database.py` | What every database's `Table` must do, leases between servers, SQL translation (the whole suite also runs on Postgres and DynamoDB in CI) |
| `test_async.py` | `achat()`: same as `chat()`, doesn't block the event loop |
| `test_deepseek.py` | The DeepSeek provider |
| `test_providers.py` | The claude, openai and gemini providers, and default models |
| `test_evals.py`, `test_judge_check.py`, `test_diagram.py` | Evals, judge check, diagrams |
| `helpers.py` | Shared fakes (fake model APIs, `Base` with its own data folder) and the example project on the import path |

After a framework change that affects behaviour, also run a few evals (`plugaroo evals --only ...`),
with the user's agreement since they cost money.

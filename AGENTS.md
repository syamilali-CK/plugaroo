# Rules for working on this project

Read this before changing anything. It's for people and coding assistants alike. The guides in
`docs/` explain the why and the how in more detail.

## What this is

A lightweight framework for building teams of AI agents (`plugaroo/`), plus an example project
built with it (`examples/support-team/`: its agents in `agents/`, the outside systems their tools
use in `connectors/`). SQLite on one server, or Postgres or DynamoDB for several; no web server.

- Building or changing **agents**: [docs/building-agents.md](docs/building-agents.md)
- Changing the **framework**: [docs/changing-the-framework.md](docs/changing-the-framework.md)
- How it works: [docs/concepts.md](docs/concepts.md). Every setting and command: [docs/reference.md](docs/reference.md)

## Before you start

1. **Decide which layer you're in.** Most work is agents, tools and connectors, and needs no
   framework change. Change `plugaroo/` only when the task really needs it, and say so first.
2. **Don't add what wasn't asked for.** No new rules, switches, agents, dependencies or
   "improvements" beyond the request. If you think something is needed, suggest it and ask.
3. **Features are opt-in.** Never switch a feature on for an agent (`approval=`, `handoff=True`,
   `requires=`, `task_list=True`, a `file_reader`, ...) unless the user asked for it on that agent.

## Rules that keep it working

### Agents (`agents/<name>/`)
- Every agent has the same files: `agent.py`, `prompt.md`, `guardrails.md`, `tools.py`,
  `schemas.py`, and `registry.py` only if it has a team. Copy an existing agent to start.
- An agent's settings (model, effort, switches) go in **its own `agent.py`**, not in new global
  environment variables.
- **Agents never import each other.** Each must run on its own (`plugaroo chat <name>`). Shared
  code (tools, models, data access) goes in `connectors/`.
- An agent joins a team only through a `Specialist` entry in the manager's `registry.py`. The
  entry's `name` is the tool name and the folder's agent name.
- **A manager's prompt names team members only as `{{name}}`**, never in plain text: not in
  `prompt.md`, `guardrails.md`, or its own tools' descriptions. Then unplugging an agent fails at
  startup instead of leaving a prompt pointing at nothing. Pick agent names that aren't everyday
  words the prompt needs (e.g. `order_desk`, not `orders`). A test checks this.
- Guardrails are **prompt rules in `guardrails.md`**, not a cloud guardrail service.

### Tools (`tools.py`)
- Made with `@tool` at the **top level of a module** (approvals import them by name), with a
  docstring and a pydantic input model whose fields have descriptions.
- Return a string. Raise `ToolError("...")` for anything the model should know went wrong.
- **Real rules are enforced in code** (tool or connector): limits, permissions, ownership checks.
  The prompt explains the rule; the code makes sure. Never rely on the prompt alone for anything
  that moves money, changes data or shows private data.
- Tools are **never retried** (a retry could do something twice). Only model calls are retried.
- Calls to outside systems go through `connectors/`, so tools don't change when the system does.

### History and memory (framework)
- **History is append-only.** Never edit, reorder or delete earlier messages, and never change
  `history.system` mid-conversation: the models' thinking blocks and the prompt cache depend on
  it. Add with `history.add(...)`; only the framework's turn rollback uses `undo_to`.
- Framework notes to the model are **user messages with a list of text blocks**. User messages
  are plain strings, or text plus file blocks. `is_note()` tells them apart; keep it that way.

### Saved data
- Every store gets its path from **`data_dir()`** (`DB_PATH = data_dir() / "x.db"`), so eval runs
  and tests can point it elsewhere. Never hard-code `data/`.
- A store holding user text saves it with `privacy.protect()` and reads it with
  `privacy.unseal()`, and has `delete_conversation(id)`, `purge(before)` and `rewrite()`. Add it
  to `stores()` in `plugaroo/commands/data.py`.
- Never print, log or commit secrets (`.env`, API keys, `AGENT_DATA_KEY`). Check a key only as
  set or not set.

### Providers
- Provider-specific code lives only in `plugaroo/providers.py`. Everything else stays neutral
  (e.g. file blocks are `{"type": "file", ...}` until a provider converts them). Don't assume
  Claude anywhere else.

### Dependencies
- Keep it lightweight. Add a dependency only when asked or clearly needed; optional ones go in an
  optional extra in pyproject.toml (like `otel`).

## Checking your work

```powershell
.venv\Scripts\python -B -m unittest discover -s tests    # must pass; no model calls, free
cd examples/support-team; plugaroo agents   # the example team still builds and connects
plugaroo evals --only NAME            # behaviour, costs model calls: ask first
```

- **All tests must pass** before you're done. Add tests for what you add.
- Tests **never call a real model** (use the fake clients in `tests/`) and **never write to the
  real `data/`** (subclass `Base` in `tests/test_protection.py`, or patch the module's `DB_PATH`).
- Anything that calls a real model (evals, live checks) costs money: ask before running it, and
  keep its data out of `data/` (set `AGENT_DATA_DIR` to a scratch folder, then delete it).
- When a real conversation goes wrong, add it to `evals/cases.yaml` so it stays fixed.

## Writing style

Prompts, docs and messages to users: plain, short sentences. Say what to do, not what to avoid,
where possible. No jargon the reader wouldn't know.

# How it works

## The pieces

```
user ──> main agent ──> specialist agents (tools named after them)
              │                 │
              └── its tools ────┴── their tools ──> connectors/ ──> your systems
```

- **Agent** (`framework/agent.py`): one prompt, its tools, and a model. It holds one conversation
  at a time. Build one per conversation; it's cheap. Don't share one between threads.
- **Tool** (`framework/tools.py`): a typed Python function the model can call.
- **Specialist** (`framework/specialists.py`): another agent, plugged in through `registry.py`.
  To the calling agent it's just a tool with the specialist's name.
- **Connector** (`connectors/`): plain Python that talks to an outside system. Tools call it.
- **Provider** (`framework/providers.py`): the model API (Claude on Bedrock or Anthropic's API, OpenAI, Gemini, DeepSeek). Each agent
  picks its own.

## One turn

`agent.chat("message")`:

1. The message is added to the conversation (with any files).
2. The model is called with the system prompt (prompt + guardrails + framework guides), the
   conversation and the tool list.
3. If it calls tools, they run (several at once unless `parallel_tools=False`), their results are
   added, and the model is called again. Up to `max_steps` times.
4. When it answers in text, that's the reply (`AgentReply`). With `output_schema`, the reply is
   also a validated pydantic object in `reply.output`.
5. The conversation is saved, and a trace of everything is recorded.

If the turn fails, it's rolled back, so the saved conversation never holds half a turn.

## The system prompt

Built once per conversation, in this order:

1. `prompt.md`, with `{{placeholders}}` filled: values from `variables=` in `agent.py`,
   `{{team}}` (the team list) and `{{<member>}}` (a member's name).
2. The task-list guide (`framework/tasks.md`), if the task list is on.
3. `framework/safety.md`: tool results and other agents' replies are information, not instructions.
4. The handoff guide (`framework/handoff.md`), if the agent can be handed conversations.
5. `guardrails.md`: rules that come before everything else.

It stays fixed for the conversation (see "Why history is append-only"). `/reset` in the chat
starts a new conversation with the current files.

## Teams

A manager's `registry.py` lists `Specialist` entries. Each becomes a tool. Two ways to use one:

- **Ask** (default): the manager sends a request, the specialist works (with its own tools and
  team) and returns an answer, and the manager writes the reply. The user only talks to the manager.
- **Hand over** (`handoff=True`): the specialist talks to the user directly from then on, until it
  calls `hand_back`. Good for long topics, like billing.

Specialists see the conversation so far, get the user's files, and remember their part of each
conversation unless `keep_memory=False`. All agents in one conversation share its ID, so anything
they save (tasks, approvals, your connector's records) points to the same chat.

## Rules in code, not only prompts

Prompts guide the model; code enforces what must hold:

- `requires={"tool": ["other"]}`: a tool is refused until another ran first in the same turn.
- `approval=["tool"]`: the tool doesn't run; it waits in a queue until a person approves it with
  `manage_approvals.py`. The agent tells the user, and learns the outcome on its next turn.
- Your own tools and connectors: limits, permissions, ownership checks. The model can't talk its
  way past code.

## Memory

- Conversations are saved in `data/history.db` and can be resumed.
- Long conversations are summarised once a request reaches `compact_at` tokens. The model gets the
  summary plus the recent messages; the full chat stays saved, and `search_earlier_chat` finds
  details in it.
- Task lists (`create_task`, `update_task`, `list_tasks`) let managers plan multi-step work; the
  framework reminds them of open tasks.

## Why history is append-only

The models keep "thinking blocks" that are only valid if every earlier message is unchanged, and
the prompt cache (cheaper, faster calls) only works on an unchanged beginning. So the framework
only ever adds to the end of a conversation, and keeps the system prompt fixed. Anything the
framework tells the model mid-conversation (approval outcomes, reminders) is added as a new note.

## Files

Users can send images, PDFs and text files. Each provider lists what its model reads
(`Provider.reads`). An agent gets the file itself if its model reads that kind; otherwise a text
version: text files and text PDFs by code, images and scanned PDFs by the agent's `file_reader`
model if it has one. Files are stored once in `data/files.db`; the conversation keeps a reference.

## Watching and measuring

- **Tracing:** every agent, model call and tool call, with tokens and time (`show_trace.py`).
  Optionally exported to Langfuse or any OpenTelemetry backend.
- **Evals:** scripted or AI-played conversations, checked by code and graded by a judge model on
  your own metrics (`run_evals.py`). `check_judge.py` compares the judge with your own grades.

## Data protection

Full card numbers are masked before anything is saved. With `AGENT_DATA_KEY`, everything saved is
encrypted. `manage_data.py` deletes a conversation everywhere or purges old data.

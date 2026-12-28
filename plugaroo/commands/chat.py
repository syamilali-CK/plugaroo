"""Terminal chat with an agent.

Usage:
  plugaroo chat [agent]                 agent is a folder name under agents/ (default: main)
  plugaroo chat [agent] --list          show saved conversations
  plugaroo chat [agent] --resume ID     continue one
Commands: /attach PATH (send a file with your next message), /reset, /exit
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from importlib import import_module
from pathlib import Path

import anthropic
import openai
from botocore.exceptions import BotoCoreError

from plugaroo import File, HistoryStore, privacy, tracing
from plugaroo.db import data_dir

HISTORY_DB = data_dir() / "history.db"


def describe_error(e: Exception) -> str:
    match e:
        case openai.AuthenticationError():
            return f"[auth error] check OPENAI_API_KEY / GEMINI_API_KEY / DEEPSEEK_API_KEY: {e}"
        case openai.APIStatusError() if e.status_code == 402:
            return f"[out of credit] check your account balance with the provider: {e}"
        case openai.RateLimitError():
            return f"[rate limited] try again shortly: {e}"
        case openai.APIStatusError():
            return f"[api error {e.status_code}] {e}"
        case openai.APIConnectionError():
            return f"[connection error] {e}"
        case anthropic.AuthenticationError():
            return f"[auth error] check your AWS credentials (bedrock) or ANTHROPIC_API_KEY (claude): {e}"
        case anthropic.PermissionDeniedError():
            return f"[access denied] check your Bedrock API key or AWS permissions, and that the model is enabled in this region: {e}"
        case anthropic.NotFoundError():
            return f"[not found] check AGENT_MODEL / AWS_REGION: {e}"
        case anthropic.RateLimitError():
            return f"[rate limited] try again shortly: {e}"
        case anthropic.APIStatusError():
            return f"[api error {e.status_code}] {e}"
        case anthropic.APIConnectionError():
            return f"[connection error] {e}"
        case BotoCoreError():  # no usable credentials, expired SSO login, ...
            return f"[aws error] check your AWS credentials: {e}"
        case _:  # RuntimeError: e.g. a missing API key, or a provider that stopped without an answer
            return f"[error] {e}"


def describe_cost(reply) -> str:
    """The whole message's cost, sub-agents included, from its trace."""
    spans = tracing.load_trace(reply.trace_id) if tracing.enabled() and reply.trace_id else []
    if not spans:
        return f"{reply.model}, in={reply.input_tokens} out={reply.output_tokens}"
    return f"{tracing.Totals.of(spans).describe()} · details: plugaroo trace {reply.trace_id}"


def main() -> None:
    
    parser = argparse.ArgumentParser(prog="plugaroo chat", description="Terminal chat with an agent.")
    parser.add_argument("agent", nargs="?", default="main", help="folder name under agents/ (default: main)")
    parser.add_argument("--list", action="store_true", help="show saved conversations")
    parser.add_argument("--resume", metavar="ID", help="continue a saved conversation")
    args = parser.parse_args()

    store = HistoryStore(HISTORY_DB)
    agent = import_module(f"agents.{args.agent}.agent").build(store)
    try:
        if args.list:
            for id, updated_at in store.recent(agent.name):
                first = next((text for _, text in store.load(id).full_transcript()), "")
                print(f"{id}  {updated_at}  {' '.join(first.split())[:60]}")
            return
        if args.resume:
            agent.resume(args.resume)
    except (LookupError, privacy.DataKeyError) as e:
        sys.exit(str(e))
    
    where = agent.config.aws_region if agent.provider.name == "bedrock" else agent.provider.name
    print(f"{agent.name} ({agent.config.model}, {where})")
    if not privacy.encryption_on():
        print("(saved chats are not encrypted: set AGENT_DATA_KEY, see README)")
    print("Type a message. /attach PATH sends a file (image, PDF, text) with your next message, "
          "/reset starts a new conversation and reloads the prompt, /exit quits.\n")
    for role, text in agent.history.full_transcript():  # empty unless resumed; summaries left out
        print(f"{'you' if role == 'user' else 'bot'}> {text}\n")
    
    attached: list[File] = []
    while True:
        try:
            user = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            break
        if user.startswith("/attach"):
            path = user[len("/attach"):].strip().strip('"')
            try:
                file = File.from_path(path)
                file.check()
            except (OSError, ValueError) as e:
                print(f"[attach error] {e}\n")
                continue
            attached.append(file)
            print(f"(attached {file.name}, {file.kind}: it goes with your next message)\n")
            continue
        if user == "/reset":
            try:
                agent.reset()
            except (OSError, ValueError) as e:
                print(f"[prompt error] history kept: {e}\n", file=sys.stderr)
            else:
                print("(new conversation, prompt reloaded)\n")
            continue

        print("bot> ", end="", flush=True)
        try:
            reply = agent.chat(user, on_text=lambda t: print(t, end="", flush=True), files=attached)
            attached = []
        except KeyboardInterrupt:
            print("\n(stopped)\n")
            continue
        except sqlite3.Error as e:
            print(f"\n[history error] this reply was not saved: {e}\n", file=sys.stderr)
            continue
        except (anthropic.APIError, openai.APIError, BotoCoreError, RuntimeError, ValueError) as e:
            print(f"\n{describe_error(e)}", file=sys.stderr)
            continue
        if reply.stop_reason == "max_tokens":
            print("\n[reply cut off: raise AGENT_MAX_TOKENS]", end="")
        print(f"\n   ({describe_cost(reply)})\n")

    if agent.history.messages:
        print(f"To continue this conversation: plugaroo chat {args.agent} --resume {agent.history.id}")


if __name__ == "__main__":
    main()

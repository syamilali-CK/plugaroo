"""The `plugaroo` command. Run it in your project folder (the one with agents/, .env and data/).

  plugaroo chat [agent]       chat with an agent in the terminal
  plugaroo agents [agent]     show how the agents are connected
  plugaroo trace [ID]         what happened for each message
  plugaroo tasks              every manager's task list
  plugaroo approvals ...      approve or reject tool calls waiting for a person
  plugaroo data ...           encrypt, delete or purge saved user data
  plugaroo evals              run the evals in evals/
  plugaroo judge ...          check the eval judge against your own grades

Add --help after a command for its options.
"""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path

COMMANDS = ("chat", "agents", "trace", "tasks", "approvals", "data", "evals", "judge")


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        print(__doc__.strip())
        sys.exit(0 if argv and argv[0] in ("-h", "--help") else 2)
    from dotenv import load_dotenv

    load_dotenv(Path.cwd() / ".env")  # the project's settings and keys
    sys.path.insert(0, str(Path.cwd()))  # so agents.<name>.agent imports from the project
    sys.argv = [f"plugaroo {argv[0]}", *argv[1:]]
    import_module(f"plugaroo.commands.{argv[0]}").main()


if __name__ == "__main__":
    main()

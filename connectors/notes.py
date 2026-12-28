"""An example connector: where agents' tools get outside data.

Here it's a dict. In a real project it would call your database, API or files. Tools import
functions from connectors, so changing the system behind them doesn't touch the agents.
"""

NOTES = {
    "framework": "The framework is in framework/. Agents are folders under agents/, each with agent.py, "
    "prompt.md, guardrails.md, tools.py and schemas.py, plus registry.py if it has a team.",
    "agents": "Add an agent by copying a folder under agents/ and plugging it into a registry.py.",
    "tools": "A tool is a Python function with a docstring and a pydantic input model, made with @tool.",
}


def read_note(topic: str) -> str | None:
    return NOTES.get(topic)

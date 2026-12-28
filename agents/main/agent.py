"""Main: the assistant users talk to. Calls the agents listed in registry.py."""

from datetime import date
from pathlib import Path

from framework import Agent, AgentConfig, HistoryStore

from .registry import AGENTS
from .schemas import OUTPUT
from .tools import TOOLS

FOLDER = Path(__file__).parent


def build(store: HistoryStore | None = None) -> Agent:
    return Agent(
        name="main",
        prompt=FOLDER / "prompt.md",
        guardrails=FOLDER / "guardrails.md",
        variables={"today": lambda: date.today().isoformat()},
        tools=TOOLS,
        team=AGENTS,  # its registry: one tool per agent, with the same name
        task_list=None,  # None: on if it has a team, off if not. True / False to choose
        output_schema=OUTPUT,
        store=store,
        # Provider and model for this agent: "bedrock", "claude", "openai", "gemini" or "deepseek".
        # Effort: low | medium | high | xhigh | max. Leave config out to use .env.
        config=AgentConfig(provider="bedrock", model="global.anthropic.claude-opus-5-5", effort="low"),
        max_steps=25,  # room for plans with several tasks
    )

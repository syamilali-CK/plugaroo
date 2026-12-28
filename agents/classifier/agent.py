"""Classifier: an example agent that returns data (structured output) instead of a reply."""

from pathlib import Path

from framework import Agent, AgentConfig, HistoryStore

from .schemas import OUTPUT
from .tools import TOOLS

FOLDER = Path(__file__).parent


def build(store: HistoryStore | None = None) -> Agent:
    return Agent(
        name="classifier",
        prompt=FOLDER / "prompt.md",
        guardrails=FOLDER / "guardrails.md",
        tools=TOOLS,
        output_schema=OUTPUT,
        keep_memory=False,  # when called by another agent, judge every request fresh
        store=store,
        # Provider and model for this agent: "bedrock", "claude", "openai", "gemini" or "deepseek".
        # Effort: low | medium | high | xhigh | max. Leave config out to use .env.
        config=AgentConfig(provider="bedrock", model="global.anthropic.claude-opus-5-5", effort="low"),
    )

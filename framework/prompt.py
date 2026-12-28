"""Prompts are plain text files with {{placeholders}}."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from pathlib import Path

# A fixed string, or a function called each time the prompt is rendered.
Variable = str | Callable[[], str]


def render_prompt(prompt: str | Path, variables: Mapping[str, Variable] | None = None) -> str:
    """Return the prompt text with every {{name}} filled in. A Path is read from disk each time."""
    variables = variables or {}
    source = str(prompt) if isinstance(prompt, Path) else "prompt"
    # utf-8-sig: Windows editors may add a BOM.
    text = prompt.read_text(encoding="utf-8-sig") if isinstance(prompt, Path) else prompt

    def fill(match: re.Match[str]) -> str:
        name = match[1]
        if name not in variables:
            raise ValueError(
                f"{source}: no value for {{{{{name}}}}}. If it's an agent, add it to this agent's registry.py; "
                f"otherwise give it a value in variables in agent.py. Available: {sorted(variables)}"
            )
        value = variables[name]
        return value() if callable(value) else value

    return re.sub(r"\{\{\s*(\w+)\s*\}\}", fill, text).strip()

"""Model and connection settings, read from environment variables. The library doesn't load
.env itself: the `plugaroo` command does, and your own app should call dotenv.load_dotenv().

Override per agent where needed, e.g. `AgentConfig(effort="high")`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


# Each provider's default (model, fallback model). The fallback is used when the model refuses on
# safety grounds: Bedrock retries on it client-side; "default" lets the Claude API pick one itself.
DEFAULT_MODELS = {
    "bedrock": ("global.anthropic.claude-opus-5-5", "global.anthropic.claude-opus-4-8"),
    "claude": ("claude-opus-5-5", "default"),
    "openai": ("gpt-6.3-astra", None),
    "gemini": ("gemini-4-carbon", None),
    "deepseek": ("deepseek-flash", None),
}
PROVIDER_DEFAULT = "provider-default"  # fallback_model: use DEFAULT_MODELS


@dataclass
class AgentConfig:
    # Which model API: "bedrock" (Claude on Amazon Bedrock), "claude" (Anthropic's API), "openai",
    # "gemini" or "deepseek". See plugaroo/providers.py.
    provider: str = field(default_factory=lambda: os.getenv("AGENT_PROVIDER", "bedrock"))
    aws_region: str = field(default_factory=lambda: os.getenv("AWS_REGION", "ap-southeast-1"))
    aws_profile: str | None = field(default_factory=lambda: os.getenv("AWS_PROFILE") or None)
    bedrock_endpoint: str = field(default_factory=lambda: os.getenv("BEDROCK_ENDPOINT", "runtime"))
    # None: AGENT_MODEL if this is the AGENT_PROVIDER from .env, otherwise the provider's default.
    model: str | None = None
    # None: no fallback. Default: AGENT_FALLBACK_MODEL (same rule as model) or the provider's default.
    fallback_model: str | None = PROVIDER_DEFAULT
    deepseek_base_url: str = field(default_factory=lambda: os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    # None: OpenAI itself. Set it for an OpenAI-compatible server (e.g. Azure OpenAI, Ollama).
    openai_base_url: str | None = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL") or None)
    gemini_base_url: str = field(default_factory=lambda: os.getenv(
        "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"))
    effort: str = field(default_factory=lambda: os.getenv("AGENT_EFFORT", "low"))
    max_tokens: int = field(default_factory=lambda: int(os.getenv("AGENT_MAX_TOKENS", "16000")))
    # Model calls that fail for a passing reason (rate limit, server error, dropped connection) are
    # tried again this many times, waiting longer each time. Tools are never retried.
    max_retries: int = field(default_factory=lambda: int(os.getenv("AGENT_MAX_RETRIES", "3")))
    # For files this agent's model can't read itself (e.g. images on DeepSeek): a model that can,
    # to turn them into text. None: the agent is told it got a file it can't open.
    file_reader: AgentConfig | None = None
    # Summarise the conversation once a request reaches this many tokens (None: never).
    compact_at: int | None = field(default_factory=lambda: int(os.getenv("AGENT_COMPACT_AT", "150000") or 0) or None)

    def __post_init__(self):
        model, fallback = DEFAULT_MODELS.get(self.provider, (None, None))
        if self.provider == os.getenv("AGENT_PROVIDER", "bedrock"):  # .env's model goes with .env's provider
            model = os.getenv("AGENT_MODEL") or model
            if "AGENT_FALLBACK_MODEL" in os.environ:
                fallback = os.environ["AGENT_FALLBACK_MODEL"] or None
        if self.model is None:
            self.model = model
        if self.fallback_model == PROVIDER_DEFAULT:
            self.fallback_model = fallback

"""Model providers: the only code that talks to a model API.

The agent works with one simple interface: send the system prompt, the conversation and the tools,
get back text, tool calls and token counts (`ModelResponse`). Each provider translates that to its
own API and back. Choose one per agent with `AgentConfig(provider=...)`:

  bedrock   Claude on Amazon Bedrock (AWS login or a Bedrock API key)
  claude    Claude on Anthropic's API (ANTHROPIC_API_KEY, or `ant auth login`)
  openai    OpenAI's API (OPENAI_API_KEY), or any OpenAI-compatible server (OPENAI_BASE_URL)
  gemini    Google's Gemini API, through its OpenAI-compatible endpoint (GEMINI_API_KEY)
  deepseek  DeepSeek's API (DEEPSEEK_API_KEY)

Conversations are stored in one format whatever the provider: Claude's content blocks (text,
tool_use, tool_result). Each provider's own reasoning is kept in the provider's own block (Claude:
"thinking", DeepSeek: "reasoning", Gemini: a signature on the tool call), so a conversation stays
with the provider that started it.

To add a provider: subclass Provider, implement complete() and retryable(), and add it to
PROVIDERS. An OpenAI-style API only needs a subclass of OpenAIChat. The agent retries calls that fail with a retryable error (see Agent._request),
so SDK clients are built with their own retries off.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import BaseModel

from .config import AgentConfig

OnText = Callable[[str], None]
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}  # timeouts, rate limits, overloaded, server errors
RETRY_ERROR_TYPES = {"overloaded_error", "api_error", "rate_limit_error", "timeout_error"}  # mid-stream errors


class TemporaryError(RuntimeError):
    """A failure worth trying again, e.g. a reply the server cut off."""


def retry_after(error: BaseException) -> float | None:
    """Seconds the server asked us to wait (Retry-After header), if it said."""
    headers = getattr(getattr(error, "response", None), "headers", None)
    try:
        return float(headers.get("retry-after")) if headers and headers.get("retry-after") else None
    except ValueError:  # an HTTP date: use our own wait
        return None


def _dropped_connection(error: BaseException) -> bool:
    """A connection error from the HTTP library itself, e.g. a stream cut halfway."""
    return any(c.__name__ in ("TransportError", "RemoteProtocolError", "ReadError")
               and c.__module__.split(".")[0] in ("httpx", "httpx2", "httpcore") for c in type(error).__mro__)


@dataclass
class Usage:
    input_tokens: int = 0  # not cached
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0

    @property
    def all_input_tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens


@dataclass
class ModelResponse:
    content: list[dict]  # blocks to store in the history as the assistant message
    stop_reason: str  # "end_turn", "tool_use", "max_tokens" or "refusal"
    model: str  # the model that answered
    usage: Usage = field(default_factory=Usage)

    @property
    def text(self) -> str:
        return "".join(b["text"] for b in self.content if b["type"] == "text")

    @property
    def tool_calls(self) -> list[dict]:
        return [b for b in self.content if b["type"] == "tool_use"]


class Provider:
    name = ""
    # File kinds the model can read itself (see framework/files.py). The agent turns other files
    # into text, and gives files to complete() as {"type": "file", "kind", "media_type", "name",
    # "data": base64} blocks, which the provider converts to its API's format.
    reads: frozenset[str] = frozenset()

    def start_conversation(self) -> None:
        """Called when the agent starts or resumes a conversation."""

    def complete(self, *, system: str, messages: list[dict], tools: list[dict], allow_tools: bool,
                 output_schema: type[BaseModel] | None, on_text: OnText | None) -> ModelResponse:
        """One model call. `tools` are {"name", "description", "input_schema"} dicts. With
        allow_tools=False the model must answer in text. Text is streamed to on_text."""
        raise NotImplementedError

    def retryable(self, error: BaseException) -> bool:
        """Whether a failed call is worth trying again (the cause may pass)."""
        return isinstance(error, TemporaryError) or _dropped_connection(error)


# --- Claude on Amazon Bedrock --------------------------------------------------------------------

class BedrockClaude(Provider):
    name = "bedrock"
    reads = frozenset({"image", "pdf"})

    def __init__(self, config: AgentConfig, client=None):
        from anthropic import BetaFallbackState

        self.config = config
        self.client = client or self._build_client(config)
        self._fallback_state = BetaFallbackState()

    @staticmethod
    def _build_client(config: AgentConfig):
        from anthropic import AnthropicBedrock, AnthropicBedrockMantle, BetaRefusalFallbackMiddleware

        middleware = []
        if config.fallback_model:
            # Bedrock has no server-side `fallbacks`, so retry safety-classifier
            # refusals on another model client-side.
            middleware.append(BetaRefusalFallbackMiddleware([{"model": config.fallback_model}]))
        # "runtime" = bedrock-runtime (works in ap-southeast-1 via global.* inference profiles)
        # "mantle"  = Bedrock's Messages-API endpoint (model IDs like anthropic.claude-opus-5-5;
        #             not served in every region, e.g. not ap-southeast-1 at time of writing)
        cls = AnthropicBedrockMantle if config.bedrock_endpoint == "mantle" else AnthropicBedrock
        return cls(aws_region=config.aws_region, aws_profile=config.aws_profile, middleware=middleware,
                   max_retries=0)  # the agent retries: see Agent._request

    def retryable(self, error):
        import anthropic

        if isinstance(error, anthropic.APIConnectionError):  # includes timeouts
            return True
        if isinstance(error, anthropic.APIStatusError):
            body = error.body if isinstance(error.body, dict) else {}
            kind = (body.get("error") or {}).get("type") if isinstance(body.get("error"), dict) else None
            return error.status_code in RETRY_STATUS or kind in RETRY_ERROR_TYPES
        return super().retryable(error)

    def start_conversation(self) -> None:
        from anthropic import BetaFallbackState

        # Pins later turns to whichever model accepted after a refusal fallback.
        self._fallback_state = BetaFallbackState()

    def complete(self, *, system, messages, tools, allow_tools, output_schema, on_text):
        from anthropic import transform_schema

        output_config: dict = {"effort": self.config.effort}
        if output_schema:
            output_config["format"] = {"type": "json_schema", "schema": transform_schema(output_schema)}
        kwargs = dict(model=self.config.model, max_tokens=self.config.max_tokens, system=system,
                      messages=[_claude_files(m) for m in messages], output_config=output_config,
                      cache_control={"type": "ephemeral"})
        if tools:
            kwargs["tools"] = tools
            if not allow_tools:
                kwargs["tool_choice"] = {"type": "none"}
        self._add_options(kwargs)
        with self._fallback_state, self.client.beta.messages.stream(**kwargs) as stream:
            for text in stream.text_stream:
                if on_text:
                    on_text(text)
            message = stream.get_final_message()
        usage = message.usage
        return ModelResponse(
            # The full content, thinking blocks included, exactly as returned.
            content=[b.to_dict(mode="json") for b in message.content],
            stop_reason=message.stop_reason,
            model=message.model,
            usage=Usage(usage.input_tokens, usage.cache_read_input_tokens or 0,
                        usage.cache_creation_input_tokens or 0, usage.output_tokens),
        )

    def _add_options(self, kwargs: dict) -> None:
        """Options only this provider's API takes."""


class Claude(BedrockClaude):
    """Claude on Anthropic's own API: the same requests as Bedrock. Refusals fall back to another
    model on the server (fallback_model "default": the API picks it; a model ID: that model)."""

    name = "claude"

    @staticmethod
    def _build_client(config: AgentConfig):
        from anthropic import Anthropic

        # Credentials: ANTHROPIC_API_KEY, or the profile from `ant auth login`.
        return Anthropic(max_retries=0)  # the agent retries: see Agent._request

    def _add_options(self, kwargs):
        fallback = self.config.fallback_model
        if fallback:
            kwargs["betas"] = ["server-side-fallback-2026-07-01"]
            kwargs["fallbacks"] = "default" if fallback == "default" else [{"model": fallback}]


def _claude_files(message: dict) -> dict:
    """File blocks in Claude's format: images as image blocks, PDFs as document blocks."""
    content = message["content"]
    if isinstance(content, str) or not any(b["type"] == "file" for b in content):
        return message
    blocks = []
    for b in content:
        if b["type"] != "file":
            blocks.append(b)
            continue
        source = {"type": "base64", "media_type": b["media_type"], "data": b["data"]}
        blocks.append({"type": "image" if b["kind"] == "image" else "document", "source": source})
    return {**message, "content": blocks}


# --- OpenAI-style chat APIs: OpenAI, Gemini, DeepSeek --------------------------------------------

class OpenAIChat(Provider):
    """OpenAI's Chat Completions API, and the base for other APIs that copy it. Prompt caching is
    automatic. Subclasses change the class settings below."""

    name = "openai"
    reads = frozenset({"image", "pdf"})
    KEY = "OPENAI_API_KEY"
    TOKEN_LIMIT = "max_completion_tokens"  # reasoning models reject max_tokens
    STRUCTURED = True  # json_schema replies; False: the schema is described in the prompt
    SEND_REASONING = False  # send "reasoning" blocks back (DeepSeek needs them)
    STOP_REASONS = {"stop": "end_turn", "tool_calls": "tool_use", "length": "max_tokens", "content_filter": "refusal"}

    def __init__(self, config: AgentConfig, client=None):
        self.config = config
        if client is None:
            from openai import OpenAI

            key = os.getenv(self.KEY)
            if not key:
                raise RuntimeError(f"Set {self.KEY} to use the {self.name} provider")
            client = OpenAI(api_key=key, base_url=self.base_url(), max_retries=0)  # see Agent._request
        self.client = client

    def base_url(self) -> str | None:
        return self.config.openai_base_url

    def retryable(self, error):
        import openai

        if isinstance(error, openai.APIConnectionError):  # includes timeouts
            return True
        if isinstance(error, openai.APIStatusError):
            return error.status_code in RETRY_STATUS
        return super().retryable(error)

    def complete(self, *, system, messages, tools, allow_tools, output_schema, on_text):
        if output_schema and not self.STRUCTURED:
            # JSON mode without schema checking: describe the schema; the agent validates.
            system += ("\n\nReply with only a JSON object that matches this JSON schema, nothing else:\n"
                       + json.dumps(output_schema.model_json_schema()))
        kwargs = {"model": self.config.model, self.TOKEN_LIMIT: self.config.max_tokens,
                  "messages": [{"role": "system", "content": system},
                               *to_openai(messages, self.SEND_REASONING, self.reads)],
                  "reasoning_effort": self.config.effort, "stream": True, "stream_options": {"include_usage": True}}
        if tools:
            kwargs["tools"] = [{"type": "function", "function": {
                "name": t["name"], "description": t["description"], "parameters": t["input_schema"]}} for t in tools]
            if not allow_tools:
                kwargs["tool_choice"] = "none"
        if output_schema:
            kwargs["response_format"] = (
                {"type": "json_schema", "json_schema": {"name": "reply", "schema": output_schema.model_json_schema(),
                                                        "strict": False}}  # the agent validates the reply
                if self.STRUCTURED else {"type": "json_object"})
        return self._stream(kwargs, on_text)

    def _stream(self, kwargs: dict, on_text: OnText | None) -> ModelResponse:
        text, reasoning, calls, finish, model, usage = [], [], {}, None, self.config.model, None
        for chunk in self.client.chat.completions.create(**kwargs):
            model = chunk.model or model
            if chunk.usage:
                usage = chunk.usage
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            delta = choice.delta
            if getattr(delta, "reasoning_content", None):
                reasoning.append(delta.reasoning_content)
            if delta.content:
                text.append(delta.content)
                if on_text:
                    on_text(delta.content)
            for call in delta.tool_calls or []:
                entry = calls.setdefault(call.index, {"id": "", "name": "", "arguments": ""})
                entry["id"] = call.id or entry["id"]
                if call.function:
                    entry["name"] = call.function.name or entry["name"]
                    entry["arguments"] += call.function.arguments or ""
                extra = getattr(call, "extra_content", None)  # Gemini's thought signature
                if extra:
                    entry["extra_content"] = extra
            finish = choice.finish_reason or finish

        if finish not in self.STOP_REASONS:  # e.g. DeepSeek's insufficient_system_resource, or a cut stream
            raise TemporaryError(f"{self.name} stopped without an answer (finish reason: {finish})")
        content: list[dict] = []
        if reasoning:
            content.append({"type": "reasoning", "text": "".join(reasoning)})
        if text:
            content.append({"type": "text", "text": "".join(text)})
        for entry in (calls[i] for i in sorted(calls)):
            try:
                arguments = json.loads(entry["arguments"] or "{}")
            except json.JSONDecodeError:  # arguments aren't always valid JSON
                arguments = {}  # the tool then reports invalid input, and the model can retry
            block = {"type": "tool_use", "id": entry["id"], "name": entry["name"], "input": arguments}
            if "extra_content" in entry:
                block["extra_content"] = entry["extra_content"]
            content.append(block)
        tokens = Usage()
        if usage:  # prompt_tokens = cached + not cached
            details = getattr(usage, "prompt_tokens_details", None)
            hit = (getattr(usage, "prompt_cache_hit_tokens", None)  # DeepSeek
                   or getattr(details, "cached_tokens", None) or 0)
            tokens = Usage(usage.prompt_tokens - hit, hit, 0, usage.completion_tokens)
        return ModelResponse(content, self.STOP_REASONS[finish], model, tokens)


class Gemini(OpenAIChat):
    """Google's Gemini API through its OpenAI-compatible endpoint. Gemini signs its tool calls
    (a "thought signature" in extra_content); the signature is stored on the tool_use block and
    sent back, which Gemini 3 and later require."""

    name = "gemini"
    reads = frozenset({"image"})  # PDFs aren't documented on this endpoint: they arrive as text
    KEY = "GEMINI_API_KEY"
    TOKEN_LIMIT = "max_tokens"

    def base_url(self):
        return self.config.gemini_base_url


class DeepSeek(OpenAIChat):
    """DeepSeek's OpenAI-style chat API (https://api-docs.deepseek.com). Context caching is
    automatic. Its reasoning is stored as a "reasoning" block and always sent back, which DeepSeek
    requires whenever tools are in the request."""

    name = "deepseek"
    reads = frozenset()
    KEY = "DEEPSEEK_API_KEY"
    TOKEN_LIMIT = "max_tokens"
    STRUCTURED = False  # JSON mode, but no schema checking
    SEND_REASONING = True

    def base_url(self):
        return self.config.deepseek_base_url

    def complete(self, **kwargs):
        for attempt in range(2):
            response = super().complete(**kwargs)
            # The docs warn JSON mode can return blank content: ask once more.
            if not (kwargs["output_schema"] and response.stop_reason == "end_turn" and not response.text.strip()):
                break
        return response


def to_openai(messages: list[dict], send_reasoning: bool = True, reads: frozenset[str] = frozenset()) -> list[dict]:
    """Stored messages to OpenAI-style chat messages. Files of the kinds in `reads` are sent as
    image or file parts (other kinds were turned into text by the agent)."""
    out: list[dict] = []
    for message in messages:
        content = message["content"]
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
        if message["role"] == "assistant":
            entry: dict = {"role": "assistant", "content": "".join(b["text"] for b in blocks if b["type"] == "text")}
            reasoning = "".join(b["text"] for b in blocks if b["type"] == "reasoning")
            if reasoning and send_reasoning:
                entry["reasoning_content"] = reasoning
            calls = []
            for b in blocks:
                if b["type"] == "tool_use":
                    call = {"id": b["id"], "type": "function",
                            "function": {"name": b["name"], "arguments": json.dumps(b["input"], ensure_ascii=False)}}
                    if b.get("extra_content"):
                        call["extra_content"] = b["extra_content"]
                    calls.append(call)
            if calls:
                entry["tool_calls"] = calls
            out.append(entry)
            continue
        for b in blocks:
            if b["type"] == "tool_result":
                result = b["content"] if isinstance(b["content"], str) else json.dumps(b["content"])
                out.append({"role": "tool", "tool_call_id": b["tool_use_id"],
                            "content": ("Error: " + result) if b.get("is_error") else result})
        text = "".join(b["text"] for b in blocks if b["type"] == "text")
        files = [_openai_file(b) for b in blocks if b["type"] == "file" and b["kind"] in reads]
        if files:
            out.append({"role": "user", "content": ([{"type": "text", "text": text}] if text else []) + files})
        elif text:
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], str):
                out[-1]["content"] += "\n\n" + text  # e.g. a summary then the new message: one turn
            else:
                out.append({"role": "user", "content": text})
    return out


def _openai_file(b: dict) -> dict:
    data_url = f"data:{b['media_type']};base64,{b['data']}"
    if b["kind"] == "image":
        return {"type": "image_url", "image_url": {"url": data_url}}
    return {"type": "file", "file": {"filename": b.get("name") or "file", "file_data": data_url}}


# --- Choosing one --------------------------------------------------------------------------------

PROVIDERS: dict[str, type[Provider]] = {"bedrock": BedrockClaude, "claude": Claude, "openai": OpenAIChat,
                                        "gemini": Gemini, "deepseek": DeepSeek}


def build_provider(config: AgentConfig, client=None) -> Provider:
    """The provider named in config.provider. `client` replaces the SDK client, e.g. in tests."""
    try:
        cls = PROVIDERS[config.provider]
    except KeyError:
        raise ValueError(f"Unknown provider {config.provider!r}. Choose one of: {', '.join(PROVIDERS)}") from None
    return cls(config, client)

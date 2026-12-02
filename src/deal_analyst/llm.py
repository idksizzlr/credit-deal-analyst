"""Calling Claude: one place for the client, the request shape and stop reasons.

The analyst's turns stream (a long submit can take minutes to write) on the
beta Messages endpoint, so that a refusal can be retried server-side on a
fallback model (`fallbacks: "default"`). Thinking is adaptive and effort is set
explicitly. No request forces a tool: the newest models refuse a forced
`tool_choice`, so the prompt says when to call one and the loop checks that the
call came back.

A response is read by block type, never by position, and only after its stop
reason says it can be: a turn cut off at `max_tokens` or refused is never
read for tool calls.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_ANALYST_MODEL = "claude-opus-5-5"
DEFAULT_READER_MODEL = "claude-haiku-5-5"

FALLBACK_BETA = "server-side-fallback-2026-07-01"
# The models that take server-side fallbacks. Any other model is sent without them.
_FALLBACK_MODELS = ("claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5",
                    "claude-sonnet-5-5")

AUTO = {"type": "auto"}
EPHEMERAL = {"type": "ephemeral"}


@dataclass(frozen=True)
class ModelSettings:
    analyst_model: str = DEFAULT_ANALYST_MODEL
    reader_model: str = DEFAULT_READER_MODEL
    effort: str = "high"
    max_tokens: int = 64_000
    retry_max_tokens: int = 128_000
    reader_max_tokens: int = 16_000
    fallbacks: bool = True

    @classmethod
    def from_env(cls, **overrides) -> "ModelSettings":
        values = {
            "analyst_model": os.environ.get("DEAL_ANALYST_MODEL") or DEFAULT_ANALYST_MODEL,
            "reader_model": os.environ.get("DEAL_ANALYST_READER_MODEL") or DEFAULT_READER_MODEL,
            "effort": os.environ.get("DEAL_ANALYST_EFFORT") or "high",
        }
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)


class ModelStopped(RuntimeError):
    """A response that gave no usable answer, with the reason in its message."""

    def __init__(self, kind: str, detail: str):
        super().__init__(detail)
        self.kind = kind


def make_client():
    """The Anthropic client. Credentials come from the environment
    (ANTHROPIC_API_KEY, or an `ant auth login` profile)."""
    import anthropic

    return anthropic.Anthropic(timeout=anthropic.Timeout(900.0, connect=10.0))


def takes_fallbacks(model: str) -> bool:
    return any(model == m or model.startswith(m + "-") for m in _FALLBACK_MODELS)


def _type(block) -> str | None:
    return getattr(block, "type", None) if not isinstance(block, dict) else block.get("type")


def _last_fallback(content) -> int | None:
    indexes = [i for i, block in enumerate(content or []) if _type(block) == "fallback"]
    return indexes[-1] if indexes else None


def live_blocks(response) -> list:
    """The blocks the serving model wrote: everything after the last fallback
    block, or the whole content when no fallback happened."""
    content = list(getattr(response, "content", None) or [])
    last = _last_fallback(content)
    return content if last is None else content[last + 1:]


def tool_uses(response, name: str | None = None) -> list:
    return [b for b in live_blocks(response)
            if _type(b) == "tool_use" and (name is None or getattr(b, "name", None) == name)]


def text_of(response) -> str:
    return "\n\n".join(b.text for b in live_blocks(response) if _type(b) == "text").strip()


def echo_content(response) -> list:
    """The assistant turn as it goes back on the next request.

    Unchanged, thinking blocks included, so the cached prefix and the thinking
    hold. After a mid-output fallback, the thinking and tool calls written
    before the last fallback block belonged to the declined attempt and are
    left out; the fallback block itself stays where it appeared."""
    content = list(getattr(response, "content", None) or [])
    last = _last_fallback(content)
    if last is None:
        return content
    declined = {"thinking", "redacted_thinking", "tool_use", "server_tool_use"}
    return [b for i, b in enumerate(content) if i >= last or _type(b) not in declined]


def stop_reason(response) -> str | None:
    return getattr(response, "stop_reason", None)


def refusal_category(response) -> str | None:
    details = getattr(response, "stop_details", None)
    return getattr(details, "category", None) if details is not None else None


def stream_turn(client, settings: ModelSettings, *, system: list, tools: list, messages: list,
                max_tokens: int, on_tool_start=None):
    """One analyst turn, streamed, and its final message.

    `on_tool_start(name)` hears each tool call as it opens, so a caller can show
    progress. Raises ValueError when a tool input streamed as JSON that cannot be
    parsed (the caller treats the turn as unusable)."""
    request = dict(
        model=settings.analyst_model,
        max_tokens=max_tokens,
        system=system,
        tools=tools,
        tool_choice=AUTO,
        messages=messages,
        thinking={"type": "adaptive"},
        output_config={"effort": settings.effort},
        cache_control=EPHEMERAL,
    )
    if settings.fallbacks and takes_fallbacks(settings.analyst_model):
        request.update(betas=[FALLBACK_BETA], fallbacks="default")
    with client.beta.messages.stream(**request) as stream:
        for event in stream:
            if getattr(event, "type", None) != "content_block_start":
                continue
            block = getattr(event, "content_block", None)
            if on_tool_start and _type(block) == "tool_use":
                on_tool_start(getattr(block, "name", None))
        return stream.get_final_message()


def read_once(client, settings: ModelSettings, *, system: str, prompt: str) -> str:
    """One answer from the reader model, or ModelStopped with the reason."""
    response = client.messages.create(
        model=settings.reader_model,
        max_tokens=settings.reader_max_tokens,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    reason = stop_reason(response)
    if reason == "refusal":
        raise ModelStopped("refused", f"The reader declined (category {refusal_category(response)}).")
    if reason == "max_tokens":
        raise ModelStopped("truncated", "The reader was cut off at its output limit.")
    text = text_of(response)
    if not text:
        raise ModelStopped("empty", f"The reader returned no text (stop reason {reason}).")
    return text

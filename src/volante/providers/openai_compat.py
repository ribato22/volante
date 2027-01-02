# src/volante/providers/openai_compat.py
from __future__ import annotations

import inspect
import json
import time
from dataclasses import dataclass
from typing import Any

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    Timeout,
)

from volante.projector import PHASE_TIMEOUT_S
from volante.providers.base import (
    ProviderError,
    classify_429,
    is_candidate_unavailable,
    is_quota_exhausted,
    is_transport_error,
)
from volante.types import (
    CanonicalMessage,
    CanonicalRequest,
    CanonicalResponse,
    ContentBlock,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
)

# chat.completions finish_reason -> canonical stop_reason.
_FINISH_REASON_MAP: dict[str, str] = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "content_filter",
}


def _canonical_stop_reason(finish_reason: object) -> str:
    """Map known wire reasons without disguising an incomplete/unknown stop."""

    if not isinstance(finish_reason, str) or not finish_reason:
        return "unknown"
    return _FINISH_REASON_MAP.get(finish_reason, finish_reason)


# (parameter, error code) pairs meaning "this model does not take it". Any other 400 about
# `max_tokens`, such as a value over the limit, has to surface: switching the name would
# drop the cap on a server that ignores `max_completion_tokens`.
_UNSUPPORTED: frozenset[tuple[str, str]] = frozenset(
    {
        ("max_tokens", "unsupported_parameter"),
        ("temperature", "unsupported_parameter"),
        ("temperature", "unsupported_value"),
    }
)

# Transient HTTP statuses worth retrying.
_RETRYABLE_STATUSES: frozenset[int] = frozenset({408, 409, 429})


@dataclass(frozen=True)
class BackendConfig:
    """Wire configuration for an OpenAI-compatible backend.

    ``output_tokens_param`` is the chat.completions field that caps the output
    length. One source of truth, so the literal is not scattered across the
    request code.
    """

    output_tokens_param: str = "max_tokens"


def _est(s: str) -> int:
    """Rough token estimate, used ONLY when the server sends no usage."""
    return max(1, len(s) // 4)


def _to_chat_messages(messages: list[CanonicalMessage]) -> list[dict]:
    """Canonical -> chat.completions messages, including tool_use/tool_result."""
    out: list[dict] = []
    for m in messages:
        tool_results = [b for b in m.content if isinstance(b, ToolResultBlock)]
        if tool_results:
            for tr in tool_results:
                out.append({"role": "tool", "tool_call_id": tr.tool_use_id, "content": tr.content})
            continue
        tool_uses = [b for b in m.content if isinstance(b, ToolUseBlock)]
        text_out = "".join(b.text for b in m.content if isinstance(b, TextBlock))
        if tool_uses:
            out.append(
                {
                    "role": m.role,
                    "content": text_out or None,
                    "tool_calls": [
                        {
                            "id": b.id,
                            "type": "function",
                            "function": {"name": b.name, "arguments": json.dumps(b.input)},
                            **({"extra_content": b.native} if b.native else {}),
                        }
                        for b in tool_uses
                    ],
                    **(m.native or {}),
                }
            )
            continue
        out.append({"role": m.role, "content": text_out})
    return out


def _join_input_text(messages: list[CanonicalMessage]) -> str:
    return "".join(b.text for m in messages for b in m.content if isinstance(b, TextBlock))


def _status_of(err: BaseException) -> int | None:
    status = getattr(err, "status_code", None)
    if status is None:
        status = getattr(err, "status", None)
    return status if isinstance(status, int) else None


def _is_network_error(err: BaseException) -> bool:
    if isinstance(err, (APITimeoutError, APIConnectionError, TimeoutError, ConnectionError)):
        return True
    if is_transport_error(err):
        return True
    name = type(err).__name__
    return name.endswith("TimeoutError") or name.endswith("ConnectionError")


def _classify_error(err: BaseException) -> tuple[bool, int | None]:
    """(retryable, status): 408/409/429 or >=500 or timeout/connection -> retryable."""
    status = _status_of(err)
    if status is not None:
        return (status in _RETRYABLE_STATUSES or status >= 500), status
    # The SDK's bare APIError is an error event inside a stream: the request was accepted,
    # and then the server failed.
    return type(err) is APIError or _is_network_error(err), None


def _to_provider_error(err: BaseException, billing: str) -> ProviderError:
    """SDK exception -> ProviderError with quota_exhausted classification (§6.3).

    Depletion (any status) & ambiguous 429 handled here; all other paths delegate
    to `_classify_error` unchanged (network/timeout + 400/500 status semantics)."""
    msg = str(err) or type(err).__name__  # httpx's ReadTimeout has no text
    status = _status_of(err)
    # Credit/quota DEPLETION (any status) -> reroute, NO backoff.
    if is_quota_exhausted(msg):
        return ProviderError(msg, retryable=False, status=status, quota_exhausted=True)
    if status == 429:
        retryable, quota = classify_429(msg, billing=billing)
        return ProviderError(msg, retryable=retryable, status=429, quota_exhausted=quota)
    if is_candidate_unavailable(msg, status=status):
        return ProviderError(
            msg,
            retryable=False,
            status=status,
            candidate_unavailable=True,
        )
    retryable, status = _classify_error(err)
    return ProviderError(
        msg,
        retryable=retryable,
        status=status,
        provider_unavailable=status in {401, 403, 404},
    )


async def _aclose_quietly(stream: object) -> None:
    """Close the stream best-effort (early-stop/cancel) so the connection does not leak.
    Async generators have aclose(); openai's AsyncStream has close(). Close errors are
    swallowed."""
    closer = getattr(stream, "aclose", None) or getattr(stream, "close", None)
    if closer is None:
        return
    try:
        result = closer()
        if inspect.isawaitable(result):
            await result
    except Exception:  # noqa: BLE001 — cleanup best-effort
        pass


class OpenAICompatProvider:
    name: str = "openai_compat"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        # How long the server may be silent. An unstreamed answer is silent until it is
        # finished, so this caps all of it, and a model that thinks first writes for minutes.
        timeout: float = PHASE_TIMEOUT_S,
        config: BackendConfig | None = None,
        billing: str = "card",
    ) -> None:
        self.model = model
        self.timeout = timeout
        self.config = config or BackendConfig()
        self.billing = billing
        # Retry and reroute are explicit Volante policies. Compatible SDK retries
        # would otherwise multiply physical calls behind quota/cost accounting.
        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=Timeout(timeout, connect=5.0),  # the SDK's own limit for connecting
            max_retries=0,
        )
        self._rejected: set[str] = set()

    def _request_kwargs(self, req: CanonicalRequest, rejected: set[str]) -> dict[str, Any]:
        """Wire arguments for `req`, without the parameters this model has rejected."""
        limit = self.config.output_tokens_param
        if limit in rejected:
            limit = "max_completion_tokens"
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": _to_chat_messages(req.messages),
            limit: req.max_tokens,
        }
        if "temperature" not in rejected:
            kwargs["temperature"] = req.temperature
        if req.tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                    },
                }
                for t in req.tools
            ]
            kwargs["tool_choice"] = "auto"
        return kwargs

    async def _create(self, req: CanonicalRequest, **extra: Any) -> Any:
        """Send `req`; when a 400 names a parameter the model does not take, adapt and resend.

        Reasoning models reject `max_tokens` and any `temperature` but 1. The 400 is not
        billed and the answer is remembered, so a model costs at most two extra round trips.
        A `temperature` needs no code: Kimi only says so in words, and no answer depends on it.
        """
        rejected = set(self._rejected)
        while True:
            kwargs = self._request_kwargs(req, rejected)
            try:
                response = await self._client.chat.completions.create(**kwargs, **extra)
            except BadRequestError as err:
                # Checked against what THIS call sent. That also ends the loop, because a
                # rejected parameter is not sent again.
                param = err.param if (err.param, err.code) in _UNSUPPORTED else None
                if param is None and "temperature" in str(err).lower():
                    param = "temperature"
                if param not in kwargs:
                    raise
                rejected.add(param)
            else:
                # Only now: a 400 about something else can quote a goal that says "temperature".
                self._rejected |= rejected
                return response

    async def complete(self, req: CanonicalRequest) -> CanonicalResponse:
        start = time.monotonic()
        try:
            resp = await self._create(req)
        except Exception as err:
            raise _to_provider_error(err, self.billing) from err
        latency_ms = int((time.monotonic() - start) * 1000)

        choice = resp.choices[0]
        text_out = choice.message.content or ""
        reasoning = getattr(choice.message, "reasoning_content", None)
        tool_calls = getattr(choice.message, "tool_calls", None) or []
        content: list[ContentBlock] = []
        if text_out:
            content.append(TextBlock(text=text_out))
        for tc in tool_calls:
            raw = getattr(tc.function, "arguments", "") or ""
            try:
                args = json.loads(raw) if raw else {}
            except (ValueError, TypeError):
                args = {}
            # A result that parsed but is not an object (`"[]"`, `"null"`, `"3"`) is
            # passed through DELIBERATELY rather than flattened to {} here. The agentic
            # loop turns it into a tool error naming what arrived, which is a
            # correction the model can act on; coercing it here would report the same
            # call as a missing argument and hide why it was missing.
            signature = getattr(tc, "extra_content", None)
            content.append(
                ToolUseBlock(id=tc.id, name=tc.function.name, input=args, native=signature)
            )
        if not content:
            content = [TextBlock(text="")]
        stop_reason = _canonical_stop_reason(choice.finish_reason)

        raw_usage = getattr(resp, "usage", None)
        prompt_toks = getattr(raw_usage, "prompt_tokens", None)
        completion_toks = getattr(raw_usage, "completion_tokens", None)
        if prompt_toks is None or completion_toks is None:
            usage = Usage(
                prompt_tokens=_est(_join_input_text(req.messages)),
                completion_tokens=_est(
                    (reasoning or "")
                    + text_out
                    + "".join(getattr(tc.function, "arguments", "") or "" for tc in tool_calls)
                ),
                estimated=True,
            )
        else:
            usage = Usage(prompt_tokens=prompt_toks, completion_tokens=completion_toks)

        return CanonicalResponse(
            content=content,
            usage=usage,
            model=resp.model or self.model,
            stop_reason=stop_reason,
            latency_ms=latency_ms,
            native={"reasoning_content": reasoning} if reasoning else None,
        )

    async def stream(self, req: CanonicalRequest, on_text) -> CanonicalResponse:
        start = time.monotonic()
        text_parts: list[str] = []
        reasoning = ""
        tool_acc: dict[int, dict] = {}
        finish_reason: str | None = None
        stopped = False
        usage_obj = None
        model_name = self.model
        try:
            stream = await self._create(req, stream=True, stream_options={"include_usage": True})
            # finally closes the stream on a NORMAL exit, on early-stop (break), AND on
            # CancelledError (timeout) -> the connection does not leak.
            try:
                async for chunk in stream:
                    if getattr(chunk, "usage", None):
                        usage_obj = chunk.usage
                    if getattr(chunk, "model", None):
                        model_name = chunk.model
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    delta = choice.delta
                    reasoning += getattr(delta, "reasoning_content", None) or ""
                    piece = getattr(delta, "content", None)
                    if piece:
                        text_parts.append(piece)
                        if on_text(piece):  # truthy -> cooperative stop
                            stopped = True
                            break
                    for tc in getattr(delta, "tool_calls", None) or []:
                        acc = tool_acc.setdefault(
                            tc.index, {"id": None, "name": None, "arguments": "", "native": None}
                        )
                        if tc.id:
                            acc["id"] = tc.id
                        acc["native"] = getattr(tc, "extra_content", None) or acc["native"]
                        fn = getattr(tc, "function", None)
                        if fn is not None:
                            if getattr(fn, "name", None):
                                acc["name"] = fn.name
                            if getattr(fn, "arguments", None):
                                acc["arguments"] += fn.arguments
                    if choice.finish_reason:
                        finish_reason = choice.finish_reason
            finally:
                await _aclose_quietly(stream)
        except Exception as err:
            raise _to_provider_error(err, self.billing) from err
        latency_ms = int((time.monotonic() - start) * 1000)

        text_out = "".join(text_parts)
        content: list[ContentBlock] = []
        if text_out:
            content.append(TextBlock(text=text_out))
        for idx in sorted(tool_acc):
            acc = tool_acc[idx]
            raw = acc["arguments"] or ""
            try:
                args = json.loads(raw) if raw else {}
            except (ValueError, TypeError):
                args = {}
            content.append(
                ToolUseBlock(acc["id"] or "", acc["name"] or "", args, native=acc["native"])
            )
        if not content:
            content = [TextBlock(text="")]
        stop_reason = "early_stop" if stopped else _canonical_stop_reason(finish_reason)

        prompt_toks = getattr(usage_obj, "prompt_tokens", None)
        completion_toks = getattr(usage_obj, "completion_tokens", None)
        if prompt_toks is None or completion_toks is None:
            # Include the tool_call arguments in the output estimate — symmetric with
            # complete(); without this the completion is undercounted when tool calls
            # are present.
            tool_args = "".join(acc["arguments"] or "" for acc in tool_acc.values())
            usage = Usage(
                prompt_tokens=_est(_join_input_text(req.messages)),
                completion_tokens=_est(reasoning + text_out + tool_args),
                estimated=True,
            )
        else:
            usage = Usage(prompt_tokens=prompt_toks, completion_tokens=completion_toks)

        return CanonicalResponse(
            content=content,
            usage=usage,
            model=model_name,
            stop_reason=stop_reason,
            latency_ms=latency_ms,
            native={"reasoning_content": reasoning} if reasoning else None,
        )

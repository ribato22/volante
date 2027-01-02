"""The OpenAI-compatible adapter through the real SDK, against a local server."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace
from typing import Any

import pytest

from volante.agent import AgenticWorker
from volante.cost import CostMeter
from volante.providers.base import ProviderError
from volante.providers.openai_compat import OpenAICompatProvider
from volante.types import CanonicalRequest, ToolSpec, text

REQ = CanonicalRequest(
    messages=[text("system", "be brief"), text("user", "hi")],
    max_tokens=64,
    temperature=0.0,
    tools=[ToolSpec(name="read_file", description="Read a file", input_schema={"type": "object"})],
)


def _permissive(body: dict[str, Any]) -> tuple[int, Any]:
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    base = {"id": "x", "created": 1, "model": body["model"], "usage": usage}
    if not body.get("stream"):
        message = {"role": "assistant", "content": "ok"}
        choice = {"index": 0, "finish_reason": "stop", "message": message}
        return 200, {**base, "object": "chat.completion", "choices": [choice]}
    choice = {"index": 0, "finish_reason": "stop", "delta": {"content": "ok"}}
    chunk = {**base, "object": "chat.completion.chunk", "choices": [choice]}
    return 200, f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"


def _bad_request(param: str | None, code: str | None, message: str) -> tuple[int, Any]:
    error = {"message": message, "type": "invalid_request_error", "param": param, "code": code}
    return 400, {"error": error}


def _reasoning_model(body: dict[str, Any]) -> tuple[int, Any]:
    """OpenAI's rule for its reasoning models, with OpenAI's own error texts."""
    if "max_tokens" in body:
        return _bad_request(
            "max_tokens",
            "unsupported_parameter",
            "Unsupported parameter: 'max_tokens' is not supported with this model. "
            "Use 'max_completion_tokens' instead.",
        )
    if body.get("temperature", 1) != 1:
        return _bad_request(
            "temperature",
            "unsupported_value",
            "Unsupported value: 'temperature' does not support 0.0 with this model. "
            "Only the default (1) value is supported.",
        )
    return _permissive(body)


def _provider(server) -> OpenAICompatProvider:
    return OpenAICompatProvider(base_url=f"{server.url}/v1", api_key="test-key", model="m")


async def _call(provider: OpenAICompatProvider, mode: str):
    if mode == "stream":
        return await provider.stream(REQ, lambda _delta: None)
    return await provider.complete(REQ)


@pytest.mark.parametrize("mode", ["complete", "stream"])
async def test_rejected_parameters_are_dropped_once_and_remembered(mode, wire_server):
    server = wire_server(_reasoning_model)
    provider = _provider(server)

    assert (await _call(provider, mode)).content[0].text == "ok"
    assert len(server.bodies) == 3  # max_tokens rejected, temperature rejected, accepted
    assert server.bodies[-1]["max_completion_tokens"] == REQ.max_tokens
    assert not {"max_tokens", "temperature"} & server.bodies[-1].keys()

    await _call(provider, mode)
    assert len(server.bodies) == 4  # the second call is right the first time


async def test_a_temperature_the_model_has_fixed_is_dropped(wire_server):
    """Kimi K3 takes only 1, and its 400 names neither the parameter nor a code. Every call to
    the default MOONSHOT model failed. https://platform.kimi.ai/docs/api/models-overview"""

    def reply(body: dict[str, Any]) -> tuple[int, Any]:
        if body.get("temperature", 1) != 1:
            message = "invalid temperature: only 1 is allowed for this model"
            return 400, {"error": {"message": message, "type": "invalid_request_error"}}
        return _permissive(body)

    server = wire_server(reply)
    provider = _provider(server)
    for _ in range(2):
        await provider.complete(REQ)

    assert ["temperature" in body for body in server.bodies] == [True, False, False]
    assert server.bodies[-1]["max_tokens"] == REQ.max_tokens


async def test_a_400_that_only_mentions_temperature_changes_nothing(wire_server):
    """A server can quote the goal in its error. Every later call then ran at the server's
    default, planning included."""

    def reply(body: dict[str, Any]) -> tuple[int, Any]:
        if "Celsius" in json.dumps(body["messages"]):
            return _bad_request(None, None, "context too long: 'a temperature converter, Celsius")
        return _permissive(body)

    server = wire_server(reply)
    provider = _provider(server)
    with pytest.raises(ProviderError, match="context too long"):
        await provider.complete(replace(REQ, messages=[text("user", "Celsius to Kelvin")]))
    await provider.complete(REQ)

    assert server.bodies[-1]["temperature"] == REQ.temperature


@pytest.mark.parametrize("mode", ["complete", "stream"])
async def test_an_estimate_counts_the_thinking(mode, wire_server):
    """It is billed as output, and most of it. Left out, such an answer cost next to nothing."""

    def reply(body: dict[str, Any]) -> tuple[int, Any]:
        part = {"role": "assistant", "content": "ok", "reasoning_content": "x" * 4_000}
        name = "delta" if body.get("stream") else "message"
        answer = {"id": "x", "created": 1, "model": "m", "object": "chat.completion"}
        answer["choices"] = [{"index": 0, "finish_reason": "stop", name: part}]
        return 200, f"data: {json.dumps(answer)}\n\n" if body.get("stream") else answer

    usage = (await _call(_provider(wire_server(reply)), mode)).usage

    assert usage.estimated
    assert usage.completion_tokens == pytest.approx(1_000, abs=5)


class _Tool:
    name = "run_python"
    spec = ToolSpec(name, "Run Python", {"type": "object"})

    async def run(self, args: dict[str, Any]) -> str:
        return "exit=0"


@pytest.mark.parametrize("on_text", [None, lambda _delta: None], ids=["complete", "stream"])
async def test_a_tool_loop_returns_the_thinking_that_led_to_the_call(on_text, wire_server):
    """GLM asks for its reasoning. DeepSeek and Kimi reject the next request without it, and
    Gemini 3 and 4 do so without the signature on the call.
    https://docs.z.ai/guides/capabilities/thinking-mode
    https://api-docs.deepseek.com/guides/thinking_mode
    https://platform.kimi.ai/docs/guide/use-thinking-models
    https://ai.google.dev/gemini-api/docs/thought-signatures?generate-content=true"""
    signature = {"google": {"thought_signature": "c2lnbmVk"}}
    call = {"index": 0, "id": "call_1", "type": "function", "extra_content": signature}
    call["function"] = {"name": "run_python", "arguments": '{"code": "1"}'}

    def reply(body: dict[str, Any]) -> tuple[int, Any]:
        if len(body["messages"]) > 1:
            return _permissive(body)
        base = {"id": "x", "created": 1, "model": "m", "object": "chat.completion"}
        if not body.get("stream"):
            message = {"role": "assistant", "content": "", "reasoning_content": "Run it first."}
            message["tool_calls"] = [call]
            choice = {"index": 0, "finish_reason": "tool_calls", "message": message}
            return 200, {**base, "choices": [choice]}
        deltas = [{"reasoning_content": "Run it "}, {"reasoning_content": "first."}]
        deltas.append({"tool_calls": [call]})
        ends = [None, None, "tool_calls"]
        chunks = (
            {**base, "choices": [{"index": 0, "finish_reason": end, "delta": delta}]}
            for delta, end in zip(deltas, ends, strict=True)
        )
        return 200, "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)

    server = wire_server(reply)
    request = CanonicalRequest(messages=[text("user", "hi")], max_tokens=64)
    result = await AgenticWorker({"m": _provider(server)}, CostMeter()).run(
        request, "m", {"run_python": _Tool()}, on_text
    )

    assert result.final_text == "ok"
    turn = server.bodies[1]["messages"][1]
    assert turn["reasoning_content"] == "Run it first."
    assert turn["tool_calls"][0]["extra_content"] == signature


async def test_parallel_first_calls_all_recover(wire_server):
    provider = _provider(wire_server(_reasoning_model))
    responses = await asyncio.gather(*(provider.complete(REQ) for _ in range(5)))
    assert [r.content[0].text for r in responses] == ["ok"] * 5


@pytest.mark.parametrize("mode", ["complete", "stream"])
async def test_permissive_endpoint_still_gets_both_parameters(mode, wire_server):
    server = wire_server(_permissive)
    await _call(_provider(server), mode)
    assert server.bodies[0]["temperature"] == 0.0
    assert server.bodies[0]["max_tokens"] == REQ.max_tokens
    assert server.bodies[0]["tools"][0]["function"]["name"] == "read_file"
    assert len(server.bodies) == 1


async def test_a_limit_above_the_model_maximum_does_not_drop_the_cap(wire_server):
    """A server that ignores unknown fields would answer `max_completion_tokens` uncapped."""

    def reply(body: dict[str, Any]) -> tuple[int, Any]:
        if body.get("max_tokens", 0) > 4096:
            return _bad_request("max_tokens", "invalid_value", "max_tokens is too large: 8192.")
        return _permissive(body)

    server = wire_server(reply)
    provider = _provider(server)
    with pytest.raises(ProviderError):
        await provider.complete(replace(REQ, max_tokens=8192))
    await provider.complete(REQ)
    assert [body.get("max_tokens") for body in server.bodies] == [8192, REQ.max_tokens]


@pytest.mark.parametrize(
    ("param", "code", "requests"),
    [
        (None, None, 1),
        ("messages", "unsupported_value", 1),
        # A server that keeps blaming a parameter after it is gone.
        ("max_tokens", "unsupported_parameter", 2),
    ],
)
async def test_a_400_the_adapter_cannot_fix_is_reported(param, code, requests, wire_server):
    server = wire_server(lambda _body: _bad_request(param, code, "nope"))
    with pytest.raises(ProviderError) as exc:
        await _provider(server).complete(REQ)
    assert exc.value.status == 400
    assert not exc.value.retryable
    assert len(server.bodies) == requests


async def test_a_stream_that_goes_silent_is_retryable(wire_server):
    """Older SDKs let httpx's own error through once the response has started, and it used to
    read as a rejected request."""

    def stalls(body: dict[str, Any]) -> tuple[int, Any]:
        chunk = _permissive(body)[1].split("\n\n")[0]

        def events():
            yield chunk + "\n\n"
            time.sleep(0.8)
            yield "data: [DONE]\n\n"

        return 200, events()

    provider = OpenAICompatProvider(
        base_url=f"{wire_server(stalls).url}/v1", api_key="test-key", model="m", timeout=0.3
    )

    with pytest.raises(ProviderError) as caught:
        await provider.stream(REQ, lambda _delta: None)

    assert caught.value.retryable
    assert str(caught.value), "httpx leaves this one blank"


async def test_an_error_inside_a_stream_is_retryable(wire_server):
    """The server had taken the request and then failed. That carries no HTTP status, and it
    used to read as a rejected request."""

    def fails_while_writing(body: dict[str, Any]) -> tuple[int, Any]:
        chunk = _permissive(body)[1].split("\n\n")[0]
        error = {"code": "1234", "message": "Network error, please try again later"}
        return 200, f"{chunk}\n\ndata: {json.dumps({'error': error})}\n\n"

    with pytest.raises(ProviderError, match="Network error") as caught:
        await _provider(wire_server(fails_while_writing)).stream(REQ, lambda _delta: None)

    assert caught.value.retryable

"""The OpenAI-compatible adapter through the real SDK, against a local server."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace
from typing import Any

import pytest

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

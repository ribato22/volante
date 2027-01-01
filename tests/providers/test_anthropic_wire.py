"""The Claude adapter through the real SDK, against a local server."""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

from volante.providers.anthropic import AnthropicProvider
from volante.providers.base import ProviderError
from volante.types import CanonicalRequest, ToolSpec, text


def _reply(body: dict[str, Any]) -> tuple[int, Any]:
    usage = {"input_tokens": 10, "output_tokens": 5}
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": body["model"],
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": usage,
    }
    if not body.get("stream"):
        return 200, message
    events: list[dict[str, Any]] = [
        {"type": "message_start", "message": {**message, "content": [], "stop_reason": None}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "ok"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": usage,
        },
        {"type": "message_stop"},
    ]
    return 200, "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


@pytest.mark.parametrize("mode", ["complete", "stream"])
async def test_claude_request_carries_no_sampling_parameters(mode, wire_server, monkeypatch):
    server = wire_server(_reply)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
    provider = AnthropicProvider(api_key="test-key", model="claude-opus-5-6")
    # 128k is what a direct answer asks for; the SDK refuses that much unstreamed.
    req = CanonicalRequest(
        messages=[text("system", "be brief"), text("user", "hi")],
        max_tokens=128_000,
        temperature=0.0,
        tools=[ToolSpec("read_file", "Read a file", {"type": "object"})],
    )

    if mode == "stream":
        resp = await provider.stream(req, lambda _delta: None)
    else:
        resp = await provider.complete(req)

    assert resp.content[0].text == "ok"
    assert resp.stop_reason == "end_turn"
    assert not {"temperature", "top_p", "top_k"} & server.bodies[0].keys()
    assert server.bodies[0]["system"] == "be brief"
    assert server.bodies[0]["tools"][0]["name"] == "read_file"


async def test_an_answer_may_take_longer_than_the_http_timeout(wire_server, monkeypatch):
    """The timeout is for a connection that went silent. An unstreamed reply is silent until
    it is finished, so MCP and `--json` lost every answer that took over two minutes."""

    def slow(body: dict[str, Any]) -> tuple[int, Any]:
        status, payload = _reply(body)
        if not body.get("stream"):
            time.sleep(0.9)
            return status, payload

        def drip():
            for event in payload.split("\n\n"):
                time.sleep(0.15)
                yield event + "\n\n"

        return status, drip()

    monkeypatch.setenv("ANTHROPIC_BASE_URL", wire_server(slow).url)
    provider = AnthropicProvider(api_key="test-key", model="claude-opus-5-6", timeout=0.6)

    resp = await provider.complete(CanonicalRequest(messages=[text("user", "hi")], max_tokens=16))

    assert resp.content[0].text == "ok"
    assert (resp.usage.prompt_tokens, resp.usage.completion_tokens) == (10, 5)


@pytest.mark.parametrize(
    ("kind", "status"),
    [("overloaded_error", 529), ("api_error", 500), ("rate_limit_error", 429)],
)
async def test_an_error_inside_the_stream_is_as_retryable_as_its_status(
    kind, status, wire_server, monkeypatch
):
    """Once a stream is open the HTTP status is 200 whatever goes wrong next. Read literally,
    an overloaded model looked like a rejected request and failed the run on the spot."""

    def reply(body: dict[str, Any]) -> tuple[int, Any]:
        error = {"type": "error", "error": {"type": kind, "message": "try again"}}
        opened = _reply(body)[1].split("\n\n")[0]
        return 200, f"{opened}\n\nevent: error\ndata: {json.dumps(error)}\n\n"

    monkeypatch.setenv("ANTHROPIC_BASE_URL", wire_server(reply).url)
    provider = AnthropicProvider(api_key="test-key", model="claude-opus-5-6")

    with pytest.raises(ProviderError) as caught:
        await provider.complete(CanonicalRequest(messages=[text("user", "hi")], max_tokens=16))

    assert (caught.value.retryable, caught.value.status) == (True, status)


async def test_a_stream_that_goes_silent_is_retryable(wire_server, monkeypatch):
    def stalls(body: dict[str, Any]) -> tuple[int, Any]:
        opened = _reply(body)[1].split("\n\n")[0]

        def events():
            yield opened + "\n\n"
            time.sleep(0.8)
            yield opened + "\n\n"

        return 200, events()

    monkeypatch.setenv("ANTHROPIC_BASE_URL", wire_server(stalls).url)
    provider = AnthropicProvider(api_key="test-key", model="claude-opus-5-6", timeout=0.3)

    with pytest.raises(ProviderError) as caught:
        await provider.complete(CanonicalRequest(messages=[text("user", "hi")], max_tokens=16))

    assert caught.value.retryable
    assert str(caught.value), "httpx leaves this one blank"

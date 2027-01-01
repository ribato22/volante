"""The Claude adapter through the real SDK, against a local server."""

from __future__ import annotations

import json
from typing import Any

import pytest

from volante.providers.anthropic import AnthropicProvider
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
    # 128k is what a direct answer asks for. Without a client timeout the SDK refuses a
    # non-streaming request that large.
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

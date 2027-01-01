"""The Claude adapter through the real SDK, against a local server."""

from __future__ import annotations

import json
import time
from typing import Any

import pytest
from anthropic.types import ToolUseBlock as SdkToolUseBlock

from volante.agent import AgenticWorker
from volante.cost import CostMeter
from volante.providers.anthropic import AnthropicProvider, _split_messages
from volante.providers.base import ProviderError
from volante.types import CanonicalMessage, CanonicalRequest, ToolSpec, text


def _sse(body: dict[str, Any], content: list[dict[str, Any]], stop_reason: str) -> str:
    usage = {"input_tokens": 10, "output_tokens": 5}
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": body["model"],
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": usage,
    }
    events: list[dict[str, Any]] = [{"type": "message_start", "message": message}]
    for index, block in enumerate(content):
        opened, deltas = block, []
        if block["type"] == "text":
            opened = {**block, "text": ""}
            deltas = [{"type": "text_delta", "text": block["text"]}]
        elif block["type"] == "thinking":
            opened = {**block, "signature": ""}
            deltas = [
                {"type": "thinking_delta", "thinking": ""},
                {"type": "signature_delta", "signature": block["signature"]},
            ]
        elif block["type"] == "tool_use":
            opened = {**block, "input": {}}
            deltas = [{"type": "input_json_delta", "partial_json": json.dumps(block["input"])}]
        events.append({"type": "content_block_start", "index": index, "content_block": opened})
        events += [{"type": "content_block_delta", "index": index, "delta": d} for d in deltas]
        events.append({"type": "content_block_stop", "index": index})
    ended = {"stop_reason": stop_reason, "stop_sequence": None}
    events.append({"type": "message_delta", "delta": ended, "usage": usage})
    events.append({"type": "message_stop"})
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


def _reply(body: dict[str, Any]) -> tuple[int, Any]:
    content = [{"type": "text", "text": "ok"}]
    if body.get("stream"):
        return 200, _sse(body, content, "end_turn")
    return 200, {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": body["model"],
        "content": content,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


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


class _Tool:
    name = "run_python"
    spec = ToolSpec(name, "Run Python", {"type": "object"})

    async def run(self, args: dict[str, Any]) -> str:
        return "exit=0"


async def test_claudes_turn_goes_back_whole_with_the_tool_result(wire_server, monkeypatch):
    """Its thinking is encrypted, and Volante has no block for it. Left out, no request fails:
    Claude carries on without the reasoning that led to the call.
    https://platform.claude.com/docs/en/build-with-claude/thinking/reference/tool-use"""
    turn = [
        {"type": "thinking", "thinking": "", "signature": "c2lnbmVk"},
        {"type": "redacted_thinking", "data": "aGlkZGVu"},
        {"type": "text", "text": "Running it."},
        {"type": "tool_use", "id": "toolu_1", "name": "run_python", "input": {"code": "1"}},
    ]

    def reply(body: dict[str, Any]) -> tuple[int, Any]:
        first = len(body["messages"]) == 1
        return (200, _sse(body, turn, "tool_use")) if first else _reply(body)

    server = wire_server(reply)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
    provider = AnthropicProvider(api_key="test-key", model="claude-sonnet-5-6")
    request = CanonicalRequest(messages=[text("user", "hi")], max_tokens=16)

    result = await AgenticWorker({"m": provider}, CostMeter()).run(
        request, "m", {"run_python": _Tool()}
    )

    assert result.final_text == "ok"
    assert server.bodies[1]["messages"][1] == {"role": "assistant", "content": turn}


def test_a_null_that_the_sdk_added_is_not_sent_back():
    """SDKs before 0.122.0 set `caller` to None when Claude left it out. The API rejects a null:
    https://github.com/anthropics/anthropic-sdk-python/commit/cd40aab995181aa44e9fbdb7b6ce1fa82357c18b"""
    call = {"type": "tool_use", "id": "toolu_1", "name": "run_python", "input": {"code": "1"}}
    turn = CanonicalMessage("assistant", [], native=[SdkToolUseBlock(**call, caller=None)])

    assert _split_messages([turn]) == ("", [{"role": "assistant", "content": [call]}])

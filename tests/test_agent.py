from __future__ import annotations

from dataclasses import replace

import pytest

from volante.agent import _MAX_TOOL_CALLS_PER_TURN, AgenticResult, AgenticWorker
from volante.cost import CostMeter
from volante.providers.base import IncompleteOutputError
from volante.providers.base import ProviderError as _PE
from volante.providers.fake import FakeProvider
from volante.tools.base import ToolRegistry
from volante.types import (
    CanonicalRequest,
    CanonicalResponse,
    CapabilityUnavailableError,
    TextBlock,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
    Usage,
    text,
)


class _RecordingTool:
    name = "run_python"
    spec = ToolSpec(name="run_python", description="x", input_schema={"type": "object"})

    def __init__(self, name: str = "run_python") -> None:
        self.name = name
        self.spec = ToolSpec(
            name=name,
            description="x",
            input_schema={"type": "object"},
        )
        self.calls: list[dict] = []

    async def run(self, args: dict) -> str:
        self.calls.append(args)
        return "exit=0\nstdout:\nOK\n"


def _resp(
    content: list,
    stop: str,
    usage=(3, 2),
    *,
    cost_usd: float | None = None,
) -> CanonicalResponse:
    return CanonicalResponse(
        content=content,
        usage=Usage(prompt_tokens=usage[0], completion_tokens=usage[1]),
        model="m1",
        stop_reason=stop,
        latency_ms=1,
        cost_usd=cost_usd,
    )


def _req() -> CanonicalRequest:
    return CanonicalRequest(messages=[text("user", "fix the bug")], max_tokens=256, task_id="t1")


@pytest.mark.asyncio
async def test_loop_runs_tool_then_finishes() -> None:
    tool = _RecordingTool()
    tools: ToolRegistry = {"run_python": tool}
    provider = FakeProvider(
        responses=[
            _resp(
                [ToolUseBlock(id="u1", name="run_python", input={"code": "print(1)"})],
                "tool_use",
            ),
            _resp([TextBlock(text="done, tests pass")], "end_turn"),
        ]
    )
    meter = CostMeter()
    worker = AgenticWorker({"m1": provider}, meter, max_iters=8)
    req = _req()

    res = await worker.run(req, "m1", tools)

    assert isinstance(res, AgenticResult)
    assert res.final_text == "done, tests pass"
    assert tool.calls == [{"code": "print(1)"}]  # tool dieksekusi
    assert res.usage_total["m1"].completion_tokens == 4  # 2 turn x 2
    assert meter.totals()["m1"].prompt_tokens == 6  # shared meter jg terisi
    assert any(t.kind == "tool_use" for t in res.turns)  # jejak terekam
    assert any(t.kind == "tool_result" for t in res.turns)


@pytest.mark.parametrize("stop_reason", ["max_tokens", "content_filter"])
async def test_agentic_rejects_incomplete_terminal_output_after_tool_use(
    stop_reason: str,
) -> None:
    provider = FakeProvider(
        responses=[
            _resp(
                [ToolUseBlock(id="u1", name="run_python", input={"code": "1"})],
                "tool_use",
            ),
            _resp([TextBlock(text="partial")], stop_reason),
        ]
    )
    meter = CostMeter()
    worker = AgenticWorker({"m1": provider}, meter)

    with pytest.raises(IncompleteOutputError) as exc_info:
        await worker.run(
            _req(),
            "m1",
            {"run_python": _RecordingTool()},
        )

    assert exc_info.value.phase == "agentic worker"
    assert exc_info.value.stop_reason == stop_reason
    assert meter.totals()["m1"] == Usage(6, 4)


@pytest.mark.asyncio
async def test_agentic_rejects_final_when_a_required_tool_was_not_invoked() -> None:
    provider = FakeProvider(
        responses=[
            _resp(
                [
                    ToolUseBlock(
                        id="u1",
                        name="run_python",
                        input={"code": "print(1)"},
                    )
                ],
                "tool_use",
            ),
            _resp([TextBlock(text="done")], "end_turn"),
        ]
    )
    worker = AgenticWorker({"m1": provider}, CostMeter())

    with pytest.raises(CapabilityUnavailableError, match="fetch_url"):
        await worker.run(
            _req(),
            "m1",
            {"run_python": _RecordingTool()},
            required_tools=frozenset({"run_python", "fetch_url"}),
        )


@pytest.mark.asyncio
async def test_agentic_reports_every_required_tool_it_actually_invoked() -> None:
    run_python = _RecordingTool()
    fetch_url = _RecordingTool("fetch_url")
    provider = FakeProvider(
        responses=[
            _resp(
                [
                    ToolUseBlock(
                        id="u1",
                        name="run_python",
                        input={"code": "print(1)"},
                    )
                ],
                "tool_use",
            ),
            _resp(
                [
                    ToolUseBlock(
                        id="u2",
                        name="fetch_url",
                        input={"url": "https://example.com"},
                    )
                ],
                "tool_use",
            ),
            _resp([TextBlock(text="verified")], "end_turn"),
        ]
    )

    result = await AgenticWorker({"m1": provider}, CostMeter()).run(
        _req(),
        "m1",
        {"run_python": run_python, "fetch_url": fetch_url},
        required_tools=frozenset({"run_python", "fetch_url"}),
    )

    assert result.final_text == "verified"
    assert result.tools_used == ("fetch_url", "run_python")
    assert len(run_python.calls) == 1
    assert len(fetch_url.calls) == 1


@pytest.mark.asyncio
async def test_agentic_forwards_provider_authoritative_cost_each_turn() -> None:
    provider = FakeProvider(
        responses=[
            _resp(
                [ToolUseBlock(id="u1", name="run_python", input={"code": "1"})],
                "tool_use",
                cost_usd=0.1,
            ),
            _resp([TextBlock(text="done")], "end_turn", cost_usd=0.2),
        ]
    )
    meter = CostMeter()
    worker = AgenticWorker({"m1": provider}, meter)

    await worker.run(_req(), "m1", {"run_python": _RecordingTool()})

    assert meter._direct["m1"]["usd"] == pytest.approx(0.3)


@pytest.mark.asyncio
async def test_input_messages_not_mutated() -> None:
    tools: ToolRegistry = {"run_python": _RecordingTool()}
    provider = FakeProvider(
        responses=[
            _resp([ToolUseBlock(id="u1", name="run_python", input={"code": "x"})], "tool_use"),
            _resp([TextBlock(text="ok")], "end_turn"),
        ]
    )
    worker = AgenticWorker({"m1": provider}, CostMeter())
    req = _req()
    before = len(req.messages)

    await worker.run(req, "m1", tools)

    assert len(req.messages) == before  # bekerja pada salinan; input utuh


class _AlwaysToolUse:
    """Provider yang selalu minta tool → memaksa loop mentok max_iters.

    Tiap panggilan BERBEDA supaya yang diuji benar-benar batas iterasi, bukan guard
    no-progress (yang menangkap pengulangan identik lebih dulu — lihat
    test_repeating_the_same_tool_call_is_nudged_once_then_abandoned)."""

    name = "loopy"

    def __init__(self) -> None:
        self.n = 0

    async def complete(self, req):
        self.n += 1
        return _resp(
            [ToolUseBlock(id=f"u{self.n}", name="run_python", input={"code": str(self.n)})],
            "tool_use",
        )


class _Flaky:
    """Fail once, then use a configured tool before returning a final answer."""

    name = "flaky"

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, req):
        self.calls += 1
        if self.calls == 1:
            raise _PE("429 rate limit", retryable=True, status=429)
        if self.calls == 2:
            return _resp(
                [ToolUseBlock(id="u", name="run_python", input={"code": "1"})],
                "tool_use",
            )
        return _resp([TextBlock(text="recovered")], "end_turn")


@pytest.mark.asyncio
async def test_max_iters_exhausted_raises_non_retryable() -> None:
    tools: ToolRegistry = {"run_python": _RecordingTool()}
    worker = AgenticWorker({"m1": _AlwaysToolUse()}, CostMeter(), max_iters=3)
    with pytest.raises(_PE) as ei:
        await worker.run(_req(), "m1", tools)
    assert ei.value.retryable is False
    assert "exhausted" in str(ei.value)


class _AnswersWhenTold(_AlwaysToolUse):
    """Goes on with its tools until it hears that no call is left."""

    def __init__(self) -> None:
        super().__init__()
        self.told: list[bool] = []

    async def complete(self, req):
        self.told.append("last turn" in str(req.messages[-1].content))
        if self.told[-1]:
            return _resp([TextBlock(text="as far as I got")], "end_turn")
        return await super().complete(req)


@pytest.mark.asyncio
async def test_a_worker_hears_that_its_last_turn_has_come() -> None:
    """The loop used to end there, and everything the worker had was lost with it."""
    provider = _AnswersWhenTold()

    res = await AgenticWorker({"m1": provider}, CostMeter(), max_iters=3).run(
        _req(), "m1", {"run_python": _RecordingTool()}
    )

    assert res.final_text == "as far as I got"
    assert provider.told == [False, False, True]


@pytest.mark.asyncio
async def test_the_last_turn_has_room_when_a_tool_result_fills_the_context() -> None:
    class _Verbose(_RecordingTool):
        async def run(self, args: dict) -> str:
            return "x" * 100_000

    provider = _AnswersWhenTold()

    res = await AgenticWorker({"m1": provider}, CostMeter(), max_iters=2, char_budget=2_000).run(
        _req(), "m1", {"run_python": _Verbose()}
    )

    assert res.final_text == "as far as I got"


@pytest.mark.asyncio
async def test_retryable_error_handled_in_loop() -> None:
    tools: ToolRegistry = {"run_python": _RecordingTool()}
    provider = _Flaky()
    res = await AgenticWorker({"m1": provider}, CostMeter(), max_retries=2).run(_req(), "m1", tools)
    assert res.final_text == "recovered"
    assert provider.calls == 3  # failed retry + tool turn + final turn


@pytest.mark.asyncio
async def test_transcript_budget_guard_fails_early() -> None:
    tools: ToolRegistry = {"run_python": _RecordingTool()}
    worker = AgenticWorker({"m1": _AlwaysToolUse()}, CostMeter(), max_iters=8, char_budget=1)
    with pytest.raises(_PE) as ei:
        await worker.run(_req(), "m1", tools)
    assert ei.value.retryable is False
    assert "budget" in str(ei.value)


@pytest.mark.asyncio
async def test_run_streams_when_on_text_given() -> None:
    tools: ToolRegistry = {"run_python": _RecordingTool()}
    provider = FakeProvider(
        responses=[
            _resp([ToolUseBlock(id="u1", name="run_python", input={"code": "x"})], "tool_use"),
            _resp([TextBlock(text="done")], "end_turn"),
        ]
    )
    got: list[str] = []
    res = await AgenticWorker({"m1": provider}, CostMeter()).run(
        _req(), "m1", tools, on_text=got.append
    )
    assert res.final_text == "done"
    assert "done" in "".join(got)  # teks final ter-stream


@pytest.mark.asyncio
async def test_each_turn_starts_on_a_new_line_in_the_live_text() -> None:
    """The live view showed "Let me run it.All tests pass." """
    provider = FakeProvider(
        responses=[
            _resp(
                [
                    TextBlock(text="Let me run it."),
                    ToolUseBlock(id="u1", name="run_python", input={"code": "x"}),
                ],
                "tool_use",
            ),
            _resp([ToolUseBlock(id="u2", name="run_python", input={"code": "y"})], "tool_use"),
            _resp([TextBlock(text="All tests pass.")], "end_turn"),
        ]
    )
    got: list[str] = []

    await AgenticWorker({"m1": provider}, CostMeter()).run(
        _req(), "m1", {"run_python": _RecordingTool()}, on_text=got.append
    )

    assert "".join(got) == "Let me run it.\nAll tests pass."


class _QuotaThenNever:
    """Provider yang langsung quota_exhausted (retryable False)."""

    name = "quota"

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, req):
        self.calls += 1
        raise _PE("plan quota exhausted", retryable=False, quota_exhausted=True)


class _UnavailableThenNever:
    name = "unavailable"

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, req):
        self.calls += 1
        raise _PE(
            "model_not_found",
            retryable=False,
            status=404,
            candidate_unavailable=True,
        )


class _TransientThenNever:
    name = "transient"

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, req):
        self.calls += 1
        raise _PE("upstream unavailable", retryable=True, status=503)


@pytest.mark.asyncio
async def test_quota_exhausted_propagates_without_backoff(monkeypatch) -> None:
    slept: list[float] = []

    async def _no_sleep(delay: float) -> None:
        slept.append(delay)  # rekam backoff tanpa tidur nyata

    monkeypatch.setattr("volante.agent.asyncio.sleep", _no_sleep)

    tools: ToolRegistry = {"run_python": _RecordingTool()}
    provider = _QuotaThenNever()
    worker = AgenticWorker({"m1": provider}, CostMeter(), max_retries=2)

    with pytest.raises(_PE) as ei:
        await worker.run(_req(), "m1", tools)

    assert ei.value.quota_exhausted is True  # dipropagasi ke Runtime (bukan dibuang)
    assert ei.value.retryable is False
    assert provider.calls == 1  # short-circuit: TAK ada retry
    assert slept == []  # TAK ada backoff/sleep


@pytest.mark.asyncio
async def test_candidate_unavailable_propagates_without_backoff(monkeypatch) -> None:
    slept: list[float] = []

    async def _no_sleep(delay: float) -> None:
        slept.append(delay)

    monkeypatch.setattr("volante.agent.asyncio.sleep", _no_sleep)
    provider = _UnavailableThenNever()
    worker = AgenticWorker({"m1": provider}, CostMeter(), max_retries=2)

    with pytest.raises(_PE) as raised:
        await worker.run(
            _req(),
            "m1",
            {"run_python": _RecordingTool()},
        )

    assert raised.value.candidate_unavailable is True
    assert raised.value.retryable is False
    assert provider.calls == 1
    assert slept == []


@pytest.mark.asyncio
async def test_exhausted_transient_agentic_failure_becomes_provider_unavailable(
    monkeypatch,
) -> None:
    slept: list[float] = []

    async def _no_sleep(delay: float) -> None:
        slept.append(delay)

    monkeypatch.setattr("volante.agent.asyncio.sleep", _no_sleep)
    provider = _TransientThenNever()
    worker = AgenticWorker({"m1": provider}, CostMeter(), max_retries=2)

    with pytest.raises(_PE) as raised:
        await worker.run(
            _req(),
            "m1",
            {"run_python": _RecordingTool()},
        )

    assert raised.value.provider_unavailable is True
    assert raised.value.retryable is False
    assert provider.calls == 3
    assert len(slept) == 2


@pytest.mark.asyncio
async def test_call_gate_counts_every_agentic_retry_attempt() -> None:
    provider = _Flaky()
    worker = AgenticWorker({"m1": provider}, CostMeter(), max_retries=2)
    gated: list[str] = []
    worker.set_call_gate(gated.append)

    result = await worker.run(_req(), "m1", {"run_python": _RecordingTool()})

    assert result.final_text == "recovered"
    assert gated == ["m1", "m1", "m1"]


class _HugeResultTool(_RecordingTool):
    async def run(self, args: dict) -> str:
        return "HEAD-" + ("X" * 10_000) + "-TAIL"


class _CaptureSecondTurn:
    name = "capture"

    def __init__(self) -> None:
        self.requests: list[CanonicalRequest] = []

    async def complete(self, req: CanonicalRequest) -> CanonicalResponse:
        self.requests.append(req)
        if len(self.requests) == 1:
            return _resp(
                [ToolUseBlock(id="u1", name="run_python", input={"code": "print(1)"})],
                "tool_use",
            )
        return _resp([TextBlock(text="bounded")], "end_turn")


@pytest.mark.asyncio
async def test_agentic_tool_results_are_trimmed_to_selected_model_context() -> None:
    provider = _CaptureSecondTurn()
    req = CanonicalRequest(
        messages=[text("user", "inspect")],
        max_tokens=20,
        task_id="t1",
        context_window=100,
    )
    worker = AgenticWorker({"m1": provider}, CostMeter(), char_budget=400_000)

    result = await worker.run(req, "m1", {"run_python": _HugeResultTool()})

    assert result.final_text == "bounded"
    second = provider.requests[1]
    tool_result = second.messages[-1].content[0]
    assert isinstance(tool_result, ToolResultBlock)
    assert len(tool_result.content) < 10_000
    assert "truncated" in tool_result.content
    # (100 - 20) * 0.85 * 4 = 272 conservative input characters.
    total = sum(
        len(getattr(block, "text", getattr(block, "content", "")))
        for message in second.messages
        for block in message.content
    )
    assert total <= 272


async def test_a_context_with_no_room_for_the_task_is_refused() -> None:
    """One token besides the answer rounds down to no room at all, which is not "unknown"."""
    provider = _CaptureSecondTurn()
    req = replace(_req(), max_tokens=2_048, context_window=2_049)

    with pytest.raises(_PE, match="exceeds model input budget"):
        await AgenticWorker({"m1": provider}, CostMeter()).run(req, "m1", {})

    assert provider.requests == []


class _ThinksAtLength:
    """Five turns with 12,000 characters of reasoning each, from a server that refuses what its
    context does not hold."""

    name = "local"

    def __init__(self) -> None:
        self.returned: list[int] = []  # how many turns came back with their reasoning

    async def complete(self, req: CanonicalRequest) -> CanonicalResponse:
        reasoning = [m.native["reasoning_content"] for m in req.messages if m.native]
        if sum(map(len, reasoning)) // 4 + req.max_tokens > req.context_window:
            raise _PE("maximum context length exceeded", retryable=False, status=400)
        self.returned.append(len(reasoning))
        if len(self.returned) == 5:
            return _resp([TextBlock(text="done")], "end_turn")
        call = ToolUseBlock(id="u1", name="run_python", input={"code": str(len(self.returned))})
        return replace(_resp([call], "tool_use"), native={"reasoning_content": "x" * 12_000})


@pytest.mark.parametrize(
    ("context_window", "returned"), [(128_000, [0, 1, 2, 3, 4]), (8_192, [0, 1, 1, 1, 1])]
)
async def test_reasoning_goes_back_while_the_context_holds_it(
    context_window: int, returned: list[int]
) -> None:
    """A small local model used to finish such a task, because its reasoning was dropped."""
    provider = _ThinksAtLength()
    req = replace(_req(), max_tokens=2_048, context_window=context_window)

    result = await AgenticWorker({"m1": provider}, CostMeter()).run(
        req, "m1", {"run_python": _RecordingTool()}
    )

    assert result.final_text == "done"
    assert provider.returned == returned


class _StuckTool:
    """Always returns the same failure — the shape that triggers a deterministic livelock."""

    name = "run_python"
    spec = ToolSpec(name="run_python", description="x", input_schema={"type": "object"})

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def run(self, args: dict) -> str:
        self.calls.append(args)
        return "exit=1\nstdout:\nstderr:\nAssertionError"


def _same_tool_call() -> CanonicalResponse:
    # Byte-identical every turn: what a temperature-0 model does when it keeps
    # "fixing" a bug the same way and getting the same error back.
    return _resp(
        [ToolUseBlock(id="u1", name="run_python", input={"code": "assert broken()"})],
        "tool_use",
    )


@pytest.mark.asyncio
async def test_repeating_the_same_tool_call_is_nudged_once_then_abandoned() -> None:
    # Observed live with gpt-4o-mini: from turn 3 on it re-sent a byte-identical call and
    # got a byte-identical error, burning every remaining iteration before failing with a
    # generic "exhausted". The loop must notice it is making no progress.
    tool = _StuckTool()
    provider = FakeProvider(responses=[_same_tool_call() for _ in range(12)])
    worker = AgenticWorker({"m1": provider}, CostMeter(), max_iters=12)

    with pytest.raises(_PE, match="no progress"):
        await worker.run(_req(), "m1", {"run_python": tool})

    # Stops well before max_iters instead of paying for identical calls.
    assert len(tool.calls) <= 4, f"burned {len(tool.calls)} identical calls"


@pytest.mark.asyncio
async def test_a_nudged_model_that_changes_course_still_succeeds() -> None:
    # The nudge is a chance to recover, not just a kill switch.
    tool = _StuckTool()
    provider = FakeProvider(
        responses=[
            _same_tool_call(),
            _same_tool_call(),  # repeat -> nudge
            _resp([TextBlock(text="different approach, done")], "end_turn"),
        ]
    )
    worker = AgenticWorker({"m1": provider}, CostMeter(), max_iters=8)

    result = await worker.run(_req(), "m1", {"run_python": tool})

    assert result.final_text == "different approach, done"


@pytest.mark.asyncio
async def test_genuine_progress_is_never_mistaken_for_a_stall() -> None:
    tool = _RecordingTool()
    provider = FakeProvider(
        responses=[
            _resp([ToolUseBlock(id="u1", name="run_python", input={"code": "step1"})], "tool_use"),
            _resp([ToolUseBlock(id="u2", name="run_python", input={"code": "step2"})], "tool_use"),
            _resp([ToolUseBlock(id="u3", name="run_python", input={"code": "step3"})], "tool_use"),
            _resp([TextBlock(text="all good")], "end_turn"),
        ]
    )
    worker = AgenticWorker({"m1": provider}, CostMeter(), max_iters=8)

    result = await worker.run(_req(), "m1", {"run_python": tool})

    assert result.final_text == "all good"
    assert len(tool.calls) == 3


@pytest.mark.asyncio
async def test_no_tool_call_still_fails_when_the_caller_said_nothing() -> None:
    # Unchanged default: a caller that did not declare its requirements gets the strict
    # reading — an "agentic" turn that never touched a tool is treated as unverified.
    provider = FakeProvider(responses=[_resp([TextBlock(text="claimed success")], "end_turn")])
    worker = AgenticWorker({"m1": provider}, CostMeter())

    with pytest.raises(CapabilityUnavailableError, match="without invoking any configured tool"):
        await worker.run(_req(), "m1", {"run_python": _RecordingTool()})


@pytest.mark.asyncio
async def test_an_empty_requirement_set_permits_a_tool_free_answer() -> None:
    # Offering tools is not the same as requiring them. A caller can now say so
    # explicitly, so a model that solves the task in one turn is judged on its answer
    # instead of being failed for being efficient.
    provider = FakeProvider(responses=[_resp([TextBlock(text="solved it directly")], "end_turn")])
    worker = AgenticWorker({"m1": provider}, CostMeter())

    result = await worker.run(
        _req(), "m1", {"run_python": _RecordingTool()}, required_tools=frozenset()
    )

    assert result.final_text == "solved it directly"
    assert result.tools_used == ()


@pytest.mark.asyncio
async def test_declared_requirements_are_still_enforced() -> None:
    provider = FakeProvider(responses=[_resp([TextBlock(text="claimed success")], "end_turn")])
    worker = AgenticWorker({"m1": provider}, CostMeter())

    with pytest.raises(CapabilityUnavailableError, match="required tools"):
        await worker.run(
            _req(),
            "m1",
            {"run_python": _RecordingTool()},
            required_tools=frozenset({"run_python"}),
        )


@pytest.mark.asyncio
async def test_one_response_cannot_request_an_unbounded_tool_batch() -> None:
    # max_iters counts provider TURNS, not tool operations, so a single response
    # asking for hundreds of calls ran them all before any limit noticed. Measured:
    # 500 calls in one turn, executed sequentially, none refused. Bounded by the
    # model's own max_tokens in practice — which is a coincidence of the wire format,
    # not a budget anyone chose.
    calls = [
        ToolUseBlock(id=str(i), name="read_file", input={"path": "x"})
        for i in range(_MAX_TOOL_CALLS_PER_TURN + 3)
    ]
    tool = _RecordingTool("read_file")
    provider = FakeProvider(
        responses=[
            _resp(calls, "tool_use"),
            _resp([TextBlock(text="fewer calls this time")], "end_turn"),
        ]
    )
    worker = AgenticWorker({"read_file": provider, "m1": provider}, CostMeter())

    result = await worker.run(_req(), "m1", {"read_file": tool})

    assert len(tool.calls) == _MAX_TOOL_CALLS_PER_TURN
    refusals = [
        t.payload
        for t in result.turns
        if t.kind == "tool_result" and t.payload.startswith("error:")
    ]
    assert len(refusals) == 3
    assert "too many tool calls" in refusals[0]
    # Every requested call still gets an answer: a provider that receives a tool_use
    # with no matching tool_result rejects the next request outright.
    assert sum(1 for t in result.turns if t.kind == "tool_result") == len(calls)


@pytest.mark.asyncio
async def test_non_object_tool_arguments_become_a_correctable_tool_error() -> None:
    # `{"arguments": "[]"}` is valid JSON that is not an object. Handing it to a tool
    # made the built-ins' `args.get(...)` raise AttributeError, which escaped the
    # worker entirely: Runtime's general guard recorded a failed task, the model never
    # got a turn to correct itself, and no other candidate was tried either — the
    # reroute paths only look at ProviderError and TimeoutError.
    tool = _RecordingTool("read_file")
    provider = FakeProvider(
        responses=[
            _resp([ToolUseBlock(id="u1", name="read_file", input=[])], "tool_use"),
            _resp([TextBlock(text="recovered with a proper object")], "end_turn"),
        ]
    )
    worker = AgenticWorker({"m1": provider}, CostMeter())

    result = await worker.run(_req(), "m1", {"read_file": tool})

    assert result.final_text == "recovered with a proper object"
    assert tool.calls == [], "the tool was invoked with arguments it cannot read"
    errors = [t.payload for t in result.turns if t.kind == "tool_result"]
    assert errors == ["error: tool arguments must be a JSON object, got list"]


@pytest.mark.asyncio
async def test_non_object_arguments_do_not_satisfy_a_required_tool() -> None:
    # It is a refused call, so it must not count as the capability being obtained —
    # otherwise the crash is traded for the quieter bug next door.
    provider = FakeProvider(
        responses=[
            _resp([ToolUseBlock(id="u1", name="read_file", input="a string")], "tool_use"),
            _resp([TextBlock(text="claimed success")], "end_turn"),
        ]
    )
    worker = AgenticWorker({"m1": provider}, CostMeter())

    with pytest.raises(CapabilityUnavailableError, match="every call returned an error"):
        await worker.run(
            _req(),
            "m1",
            {"read_file": _RecordingTool("read_file")},
            required_tools=frozenset({"read_file"}),
        )


class _RefusingTool:
    """A tool that runs but refuses the job — the shape a policy denial, a bad
    argument or an I/O failure takes on every built-in tool."""

    def __init__(self, name: str = "read_file") -> None:
        self.name = name
        self.spec = ToolSpec(name=name, description="x", input_schema={"type": "object"})
        self.calls = 0

    async def run(self, args: dict) -> str:
        self.calls += 1
        return "error: path escapes allowed root: '../../etc/passwd'"


class _RefusesOnceThenWorks:
    """First call is denied, the second succeeds — an ordinary self-correction."""

    def __init__(self, name: str = "read_file") -> None:
        self.name = name
        self.spec = ToolSpec(name=name, description="x", input_schema={"type": "object"})
        self.calls = 0

    async def run(self, args: dict) -> str:
        self.calls += 1
        if self.calls == 1:
            return "error: not a file: 'typo.txt'"
        return "the file said 42"


@pytest.mark.asyncio
async def test_a_required_tool_that_only_errored_does_not_satisfy_the_requirement() -> None:
    # required_tools is how a planner says a task genuinely NEEDS a capability.
    # Counting a denied, malformed or failed call as having used it lets a task that
    # required trusted file evidence report success without ever obtaining any.
    tool = _RefusingTool()
    provider = FakeProvider(
        responses=[
            _resp(
                [ToolUseBlock(id="u1", name="read_file", input={"path": "../../etc/passwd"})],
                "tool_use",
            ),
            _resp([TextBlock(text="Per the file, the answer is 42.")], "end_turn"),
        ]
    )
    worker = AgenticWorker({"m1": provider}, CostMeter())

    with pytest.raises(CapabilityUnavailableError, match="every call returned an error"):
        await worker.run(_req(), "m1", {"read_file": tool}, required_tools=frozenset({"read_file"}))
    assert tool.calls == 1


@pytest.mark.asyncio
async def test_a_requirement_never_invoked_still_says_so() -> None:
    # The two failures need different words: one model never tried, the other tried
    # and was refused. A single message for both loses the only useful distinction.
    provider = FakeProvider(responses=[_resp([TextBlock(text="claimed success")], "end_turn")])
    worker = AgenticWorker({"m1": provider}, CostMeter())

    with pytest.raises(CapabilityUnavailableError, match="never invoked"):
        await worker.run(
            _req(),
            "m1",
            {"read_file": _RefusingTool()},
            required_tools=frozenset({"read_file"}),
        )


@pytest.mark.asyncio
async def test_a_required_tool_that_recovers_after_an_error_is_satisfied() -> None:
    # The boundary of the change: refusing to count a FAILED call must not refuse to
    # count the successful retry that follows it.
    tool = _RefusesOnceThenWorks()
    provider = FakeProvider(
        responses=[
            _resp(
                [ToolUseBlock(id="u1", name="read_file", input={"path": "typo.txt"})], "tool_use"
            ),
            _resp(
                [ToolUseBlock(id="u2", name="read_file", input={"path": "real.txt"})], "tool_use"
            ),
            _resp([TextBlock(text="The file says 42.")], "end_turn"),
        ]
    )
    worker = AgenticWorker({"m1": provider}, CostMeter())

    result = await worker.run(
        _req(), "m1", {"read_file": tool}, required_tools=frozenset({"read_file"})
    )

    assert result.final_text == "The file says 42."
    assert result.tools_used == ("read_file",)


@pytest.mark.asyncio
async def test_a_second_nudge_is_given_before_abandoning_the_run() -> None:
    # The nudge demonstrably rescues runs (observed live on csv_stats and json_flatten:
    # repeat -> nudge -> correct final answer). Killing the run after a single nudge
    # threw away that recovery: 17 of 24 agentic failures at max_iters=16 came from this
    # guard, not from the model running out of room.
    tool = _StuckTool()
    provider = FakeProvider(
        responses=[
            _same_tool_call(),
            _same_tool_call(),  # repeat -> first nudge
            _same_tool_call(),  # still stuck -> second, firmer nudge
            _resp([TextBlock(text="recovered on the second warning")], "end_turn"),
        ]
    )
    worker = AgenticWorker({"m1": provider}, CostMeter(), max_iters=12)

    result = await worker.run(_req(), "m1", {"run_python": tool})

    assert result.final_text == "recovered on the second warning"


@pytest.mark.asyncio
async def test_a_model_that_ignores_every_nudge_is_still_stopped_early() -> None:
    tool = _StuckTool()
    provider = FakeProvider(responses=[_same_tool_call() for _ in range(20)])
    worker = AgenticWorker({"m1": provider}, CostMeter(), max_iters=20)

    with pytest.raises(_PE, match="no progress"):
        await worker.run(_req(), "m1", {"run_python": tool})

    # Bounded: a few identical calls, not the full budget.
    assert len(tool.calls) <= 5, f"burned {len(tool.calls)} identical calls"

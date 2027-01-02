from __future__ import annotations

import asyncio

import pytest
from webui._demo import demo_runtime_factory
from webui.runner import stream_events


@pytest.mark.asyncio
async def test_default_web_run_emits_no_stage_events() -> None:
    """One call has no plan, no workers and no synthesis to report progress on."""
    events = [ev async for ev in stream_events(demo_runtime_factory()(), "demo goal")]

    assert {e["type"] for e in events} == {"phase", "result"}
    result = events[-1]
    assert result["type"] == "result"
    assert result["status"] == "success"
    assert "Python concurrency" in result["final"]
    assert "".join(e["text"] for e in events if e["type"] == "phase") == result["final"]
    assert list(result["routing_decisions"]) == ["__direct__"]


@pytest.mark.asyncio
async def test_stream_events_emits_plan_workers_and_result() -> None:
    make = demo_runtime_factory()
    events = [ev async for ev in stream_events(make(), "demo goal", orchestrate=True)]

    types = [e["type"] for e in events]
    assert "phase" in types  # planning + synthesis streamed via on_text
    assert "worker" in types  # parallel workers streamed via on_worker_text

    worker_tasks = {e["task"] for e in events if e["type"] == "worker"}
    assert worker_tasks == {"research", "outline", "compose"}  # the demo DAG

    result = next(e for e in events if e["type"] == "result")
    assert result["status"] == "success"
    assert result["final"]  # synthesized answer present
    assert "Python concurrency" in result["final"]
    assert "Artifacts:" not in result["final"]  # never expose echo/scaffolding as value
    assert "cost_usd" in result and "duration_ms" in result
    assert "subscription_calls" in result
    assert result["routing_decisions"]
    assert events[-1]["type"] == "result"  # terminal event is last


@pytest.mark.asyncio
async def test_stream_events_surfaces_error() -> None:
    class _Boom:
        async def aanswer(self, goal, on_text=None):
            raise RuntimeError("kaboom")

    events = [ev async for ev in stream_events(_Boom(), "g")]
    assert events == [{"type": "error", "message": "RuntimeError: kaboom"}]


@pytest.mark.asyncio
async def test_closing_stream_cancels_expensive_runtime() -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    class _Slow:
        async def aanswer(self, goal, on_text=None):
            assert on_text is not None
            on_text("started")
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

    stream = stream_events(_Slow(), "g")
    assert await anext(stream) == {"type": "phase", "text": "started"}
    await started.wait()
    await stream.aclose()

    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_an_empty_text_is_not_sent_to_the_browser() -> None:
    """With each piece of a second answer, Volante only asks whether to go on."""
    from volante.types import RunResult

    class _Corrected:
        async def aanswer(self, goal, on_text=None):
            on_text("first")
            for _ in range(1000):
                on_text("")
            return RunResult(
                status="success", final="second", partial_artifacts={}, failed_task=None
            )

    events = [ev async for ev in stream_events(_Corrected(), "g")]

    assert [e["type"] for e in events] == ["phase", "result"]


@pytest.mark.asyncio
async def test_result_event_carries_the_estimate_flag() -> None:
    # The browser can only mark inferred amounts if the terminal event ships the flag.
    make = demo_runtime_factory()
    events = [ev async for ev in stream_events(make(), "demo goal")]
    result = next(e for e in events if e["type"] == "result")
    assert "cost_estimated" in result
    assert isinstance(result["cost_estimated"], bool)


@pytest.mark.asyncio
async def test_result_event_carries_checks_or_none() -> None:
    """Verification is opt-in; when it ran, its report must survive to the browser —
    a paid-for report thrown away on the wire is the same bug as dropping it in the
    console. When it did not run, the field is present and null so a consumer can
    tell 'unverified' from 'missing data'."""
    from volante.types import RunResult
    from volante.verify import CheckReport

    class _Verified:
        async def aanswer(self, goal, on_text=None):
            return RunResult(
                status="success",
                final="answer",
                partial_artifacts={},
                failed_task=None,
                checks=CheckReport(total=4, failed=[("src", "boom")]),
            )

    events = [ev async for ev in stream_events(_Verified(), "g")]
    result = next(e for e in events if e["type"] == "result")
    assert result["checks"] == {
        "ran": True,
        "total": 4,
        "failed": [["src", "boom"]],
        "error": None,
        "all_passed": False,
        "summary": "3/4 derived checks passed",
    }

    make = demo_runtime_factory()
    events = [ev async for ev in stream_events(make(), "demo goal")]
    result = next(e for e in events if e["type"] == "result")
    assert result["checks"] is None


@pytest.mark.asyncio
async def test_result_event_carries_the_text_of_an_unfinished_answer() -> None:
    """The page could only show what had streamed: every model's attempt, run together."""
    from volante.types import RunResult

    class _CutOff:
        async def aanswer(self, goal, on_text=None):
            return RunResult(
                status="failed",
                final=None,
                partial_artifacts={"direct": "half an ans"},
                failed_task="direct",
            )

    (result,) = [ev async for ev in stream_events(_CutOff(), "g")]
    assert result["partial_text"] == "half an ans"

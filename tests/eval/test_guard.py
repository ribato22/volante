"""The gate every paid call of a measurement goes through: retries, the cap, lost calls."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest
from eval.guard import Guard

from eval import guard as guard_module
from volante.providers.base import ProviderError
from volante.registry import Registry
from volante.types import (
    CanonicalRequest,
    CanonicalResponse,
    ModelInfo,
    TextBlock,
    Usage,
    text,
)

MODEL = "m"
CALL_USD = 1000 / 1000 * 0.002 + 1000 / 1000 * 0.010  # one answer from _Scripted


class _Scripted:
    """Raises each error in turn, then answers. Counts what really reached the provider."""

    name = "scripted"

    def __init__(self, *errors: Exception, hang: bool = False, stops: tuple[str, ...] = ()) -> None:
        self._errors = list(errors)
        self._hang = hang
        self._stops = list(stops)
        self.calls = 0
        self.requests: list[CanonicalRequest] = []

    async def complete(self, req: CanonicalRequest) -> CanonicalResponse:
        raise AssertionError("an unstreamed call is silent until its answer is finished")

    async def stream(self, req: CanonicalRequest, on_text) -> CanonicalResponse:
        self.calls += 1
        self.requests.append(req)
        if self._errors:
            raise self._errors.pop(0)
        if self._hang:
            await asyncio.sleep(60)
        assert not on_text("ok"), "a true value would stop the answer early"
        stop = self._stops.pop(0) if self._stops else "end_turn"
        return CanonicalResponse([TextBlock("ok")], Usage(1000, 1000), "m-20261015", stop, 1)


def _guarded(inner: _Scripted, **kwargs):
    info = ModelInfo(MODEL, "anthropic", {"coding"}, 200_000, 4_096, True, 0.002, 0.010)
    guard = Guard(Registry([info]), **kwargs)
    return guard, guard.wrap({MODEL: inner})[MODEL]


def _req() -> CanonicalRequest:
    return CanonicalRequest(messages=[text("user", "hi")], max_tokens=10)


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(guard_module, "RETRY_WAITS_S", (0.0, 0.0))


def _overloaded() -> ProviderError:
    return ProviderError("Overloaded", retryable=True, status=529)


async def test_a_short_outage_leaves_no_trace_in_the_result() -> None:
    inner = _Scripted(_overloaded(), _overloaded())
    guard, provider = _guarded(inner)

    await provider.complete(_req())

    assert inner.calls == 3
    assert guard.lost == []
    assert guard.spent_usd == pytest.approx(CALL_USD)
    assert guard.reported_models == {"m-20261015"}


async def test_an_outage_that_outlasts_the_retries_is_reported_as_lost() -> None:
    guard, provider = _guarded(_Scripted(*(_overloaded() for _ in range(3))))

    with pytest.raises(ProviderError, match="Overloaded"):
        await provider.complete(_req())

    assert guard.lost == ["Overloaded"]
    assert guard.stopped is None, "the provider may be back for the next goal"


async def test_the_cap_refuses_the_next_call_without_sending_it() -> None:
    inner = _Scripted()
    guard, provider = _guarded(inner, max_usd=1.5 * CALL_USD)
    await provider.complete(_req())
    await provider.complete(_req())

    with pytest.raises(ProviderError, match="cost cap"):
        await provider.complete(_req())

    assert inner.calls == 2
    assert guard.lost and "cost cap" in guard.lost[0]


async def test_an_empty_account_stops_every_later_call() -> None:
    inner = _Scripted(ProviderError("credit balance", retryable=False, quota_exhausted=True))
    guard, provider = _guarded(inner)

    for _ in range(2):
        with pytest.raises(ProviderError, match="credit balance"):
            await provider.complete(_req())

    assert inner.calls == 1


async def test_a_call_cut_off_by_the_runtime_is_counted_but_not_lost() -> None:
    """The engine's own time limit is its behaviour, so it stays in the score."""
    guard, provider = _guarded(_Scripted(hang=True))

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(provider.complete(_req()), timeout=0.01)

    assert guard.cut_off == 1
    assert guard.lost == []


async def test_a_call_cut_off_during_an_outage_is_lost() -> None:
    guard, provider = _guarded(_Scripted(_overloaded(), hang=True))

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(provider.complete(_req()), timeout=0.05)

    assert guard.lost == ["Overloaded"]


async def test_every_call_is_sent_at_one_temperature() -> None:
    """The engine plans at 0 and works at 0.7, and the other arms asked at 0. A model that
    takes the value would then be compared with itself at another temperature."""
    inner = _Scripted()
    _, provider = _guarded(inner)

    for asked in (0.0, 0.7):
        await provider.complete(replace(_req(), temperature=asked))

    assert [req.temperature for req in inner.requests] == [1.0, 1.0]


@pytest.mark.parametrize("stop", ["network_error", "unknown"])
async def test_an_answer_that_the_connection_cut_short_is_asked_for_again(stop: str) -> None:
    """`network_error` is how Z.ai ends one; `unknown` is a stream that ended without a reason."""
    inner = _Scripted(stops=(stop,))
    guard, provider = _guarded(inner)

    resp = await provider.complete(_req())

    assert resp.stop_reason == "end_turn"
    assert guard.lost == []
    assert guard.spent_usd == pytest.approx(2 * CALL_USD), "the broken answer was billed too"


async def test_an_answer_that_is_cut_short_every_time_is_lost() -> None:
    guard, provider = _guarded(_Scripted(stops=("network_error",) * 3))

    with pytest.raises(ProviderError, match="network_error"):
        await provider.complete(_req())

    assert len(guard.lost) == 1


async def test_a_call_that_ended_without_usage_is_counted() -> None:
    """A broken connection can come after minutes of paid thinking, and the bill does not show
    here. An error with a status came before the answer."""
    broken = ProviderError("Connection error.", retryable=True)
    guard, provider = _guarded(_Scripted(broken, _overloaded()))

    await provider.complete(_req())

    assert guard.broken == 1
    assert guard.cut_off == 0
    assert guard.spent_usd == pytest.approx(CALL_USD)


@pytest.mark.parametrize("stop", ["max_tokens", "sensitive", "refusal"])
async def test_an_answer_that_the_model_ended_is_kept(stop: str) -> None:
    inner = _Scripted(stops=(stop,))
    guard, provider = _guarded(inner)

    assert (await provider.complete(_req())).stop_reason == stop
    assert inner.calls == 1
    assert guard.lost == []

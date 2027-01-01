"""What every paid call of a measurement goes through: one retry policy and one cost cap.

The three arms share a model, but each met an outage in its own way. The baseline arm had
no retry, so one 429 ended the suite with a traceback and lost every result already paid
for. The agentic arm was scored 0.0. The Runtime gave up within seconds and was scored 0.0
too. An outage read as a capability gap. Here it is waited out, and what cannot be waited
out is reported as lost, never scored.
"""

from __future__ import annotations

import asyncio
import math

from volante.cost import CostMeter
from volante.providers.base import LLMProvider, OnText, ProviderError, call_provider
from volante.registry import Registry
from volante.types import CanonicalRequest, CanonicalResponse

# Limits are per minute, so the waits together outlast one.
RETRY_WAITS_S: tuple[float, ...] = (2.0, 8.0, 30.0, 60.0, 60.0)


class Guard:
    """What a measurement has spent, and what it could not measure."""

    def __init__(self, registry: Registry, max_usd: float = math.inf) -> None:
        self.max_usd = max_usd
        # Why no further call may be sent: the cap, or an account that cannot pay.
        self.stopped: str | None = None
        # One entry for each call that has failed and not succeeded since. The caller clears
        # it before a comparison and discards the comparison when it is not empty after.
        self.lost: list[str] = []
        # Calls the Runtime's own time limit ended. Billed, but no usage came back, so they
        # are missing from spent_usd.
        self.cut_off = 0
        # The exact model versions that answered.
        self.reported_models: set[str] = set()
        self._registry = registry
        self._meter = CostMeter()

    @property
    def spent_usd(self) -> float:
        return self._meter.cost_usd(self._registry)

    def wrap(self, providers: dict[str, LLMProvider]) -> dict[str, LLMProvider]:
        return {model_id: _Guarded(p, model_id, self) for model_id, p in providers.items()}

    def _refuse_if_stopped(self) -> None:
        if self.stopped is None and self.spent_usd >= self.max_usd:
            self.stopped = f"cost cap reached: ${self.spent_usd:.2f} of ${self.max_usd:.2f}"
        if self.stopped is not None:
            self.lost.append(self.stopped)
            raise ProviderError(self.stopped, retryable=False)


class _Guarded:
    def __init__(self, inner: LLMProvider, model_id: str, guard: Guard) -> None:
        self.name = inner.name
        self._inner = inner
        self._model_id = model_id
        self._guard = guard

    async def complete(self, req: CanonicalRequest) -> CanonicalResponse:
        return await self._call(req, None)

    async def stream(self, req: CanonicalRequest, on_text: OnText) -> CanonicalResponse:
        return await self._call(req, on_text)

    async def _call(self, req: CanonicalRequest, on_text: OnText | None) -> CanonicalResponse:
        guard = self._guard
        waits = iter(RETRY_WAITS_S)
        failure: str | None = None
        while True:
            guard._refuse_if_stopped()
            try:
                resp = await call_provider(self._inner, req, on_text)
            except asyncio.CancelledError:
                guard.cut_off += 1
                raise
            except ProviderError as exc:
                if failure is None:
                    failure = str(exc)
                    guard.lost.append(failure)
                if exc.quota_exhausted or exc.provider_unavailable or exc.candidate_unavailable:
                    guard.stopped = str(exc)
                wait = next(waits, None) if exc.retryable else None
                if wait is None:
                    raise
                await asyncio.sleep(wait)
                continue
            if failure is not None:
                guard.lost.remove(failure)
            guard._meter.add(self._model_id, resp.usage, cost_usd=resp.cost_usd)
            guard.reported_models.add(resp.model)
            return resp

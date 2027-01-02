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
from dataclasses import replace

from volante.cost import CostMeter
from volante.providers.base import LLMProvider, OnText, ProviderError
from volante.registry import Registry
from volante.types import CanonicalRequest, CanonicalResponse

# Limits are per minute, so the waits together outlast one.
RETRY_WAITS_S: tuple[float, ...] = (2.0, 8.0, 30.0, 60.0, 60.0)

# The engine plans at 0 and works at 0.7, and the other two arms ask at 0. One value for every
# call leaves the structure as the difference between the arms. 1 is what providers default to,
# and the only value that some models take.
TEMPERATURE = 1.0

# An answer that the connection ended, not the model: how Z.ai says so, and a stream that
# ended without a reason.
_CUT_SHORT = frozenset({"network_error", "unknown"})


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
        # Calls that ended in an error without an HTTP status: the connection broke, perhaps
        # after minutes of thinking. Whether they are billed is not known here.
        self.broken = 0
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
        # Streamed although nobody reads the deltas: an unstreamed answer is silent until it is
        # finished, so a long one cannot be told from a dead connection.
        return await self.stream(req, lambda _delta: None)

    async def stream(self, req: CanonicalRequest, on_text: OnText) -> CanonicalResponse:
        guard = self._guard
        req = replace(req, temperature=TEMPERATURE)
        waits = iter(RETRY_WAITS_S)
        failure: str | None = None
        while True:
            guard._refuse_if_stopped()
            try:
                resp = await self._inner.stream(req, on_text)
            except asyncio.CancelledError:
                guard.cut_off += 1
                raise
            except ProviderError as exc:
                error = exc
                guard.broken += exc.status is None
            else:
                guard._meter.add(self._model_id, resp.usage, cost_usd=resp.cost_usd)
                if resp.stop_reason not in _CUT_SHORT:
                    if failure is not None:
                        guard.lost.remove(failure)
                    guard.reported_models.add(resp.model)
                    return resp
                error = ProviderError(f"answer cut short: {resp.stop_reason}", retryable=True)
            if failure is None:
                failure = str(error)
                guard.lost.append(failure)
            if error.quota_exhausted or error.provider_unavailable or error.candidate_unavailable:
                guard.stopped = str(error)
            wait = next(waits, None) if error.retryable else None
            if wait is None:
                raise error
            await asyncio.sleep(wait)

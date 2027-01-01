"""Answer the goal in ONE call, with the router still choosing the model.

Volante has always planned, decomposed, executed and synthesised — and its own eval
says that does not pay. Across the nine-goal suite orchestration ties a single call
(0.997 against 0.993, both at the ceiling) for 7.7x the money; on the goal built to give
decomposition headroom the reproduced difference is -0.021; and in the regime where a
single response physically cannot fit the answer, orchestration ties at best. Meanwhile
the largest measured lever by a factor of three is not decomposition at all — it is
WHICH MODEL answers: +0.462 moving from gpt-4o-mini to gpt-4o on the same goal.

So this keeps the part that pays and drops the part that does not. The router still does
its job: hard capabilities are enforced, the eligible models are ranked on metadata and
evaluation evidence, and the decision is recorded. Then the chosen model answers, once.

It is not a lesser mode for easy goals. It is the shape the measurements support, and
orchestration remains available for the work that genuinely needs a tool loop — which a
single call cannot do at all, and which is the one thing this path gives up.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Awaitable, Callable, Collection
from typing import Any

from volante.blackboard import Blackboard
from volante.breaker import BREAKER, note_failure, note_success
from volante.cost import CostMeter
from volante.projector import Projector
from volante.providers.base import (
    EmptyOutputError,
    LLMProvider,
    ProviderError,
    call_provider,
    ensure_complete_response,
)
from volante.registry import Registry
from volante.router import Router
from volante.types import RunResult, Task, TextBlock, validate_goal

# The goal becomes one task so the router sees what it always sees. `medium` rather
# than a guess: the planner's own difficulty labels were measured and carry no signal
# — they give a goal where decomposition is worth +0.289 the same profile as one a
# single call already aces — so inventing a difficulty here would be inventing evidence.
_DIRECT_TASK_TYPE = "code"
_DIRECT_DIFFICULTY = "medium"


async def answer_directly(
    goal: str,
    router: Router,
    projector: Projector,
    providers: dict[str, LLMProvider],
    registry: Registry,
    cost_meter: CostMeter,
    *,
    call_timeout: float = 120.0,
    on_text: Any = None,
    verify: Callable[[str, str, str], Awaitable[Any]] | None = None,
    before_call: Callable[[str], None] | None = None,
    model_ids: Collection[str] | None = None,
) -> RunResult:
    """Route the goal, call the chosen model once, return the same RunResult shape.

    The RunResult contract is unchanged on purpose: the CLI, MCP server, Web UI and
    library callers already read it, and a second result type would make the two paths
    diverge exactly where a user compares them.

    ``verify`` (optional) is awaited once after a successful answer as
    ``await verify(goal, final, run_id)``, mirroring the Runtime's opt-in detector. The
    direct path never lets the detector fail a good run: any error it raises is
    swallowed and reported as no checks.

    ``before_call`` (optional) sees each model id before it is called and refuses the
    attempt by raising ``ProviderError``. ``Runtime.aanswer``, the entry point every
    surface uses, counts and caps subscription calls with it.

    ``model_ids`` (optional) restricts the run, failover included, to those models.
    Raises ``NoEligibleModelError`` before any call when no allowed model can take the goal.
    """
    validate_goal(goal)
    started = time.perf_counter()
    run_id = uuid.uuid4().hex
    task = Task(
        id="direct",
        description=goal,
        type=_DIRECT_TASK_TYPE,
        mode="one_shot",
        difficulty=_DIRECT_DIFFICULTY,
    )
    decision = router.route_decision(task, model_ids=model_ids)
    trace: dict[str, Any] = {
        **decision.to_trace(),
        "executed_model_id": None,
        "fallback_events": [],
    }

    last_error: Exception | None = None
    for model_id in decision.ranked_model_ids:
        if model_id not in providers:
            continue
        # Circuit-breaker gate: a model in a known outage is not probed again,
        # and the fallback trace explains why the next-ranked model answered.
        if BREAKER.is_open(model_id):
            state = BREAKER.status(model_id)
            trace["fallback_events"].append(
                {
                    "model_id": model_id,
                    "reason": "circuit_open",
                    "message": (
                        f"{state['consecutive_failures']} consecutive failures; "
                        "skipped until the cooldown expires"
                    ),
                }
            )
            continue
        req = projector.project(task, model_id, Blackboard(goal, [task]))
        req.run_id = run_id
        req.task_id = task.id
        try:
            if before_call is not None:
                before_call(model_id)
            resp = await call_provider(providers[model_id], req, on_text)
            note_success(model_id)
        except (ProviderError, TimeoutError) as exc:
            last_error = exc
            note_failure(model_id, exc)
            trace["fallback_events"].append(
                {"model_id": model_id, "reason": "provider_unavailable", "message": str(exc)}
            )
            continue
        cost_meter.add(model_id, resp.usage, cost_usd=resp.cost_usd)
        ensure_complete_response(resp, phase="direct")
        final = "".join(b.text for b in resp.content if isinstance(b, TextBlock))
        if not final.strip():
            # Same rule as every other phase: a blank completion is a candidate
            # failure, not an answer, so the next ranked model gets a turn.
            last_error = EmptyOutputError(phase="direct model")
            trace["fallback_events"].append(
                {"model_id": model_id, "reason": "invalid_output", "message": str(last_error)}
            )
            continue
        trace["executed_model_id"] = model_id
        checks = None
        if verify is not None:
            try:
                checks = await verify(goal, final, run_id)
            except Exception:  # noqa: BLE001 - a broken detector must not fail a good run
                checks = None
        # Close out AFTER verification: the detector may have consumed tokens of its
        # own, and the dollar figures must tell the truth.
        billed, credit = cost_meter.costs_usd(registry)
        return RunResult(
            status="success",
            final=final,
            partial_artifacts={"direct": final},
            failed_task=None,
            usage_total=cost_meter.totals(),
            cost_usd=billed + credit,
            duration_ms=int((time.perf_counter() - started) * 1000),
            billed_usd=billed,
            credit_usd=credit,
            checks=checks,
            routing_decisions={"__direct__": trace},
            cost_estimated=cost_meter.has_estimated(),
        )

    billed, credit = cost_meter.costs_usd(registry)
    return RunResult(
        status="failed",
        final=None,
        partial_artifacts={},
        failed_task="direct",
        usage_total=cost_meter.totals(),
        cost_usd=billed + credit,
        duration_ms=int((time.perf_counter() - started) * 1000),
        billed_usd=billed,
        credit_usd=credit,
        error_code=getattr(last_error, "error_code", "provider_error"),
        error_message=f"{type(last_error).__name__}: {last_error}"
        if last_error
        else "no configured model could answer",
        routing_decisions={"__direct__": trace},
        cost_estimated=cost_meter.has_estimated(),
    )

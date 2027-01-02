from __future__ import annotations

import asyncio
import logging
import os
import random
import shutil
import time
import uuid
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any

from volante.agent import AgenticWorker
from volante.blackboard import Blackboard
from volante.breaker import BREAKER, note_failure, note_success
from volante.cost import CostMeter
from volante.direct import answer_directly
from volante.projector import PHASE_MAX_OUTPUT_TOKENS, PHASE_TIMEOUT_S, Projector
from volante.providers.base import (
    EmptyOutputError,
    IncompleteOutputError,
    LLMProvider,
    ProviderError,
    fallback_reason,
)
from volante.registry import Registry
from volante.router import NoEligibleModelError, Router
from volante.supervisor import Supervisor, validate_plan
from volante.synthesizer import SynthesisStrategy, Synthesizer
from volante.tools.base import ToolRegistry
from volante.tools.run_python import RunPythonTool
from volante.tools.sandbox import Sandbox, sandbox_for
from volante.types import (
    TASK_TOOL_NAMES,
    CanonicalRequest,
    CapabilityUnavailableError,
    ContentBlock,
    Entry,
    InvalidGoalError,
    RunResult,
    Task,
    TextBlock,
    effective_required_tools,
    validate_goal,
)
from volante.worker import Worker

logger = logging.getLogger(__name__)

# billing that counts as subscription quota (not cash) for the per-run guard.
_SUBSCRIPTION_BILLING = frozenset({"plan_included", "plan_credit"})


def _safe_task_workspace(runs_dir: Path, run_id: str, task_id: str) -> Path:
    """Resolve a task workspace and prove it remains below this run's root."""

    run_root = (runs_dir / run_id).resolve()
    candidate = (run_root / task_id).resolve()
    try:
        relative = candidate.relative_to(run_root)
    except ValueError as exc:
        raise ValueError(
            f"unsafe task workspace for task {task_id!r}: path escapes run root"
        ) from exc
    if not relative.parts:
        raise ValueError(f"unsafe task workspace for task {task_id!r}: path equals run root")
    return candidate


def _text_of(content: list[ContentBlock]) -> str:
    return "".join(b.text for b in content if isinstance(b, TextBlock))


def _task_cb(
    on_worker_text: Callable[[str, str], object] | None, task_id: str
) -> Callable[[str], object] | None:
    """Wrap `on_worker_text(task_id, delta)` into a labelled `on_text(delta)`, so
    consumers can demultiplex parallel worker streams per task. None -> None (no
    streaming). The return value is passed through (truthy = early-stop, consistent
    with the on_text contract). Caveat: like other retrying streams, a retryable
    failure mid-stream will re-emit partial text (see AgenticWorker)."""
    if on_worker_text is None:
        return None

    def cb(delta: str) -> object:
        return on_worker_text(task_id, delta)

    return cb


class Runtime:
    def __init__(
        self,
        supervisor: Supervisor,
        router: Router,
        projector: Projector,
        worker: Worker,
        synthesizer: SynthesisStrategy,
        registry: Registry,
        cost_meter: CostMeter,
        max_retries: int = 2,
        call_timeout: float = PHASE_TIMEOUT_S,
        fan_out: int = 3,
        agentic_worker: AgenticWorker | None = None,
        sandbox_factory: Callable[[Path], Sandbox] | None = None,
        runs_dir: Path | None = None,
        agentic_timeout: float = PHASE_TIMEOUT_S,
        tools_factory: Callable[[Path], ToolRegistry] | None = None,
        verify_answer: bool = False,
        planning_timeout: float = PHASE_TIMEOUT_S,
        synthesis_timeout: float = PHASE_TIMEOUT_S,
        initial_subscription_calls: int = 0,
        available_tool_names: set[str] | None = None,
        phase_providers: dict[str, LLMProvider] | None = None,
        planning_model_ids: list[str] | None = None,
        synthesis_model_ids: list[str] | None = None,
        capability_notice: str | None = None,
    ) -> None:
        for name, value in (
            ("call_timeout", call_timeout),
            ("agentic_timeout", agentic_timeout),
            ("planning_timeout", planning_timeout),
            ("synthesis_timeout", synthesis_timeout),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if isinstance(fan_out, bool) or not isinstance(fan_out, int) or fan_out < 1:
            raise ValueError("fan_out must be a positive integer")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        if (
            isinstance(initial_subscription_calls, bool)
            or not isinstance(initial_subscription_calls, int)
            or initial_subscription_calls < 0
        ):
            raise ValueError("initial_subscription_calls must be a non-negative integer")
        self.supervisor = supervisor
        self.router = router
        self.projector = projector
        self.worker = worker
        self.synthesizer = synthesizer
        self.registry = registry
        self.cost_meter = cost_meter
        self.max_retries = max_retries
        self.call_timeout = call_timeout
        self.fan_out = fan_out
        self.agentic_worker = agentic_worker
        self.sandbox_factory = sandbox_factory
        self.runs_dir = Path(runs_dir) if runs_dir is not None else Path(".runs")
        self.agentic_timeout = agentic_timeout
        self.tools_factory = tools_factory
        # Off by default. It costs one extra model call and a sandbox run, and a
        # check can be wrong about a correct answer — a cost and a noise level the
        # caller should opt into knowingly rather than inherit.
        self.verify_answer = verify_answer
        self.planning_timeout = planning_timeout
        self.synthesis_timeout = synthesis_timeout
        self._sub_cap = 16
        self._initial_subscription_calls = initial_subscription_calls
        self._sub_calls = initial_subscription_calls
        if available_tool_names is None:
            # Default to what will ACTUALLY exist. Advertising run_python while the
            # sandbox policy would refuse to build it makes the planner spend a call on
            # a task that can only fail; the probe behind this is cached per process.
            from volante.tools.sandbox import resolve_sandbox_mode

            mode, _ = resolve_sandbox_mode()
            normalized_tool_names = set() if mode == "unavailable" else {"run_python"}
        else:
            normalized_tool_names = set(available_tool_names)
        if any(not isinstance(name, str) for name in normalized_tool_names):
            raise ValueError("available_tool_names must contain only strings")
        unknown_tool_names = normalized_tool_names - TASK_TOOL_NAMES
        if unknown_tool_names:
            raise ValueError(
                f"available_tool_names contains unsupported tools: {sorted(unknown_tool_names)}"
            )
        self.available_tool_names = normalized_tool_names
        # Carried into every RunResult so a degraded run is visible in-band.
        self.capability_notice = capability_notice
        self._answer_notice: str | None = None
        self._task_errors: dict[str, tuple[str, str]] = {}
        self._routing_decisions: dict[str, dict[str, Any]] = {}
        self._agentic_has_physical_gate = False
        # A Runtime executes exactly one goal (see aexecute): Supervisor.plan is
        # non-re-entrant and the accounting/trace state below is per-run.
        self._used = False
        self._phase_providers = dict(phase_providers or {})
        self._planning_model_ids = self._validate_phase_models(
            "planning_model_ids", planning_model_ids
        )
        self._synthesis_model_ids = self._validate_phase_models(
            "synthesis_model_ids", synthesis_model_ids
        )
        if (self._planning_model_ids or self._synthesis_model_ids) and not self._phase_providers:
            raise ValueError(
                "phase_providers is required when phase fallback models are configured"
            )
        for name, component, model_ids in (
            ("planning_model_ids", self.supervisor, self._planning_model_ids),
            ("synthesis_model_ids", self.synthesizer, self._synthesis_model_ids),
        ):
            component_model_id = getattr(component, "_model_id", None)
            if (
                model_ids
                and isinstance(component_model_id, str)
                and component_model_id != model_ids[0]
            ):
                raise ValueError(
                    f"{name}[0] must match the primary component model {component_model_id!r}"
                )

    def _validate_phase_models(
        self,
        name: str,
        model_ids: list[str] | None,
    ) -> tuple[str, ...]:
        if model_ids is None:
            return ()
        if not isinstance(model_ids, list) or not model_ids:
            raise ValueError(f"{name} must be a non-empty list")
        if any(not isinstance(model_id, str) or not model_id for model_id in model_ids):
            raise ValueError(f"{name} must contain non-empty strings")
        if len(model_ids) != len(set(model_ids)):
            raise ValueError(f"{name} must not contain duplicate model ids")
        for model_id in model_ids:
            try:
                self.registry.get(model_id)
            except ValueError as exc:
                raise ValueError(f"{name} contains {model_id!r}: {exc}") from exc
            if model_id not in self._phase_providers:
                raise ValueError(f"{name} contains {model_id!r} without a configured provider")
        return tuple(model_ids)

    def _before_model_call(self, model_id: str) -> None:
        """Atomically reserve one physical subscription-provider attempt.

        The callback is synchronous by design: no await can interleave the
        check/increment pair while parallel tasks share this per-run counter.
        Direct/card calls pass through without consuming the subscription pool.
        """

        if not self._is_subscription(model_id):
            return
        if self._sub_calls >= self._sub_cap:
            raise ProviderError(
                f"subscription cap {self._sub_cap} reached ({self._sub_calls} physical calls)",
                retryable=False,
                quota_exhausted=True,
            )
        self._sub_calls += 1

    def _configure_model_component(
        self,
        component: object,
        model_id: str,
        *,
        planning: bool,
    ) -> None:
        setter = getattr(component, "set_call_gate", None)
        if callable(setter):
            setter(self._before_model_call)
        limits_setter = getattr(component, "set_model_limits", None)
        if callable(limits_setter):
            model = self.registry.get(model_id)
            limits_setter(
                context_window=model.context_window,
                max_output_tokens=model.max_output_tokens,
            )
        if planning:
            tool_setter = getattr(component, "set_available_tools", None)
            if callable(tool_setter):
                tool_setter(set(self.available_tool_names))

    def _configure_call_controls(self) -> None:
        for component, planning in (
            (self.supervisor, True),
            (self.synthesizer, False),
        ):
            model_id = getattr(component, "_model_id", None)
            if isinstance(model_id, str):
                try:
                    self._configure_model_component(
                        component,
                        model_id,
                        planning=planning,
                    )
                except ValueError:
                    # Custom composition with a Registry that does not know the
                    # component's private model id retains its historical behavior.
                    setter = getattr(component, "set_call_gate", None)
                    if callable(setter):
                        setter(self._before_model_call)
            else:
                setter = getattr(component, "set_call_gate", None)
                if callable(setter):
                    setter(self._before_model_call)
        self._agentic_has_physical_gate = False
        if self.agentic_worker is not None:
            setter = getattr(self.agentic_worker, "set_call_gate", None)
            if callable(setter):
                setter(self._before_model_call)
                self._agentic_has_physical_gate = True

    def _clear_call_controls(self) -> None:
        for component in (self.supervisor, self.synthesizer, self.agentic_worker):
            if component is None:
                continue
            setter = getattr(component, "set_call_gate", None)
            if callable(setter):
                setter(None)
        self._agentic_has_physical_gate = False

    def _initialize_phase_trace(
        self,
        phase: str,
        model_ids: tuple[str, ...],
    ) -> str:
        task_id = f"__{phase}__"
        self._routing_decisions[task_id] = {
            "task_id": task_id,
            "phase": phase,
            "objective": "quality",
            "selected_model_id": model_ids[0],
            "ranked_model_ids": list(model_ids),
            "executed_model_id": None,
            "fallback_events": [],
            "explanation": (
                f"Use configured {phase} primary {model_ids[0]!r}; "
                "fall back in predicted-quality order when that candidate "
                "cannot complete the phase."
            ),
            "caveats": [
                "Phase ordering is a deterministic prediction from configured "
                "metadata/profiles, not an empirical best-model guarantee.",
                "Bootstrap phase fallbacks are limited to deterministic card/API "
                "models; unverified subscription CLI planners are not added.",
            ],
        }
        return task_id

    @staticmethod
    def _phase_fallback_reason(
        error: Exception,
        *,
        phase: str,
    ) -> str | None:
        if phase == "planning" and isinstance(error, InvalidGoalError):
            return "context_unavailable"
        if phase == "planning" and isinstance(error, ValueError):
            return "invalid_plan"
        return fallback_reason(error)

    @staticmethod
    def _phase_attempt_timeout(
        deadline: float,
        candidates_left: int,
    ) -> float:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise TimeoutError("phase deadline exhausted")
        # Reserve a fair share of the total phase deadline for every remaining
        # candidate, so one hung primary cannot consume the entire failover window.
        return remaining / candidates_left

    async def _plan_with_fallback(
        self,
        goal: str,
        on_text: Callable[[str], None] | None,
    ) -> list[Task]:
        if not self._planning_model_ids:
            plan = await asyncio.wait_for(
                self.supervisor.plan(goal, on_text),
                timeout=self.planning_timeout,
            )
            validate_plan(plan)
            return plan

        model_ids = self._planning_model_ids
        trace_id = self._initialize_phase_trace("planning", model_ids)
        deadline = asyncio.get_running_loop().time() + self.planning_timeout
        last_error: Exception | None = None
        for index, model_id in enumerate(model_ids):
            component: Supervisor
            if index == 0:
                component = self.supervisor
            else:
                component = Supervisor(
                    self._phase_providers[model_id],
                    model_id,
                    self.cost_meter,
                )
                self._configure_model_component(
                    component,
                    model_id,
                    planning=True,
                )
            try:
                timeout = self._phase_attempt_timeout(
                    deadline,
                    len(model_ids) - index,
                )
                plan = await asyncio.wait_for(
                    component.plan(goal, on_text),
                    timeout=timeout,
                )
                validate_plan(plan)
            except Exception as error:  # noqa: BLE001 - classified phase failover
                last_error = error
                reason = self._phase_fallback_reason(error, phase="planning")
                if reason is None or index + 1 >= len(model_ids):
                    raise
                self._remember_reroute(
                    trace_id,
                    model_id,
                    reason=reason,
                    message=str(error),
                )
                continue
            finally:
                if index > 0:
                    setter = getattr(component, "set_call_gate", None)
                    if callable(setter):
                        setter(None)
            self._remember_executed_model(trace_id, model_id)
            return plan
        assert last_error is not None
        raise last_error

    async def _synthesize_with_fallback(
        self,
        goal: str,
        bb: Blackboard,
        on_text: Callable[[str], None] | None,
    ) -> str:
        if not self._synthesis_model_ids:
            return await self._synthesize_within(
                self.synthesis_timeout, self.synthesizer, goal, bb, on_text
            )

        model_ids = self._synthesis_model_ids
        trace_id = self._initialize_phase_trace("synthesis", model_ids)
        deadline = asyncio.get_running_loop().time() + self.synthesis_timeout
        last_error: Exception | None = None
        for index, model_id in enumerate(model_ids):
            # Either strategy at index 0; the fallback candidates are always a
            # real Synthesizer, since only a model call can suffer the provider
            # outage this loop exists to survive.
            component: SynthesisStrategy
            if index == 0:
                component = self.synthesizer
            else:
                component = Synthesizer(
                    self._phase_providers[model_id],
                    model_id,
                    self.cost_meter,
                )
                self._configure_model_component(
                    component,
                    model_id,
                    planning=False,
                )
            try:
                timeout = self._phase_attempt_timeout(
                    deadline,
                    len(model_ids) - index,
                )
                final = await self._synthesize_within(timeout, component, goal, bb, on_text)
            except Exception as error:  # noqa: BLE001 - classified phase failover
                last_error = error
                reason = self._phase_fallback_reason(error, phase="synthesis")
                if reason is None or index + 1 >= len(model_ids):
                    raise
                self._remember_reroute(
                    trace_id,
                    model_id,
                    reason=reason,
                    message=str(error),
                )
                continue
            finally:
                if index > 0:
                    setter = getattr(component, "set_call_gate", None)
                    if callable(setter):
                        setter(None)
            self._remember_executed_model(trace_id, model_id)
            return final
        assert last_error is not None
        raise last_error

    async def _synthesize_within(
        self,
        timeout: float,
        component: SynthesisStrategy,
        goal: str,
        bb: Blackboard,
        on_text: Callable[[str], None] | None,
    ) -> str:
        """Synthesize with a time limit that cannot cost an answer which is already complete."""
        try:
            final = await asyncio.wait_for(component.synthesize(goal, bb, on_text), timeout=timeout)
        except TimeoutError:
            answered = getattr(component, "answered", None)
            if answered is None:
                raise
            self._answer_notice = (
                "A Python file in this answer does not parse. Not corrected: the time limit of "
                "synthesis came first."
            )
            return answered
        self._answer_notice = getattr(component, "notice", None)
        return final

    def _remember_task_error(
        self, task_id: str, error: Exception | None, *, code: str | None = None
    ) -> None:
        if error is None:
            self._task_errors[task_id] = (code or "task_failed", "task failed")
            return
        inferred = code
        if inferred is None:
            if isinstance(error, IncompleteOutputError):
                inferred = error.error_code
            elif isinstance(error, CapabilityUnavailableError):
                inferred = "capability_unavailable"
            elif isinstance(error, TimeoutError):
                inferred = "provider_timeout"
            elif isinstance(error, ProviderError) and error.quota_exhausted:
                inferred = "quota_exhausted"
            elif isinstance(error, ProviderError) and error.candidate_unavailable:
                inferred = "candidate_unavailable"
            elif isinstance(error, ProviderError) and error.provider_unavailable:
                inferred = "provider_unavailable"
            elif isinstance(error, ProviderError) and error.retryable:
                # This method is reached only after the runtime's retry policy has
                # been exhausted, so a still-retryable transport/5xx condition is
                # operationally an unavailable provider for this run.
                inferred = "provider_unavailable"
            elif isinstance(error, ProviderError):
                inferred = "provider_error"
            else:
                inferred = "task_error"
        self._task_errors[task_id] = (
            inferred,
            f"{type(error).__name__}: {error}",
        )

    @staticmethod
    def _routing_input_tokens(task: Task, bb: Blackboard) -> int:
        """Estimate untruncated goal/task/dependency context before routing."""

        artifacts = bb.current_artifacts()
        chars = len(bb.goal) + len(task.description) + 512
        for dependency in task.depends_on:
            if dependency in artifacts:
                chars += len(str(artifacts[dependency])) + len(dependency) + 16
        return max(256, (chars + 3) // 4)

    def _remember_executed_model(
        self,
        task_id: str,
        model_id: str,
        *,
        provider_reported_model_id: str | None = None,
    ) -> None:
        decision = self._routing_decisions.get(task_id)
        if decision is not None:
            # ``model_id`` is Volante's canonical registry/provider-map key. Provider
            # responses often report a different wire alias; treating that alias as
            # a reroute makes the audit trace false.
            decision["executed_model_id"] = model_id
            if provider_reported_model_id and provider_reported_model_id != model_id:
                decision["provider_reported_model_id"] = provider_reported_model_id

    def _remember_reroute(
        self,
        task_id: str,
        model_id: str,
        *,
        reason: str,
        message: str,
    ) -> None:
        decision = self._routing_decisions.get(task_id)
        if decision is None:
            return
        events = decision.setdefault("fallback_events", [])
        if isinstance(events, list):
            events.append(
                {
                    "model_id": model_id,
                    "reason": reason,
                    "message": message,
                }
            )

    async def _run_task(
        self,
        task: Task,
        bb: Blackboard,
        run_id: str,
        sem: asyncio.Semaphore,
        on_worker_text: Callable[[str, str], None] | None = None,
    ) -> bool:
        # Fail-fast guard: UNEXPECTED exceptions (provider KeyError in the agent,
        # worker ValueError, sandbox OSError/FileNotFoundError, config RuntimeError)
        # must NOT escape into asyncio.gather. If one does: same-wave siblings are
        # orphaned (leaked subprocess/container) and post-failure cost/blackboard
        # writes still happen. Here it is recorded as a failed status (replayable)
        # then fails fast via return False — not a crash that throws state away.
        model_id = "unknown"
        try:
            required_tools = effective_required_tools(task)
            unavailable_tools = required_tools - self.available_tool_names
            if unavailable_tools:
                raise CapabilityUnavailableError(
                    f"task {task.id!r} requires tools that are not enabled for "
                    f"this runtime: {sorted(unavailable_tools)}"
                )
            try:
                decide = getattr(self.router, "route_decision", None)
                if callable(decide):
                    if isinstance(self.router, Router):
                        decision = decide(
                            task,
                            estimated_input_tokens=self._routing_input_tokens(task, bb),
                        )
                    else:
                        decision = decide(task)
                    model_ids = list(decision.ranked_model_ids)
                    self._routing_decisions[task.id] = decision.to_trace()
                else:
                    model_ids = self.router.route_ranked(task)
            except NoEligibleModelError as exc:
                rejected = getattr(exc, "rejected", None)
                if isinstance(rejected, dict):
                    self._routing_decisions[task.id] = {
                        "task_id": task.id,
                        "selected_model_id": None,
                        "ranked_model_ids": [],
                        "rejected_models": {
                            str(model_id): list(reasons) for model_id, reasons in rejected.items()
                        },
                        "explanation": str(exc),
                    }
                raise CapabilityUnavailableError(
                    f"no configured model satisfies task {task.id!r}: {exc}"
                ) from exc
            model_id = model_ids[0] if model_ids else "unknown"
            return await self._run_task_body(task, bb, run_id, sem, model_ids, on_worker_text)
        # ProviderError/TimeoutError are normally absorbed per-candidate inside
        # _run_task_body/_run_agentic (they return False on exhaustion), so they should
        # not surface here. But _run_task is gathered without a per-task except in
        # aexecute, so if one ever DID escape it must still convert to a recorded task
        # failure -> structured RunResult, never a raw exception out of aexecute. Letting
        # it fall through to the general handler below closes that contract at the source.
        except Exception as err:  # noqa: BLE001 - converted into a recorded failure
            self._remember_task_error(task.id, err)
            bb.append(
                Entry(
                    run_id=run_id,
                    task_id=task.id,
                    attempt=0,
                    kind="status",
                    payload=f"failed: {type(err).__name__}: {err}",
                    model_id=model_id,
                    usage=None,
                    timestamp=time.time(),
                )
            )
            return False

    async def _run_task_body(
        self,
        task: Task,
        bb: Blackboard,
        run_id: str,
        sem: asyncio.Semaphore,
        model_ids: list[str],
        on_worker_text: Callable[[str, str], None] | None = None,
    ) -> bool:
        # Agentic path: _run_agentic now has its own candidate loop (per-candidate
        # projection inside) and takes its own fan-out slot (avoids a double
        # semaphore acquisition -> deadlock).
        if task.mode == "agentic":
            return await self._run_agentic(task, bb, run_id, sem, model_ids, on_worker_text)

        # One-shot stream labelled with task.id (parallel output is demultiplexed per task).
        worker_cb = _task_cb(on_worker_text, task.id)
        last_err: Exception | None = None
        last_model = model_ids[0]
        req: CanonicalRequest | None = None  # stays None when every candidate is skipped
        async with sem:  # one fan-out slot per task, wrapping the candidate+retry loop
            for candidate_index, model_id in enumerate(model_ids):
                last_model = model_id
                # Circuit-breaker gate: a model in a known outage is not probed
                # again (one resolved status entry explains the skip to the
                # next reader of the trace, replayable like every other entry).
                if BREAKER.is_open(model_id):
                    state = BREAKER.status(model_id)
                    bb.append(
                        Entry(
                            run_id=run_id,
                            task_id=task.id,
                            attempt=0,
                            kind="status",
                            payload=(
                                f"skip: {model_id} circuit open "
                                f"({state['consecutive_failures']} consecutive "
                                "failures)"
                            ),
                            model_id=model_id,
                            usage=None,
                            timestamp=time.time(),
                        )
                    )
                    continue
                # MANDATORY RE-PROJECTION per candidate: the old req is scoped to the
                # previous model's context_window/max_output, and a reroute step can
                # land on a model with a much smaller window (tier 4 down to a local
                # model drops by several orders of magnitude). Re-projecting keeps the
                # input budget & req.max_tokens correct for this candidate.
                # Deliberately no numbers: model numbers change, the comment does not.
                req = self.projector.project(task, model_id, bb)
                req.run_id = run_id
                req.task_id = task.id
                req.attempt = 0
                reroute = False
                reroute_reason: str | None = None
                # attempt 0..max_retries inclusive => (max_retries + 1) tries.
                for attempt in range(self.max_retries + 1):
                    req.attempt = attempt
                    limit = asyncio.timeout(self.call_timeout)
                    try:
                        # Reserve immediately before every provider attempt, not
                        # once per task. Retries therefore consume real quota too.
                        self._before_model_call(model_id)
                        async with limit:
                            resp = await self.worker.run_one_shot(req, model_id, worker_cb)
                        note_success(model_id)
                        if not _text_of(resp.content).strip():
                            raise EmptyOutputError(phase="worker model")
                    except (ProviderError, TimeoutError) as err:
                        last_err = err
                        note_failure(model_id, err)
                        # A blank completion advances to the next candidate at once.
                        # Retrying is the response least likely to help — the same
                        # model tends to return the same nothing, and each attempt
                        # is billed — and failing the run discards every
                        # sibling artifact already paid for. This is what the synthesis
                        # path has always done with the identical condition.
                        if isinstance(err, EmptyOutputError):
                            reroute = True
                            reroute_reason = err.error_code
                            break
                        # Known model/provider unavailability advances immediately;
                        # depleted subscription quota likewise must not back off.
                        if isinstance(err, ProviderError) and (
                            err.quota_exhausted
                            or err.candidate_unavailable
                            or err.provider_unavailable
                        ):
                            reroute = True
                            reroute_reason = (
                                "quota_exhausted"
                                if err.quota_exhausted
                                else (
                                    "candidate_unavailable"
                                    if err.candidate_unavailable
                                    else "provider_unavailable"
                                )
                            )
                            break
                        # Retry on the SAME candidate only for transient/timeout. Not when
                        # the time above ran out: the model was still writing, and another
                        # try would take as long and cost as much.
                        retryable = isinstance(err, TimeoutError) or (
                            isinstance(err, ProviderError) and err.retryable
                        )
                        if retryable and attempt < self.max_retries and not limit.expired():
                            await asyncio.sleep(0.5 * 2**attempt + random.uniform(0, 0.25))
                            continue
                        if retryable:
                            reroute = True
                            reroute_reason = (
                                "provider_timeout"
                                if isinstance(err, TimeoutError)
                                else "provider_unavailable"
                            )
                        break  # semantic/configuration failure -> fail fast
                    now = time.time()
                    bb.append(
                        Entry(
                            run_id=run_id,
                            task_id=task.id,
                            attempt=attempt,
                            kind="artifact",
                            payload=_text_of(resp.content),
                            model_id=model_id,
                            usage=resp.usage,
                            timestamp=now,
                        )
                    )
                    bb.append(
                        Entry(
                            run_id=run_id,
                            task_id=task.id,
                            attempt=attempt,
                            kind="status",
                            payload="success",
                            model_id=model_id,
                            usage=None,
                            timestamp=now,
                        )
                    )
                    self._remember_executed_model(
                        task.id,
                        model_id,
                        provider_reported_model_id=resp.model,
                    )
                    return True
                if reroute and candidate_index + 1 < len(model_ids):
                    assert last_err is not None
                    reason = reroute_reason or "provider_unavailable"
                    self._remember_reroute(
                        task.id,
                        model_id,
                        reason=reason,
                        message=str(last_err),
                    )
                    # One reasoned status entry per abandoned candidate (the
                    # blackboard trace shows how the reroute went).
                    bb.append(
                        Entry(
                            run_id=run_id,
                            task_id=task.id,
                            attempt=req.attempt,
                            kind="status",
                            payload=f"reroute: {reason} on {model_id}: {last_err}",
                            model_id=model_id,
                            usage=None,
                            timestamp=time.time(),
                        )
                    )
                    continue  # try the next candidate WITHOUT sleeping
                # Semantic/request failures do not walk the remaining inventory:
                # repeating an invalid request across providers only burns budget.
                break
                # Every candidate was skipped by the circuit breaker: no call was made at
        # all. Synthesize one honest failure instead of the "failed: None" the
        # shared final block would otherwise record (req is then never bound).
        last_attempt = req.attempt if req is not None else 0
        if last_err is None:
            last_err = ProviderError(
                "no candidate tried: every ranked model is circuit-open",
                retryable=False,
                provider_unavailable=True,
            )
        # final failure: record str(err) in the status entry so it stays replayable.
        bb.append(
            Entry(
                run_id=run_id,
                task_id=task.id,
                attempt=last_attempt,
                kind="status",
                payload=f"failed: {last_err}",
                model_id=last_model,
                usage=None,
                timestamp=time.time(),
            )
        )
        self._remember_task_error(task.id, last_err)
        return False

    async def _run_agentic(
        self, task, bb, run_id: str, sem, model_ids: list[str], on_worker_text=None
    ) -> bool:
        if self.agentic_worker is None:
            raise RuntimeError(f"task {task.id} is agentic but no agentic_worker configured")
        workspace = _safe_task_workspace(self.runs_dir, run_id, task.id)
        if self.tools_factory is not None:
            tools = self.tools_factory(workspace)
        else:
            factory = self.sandbox_factory or sandbox_for
            sandbox = factory(workspace)
            tools = {"run_python": RunPythonTool(sandbox)}
        required_tools = effective_required_tools(task)
        missing_tools = required_tools - set(tools)
        if missing_tools:
            raise CapabilityUnavailableError(
                f"task {task.id!r} requires unavailable runtime tools: {sorted(missing_tools)}"
            )
        worker_cb = _task_cb(on_worker_text, task.id)  # labelled agentic stream
        last_err: Exception | None = None
        # One fan-out slot wraps ALL candidates (one task = one slot). A per-provider
        # cap (Phase 6) is out of scope for this follow-up.
        async with sem:
            for candidate_index, model_id in enumerate(model_ids):
                # MANDATORY RE-PROJECTION per candidate: context_window/max_output
                # differ between models, and can differ by several orders of magnitude;
                # the old candidate's req would overflow on a smaller model if it is
                # not re-projected.
                req = self.projector.project(task, model_id, bb)
                req.run_id = run_id
                req.task_id = task.id
                req.attempt = 0
                try:
                    # The built-in AgenticWorker gates every physical turn/retry.
                    # Custom workers lacking that hook retain conservative legacy
                    # dispatch-level gating rather than bypassing the cap entirely.
                    if not self._agentic_has_physical_gate:
                        self._before_model_call(model_id)
                    if isinstance(self.agentic_worker, AgenticWorker):
                        execution = self.agentic_worker.run(
                            req,
                            model_id,
                            tools,
                            worker_cb,
                            required_tools=required_tools,
                        )
                    else:
                        execution = self.agentic_worker.run(req, model_id, tools, worker_cb)
                    res = await asyncio.wait_for(execution, timeout=self.agentic_timeout)
                except (ProviderError, TimeoutError) as err:
                    last_err = err
                    # A mid-agentic reroute RESTARTS the task from scratch on the new
                    # candidate: the old candidate's partial turns are NOT replayed and
                    # are not persisted as TurnRecords (their cost is already metered in
                    # cost_meter, workspace side effects remain). This limitation is
                    # ACCEPTED & DOCUMENTED (§6.4) — to be done once the one-shot path
                    # is stable.
                    if candidate_index + 1 < len(model_ids) and (
                        isinstance(err, TimeoutError)
                        or (
                            isinstance(err, ProviderError)
                            and (
                                err.quota_exhausted
                                or err.candidate_unavailable
                                or err.provider_unavailable
                                or err.retryable
                            )
                        )
                    ):
                        if isinstance(err, TimeoutError):
                            reason = "provider_timeout"
                        elif err.quota_exhausted:
                            reason = "quota_exhausted"
                        elif err.candidate_unavailable:
                            reason = "candidate_unavailable"
                        else:
                            reason = "provider_unavailable"
                        self._remember_reroute(
                            task.id,
                            model_id,
                            reason=reason,
                            message=str(err),
                        )
                        bb.append(
                            Entry(
                                run_id=run_id,
                                task_id=task.id,
                                attempt=0,
                                kind="status",
                                payload=(f"reroute: {model_id} {reason} ({err}) -> next candidate"),
                                model_id=model_id,
                                usage=None,
                                timestamp=time.time(),
                            )
                        )
                        continue
                    # Semantic/request failures fail immediately. Replaying them
                    # across providers would only duplicate side effects and cost.
                    bb.append(
                        Entry(
                            run_id=run_id,
                            task_id=task.id,
                            attempt=0,
                            kind="status",
                            payload=f"failed: {err}",
                            model_id=model_id,
                            usage=None,
                            timestamp=time.time(),
                        )
                    )
                    self._remember_task_error(task.id, err)
                    return False
                # success on this candidate: per-turn trace + artifact + status.
                for tr in res.turns:
                    bb.append(
                        Entry(
                            run_id=run_id,
                            task_id=task.id,
                            attempt=tr.index,
                            kind=tr.kind,
                            payload=tr.payload[:2000],
                            model_id=tr.model_id,
                            usage=tr.usage,
                            timestamp=time.time(),
                        )
                    )
                agg = res.usage_total.get(model_id)
                bb.append(
                    Entry(
                        run_id=run_id,
                        task_id=task.id,
                        attempt=0,
                        kind="artifact",
                        payload=res.final_text,
                        model_id=model_id,
                        usage=agg,
                        timestamp=time.time(),
                    )
                )
                bb.append(
                    Entry(
                        run_id=run_id,
                        task_id=task.id,
                        attempt=0,
                        kind="status",
                        payload="success",
                        model_id=model_id,
                        usage=None,
                        timestamp=time.time(),
                    )
                )
                self._remember_executed_model(task.id, model_id)
                return True
        # Every viable candidate became unavailable -> fail with the last cause.
        bb.append(
            Entry(
                run_id=run_id,
                task_id=task.id,
                attempt=0,
                kind="status",
                payload=f"failed: {last_err}",
                model_id=model_ids[-1] if model_ids else "unknown",
                usage=None,
                timestamp=time.time(),
            )
        )
        self._remember_task_error(task.id, last_err)
        return False

    def _is_subscription(self, model_id: str) -> bool:
        # Unregistered model (e.g. Registry([]) in tests) -> treat it as 'direct' so
        # the guard does not misfire (zero regression).
        try:
            billing = self.registry.get(model_id).billing
        except ValueError:
            return False
        return billing in _SUBSCRIPTION_BILLING

    def _cleanup_run_workspace(self, run_id: str) -> None:
        runs_root = self.runs_dir.resolve()
        lexical_path = runs_root / run_id
        try:
            if lexical_path.is_symlink():
                lexical_path.unlink()
                return
        except OSError:
            logger.exception("failed to remove run workspace symlink %s", lexical_path)
            return
        run_path = lexical_path.resolve()
        try:
            relative = run_path.relative_to(runs_root)
        except ValueError:
            logger.error("refusing to clean run path outside runs_dir: %s", run_path)
            return
        if len(relative.parts) != 1 or relative.name != run_id:
            logger.error("refusing to clean unexpected run path: %s", run_path)
            return
        try:
            if run_path.exists():
                shutil.rmtree(run_path)
        except OSError:
            logger.exception("failed to clean run workspace %s", run_path)

    @staticmethod
    def _phase_error(error: Exception, *, phase: str) -> tuple[str, str]:
        if isinstance(error, TimeoutError):
            code = "phase_timeout"
        elif isinstance(error, InvalidGoalError):
            code = "invalid_goal"
        elif isinstance(error, IncompleteOutputError):
            code = error.error_code
        elif phase == "planning" and isinstance(error, ValueError):
            code = "invalid_plan"
        elif isinstance(error, ProviderError) and error.quota_exhausted:
            code = "quota_exhausted"
        elif isinstance(error, ProviderError) and error.candidate_unavailable:
            code = "candidate_unavailable"
        elif isinstance(error, ProviderError) and (error.provider_unavailable or error.retryable):
            code = "provider_unavailable"
        elif isinstance(error, ProviderError):
            code = "provider_error"
        else:
            code = f"{phase}_error"
        return code, f"{type(error).__name__}: {error}"

    async def _verify_final(self, goal: str, final: Any, run_id: str) -> Any:
        """Derive checks from the GOAL, run them against the answer, report what happened.

        Never raises and never changes the answer. It is a detector (volante.verify says
        what it catches), and a repair pass driven by these same failures produced 0
        improvements in 16 attempts with 3 regressions. So this reports, and the caller
        decides — including the caller deciding the check was the thing that was wrong.
        """
        from volante.types import CanonicalRequest, text
        from volante.verify import (
            DERIVE_PROMPT,
            CheckReport,
            build_program,
            extract_python,
            parse_assertions,
            read_report,
        )

        answer = final if isinstance(final, str) else str(final)
        try:
            # Before the paid call: without a sandbox the checks it writes cannot run.
            workspace = _safe_task_workspace(self.runs_dir, run_id, "__verify__")
            workspace.mkdir(parents=True, exist_ok=True)
            sandbox = (self.sandbox_factory or sandbox_for)(workspace)
            model = self.registry.get(self.supervisor._model_id)
            self._before_model_call(model.id)
            resp = await asyncio.wait_for(
                self.supervisor._provider.complete(
                    CanonicalRequest(
                        messages=[text("user", DERIVE_PROMPT.format(goal=goal))],
                        max_tokens=min(
                            PHASE_MAX_OUTPUT_TOKENS,
                            model.max_output_tokens,
                            max(1, model.context_window // 2),
                        ),
                        temperature=0.0,
                        run_id="__verify__",
                        task_id="__verify__",
                    )
                ),
                timeout=self.call_timeout,
            )
            derived = _text_of(resp.content)
            self.cost_meter.add(self.supervisor._model_id, resp.usage, cost_usd=resp.cost_usd)
            assertions = parse_assertions(derived)
            if not assertions:
                return CheckReport()
            result = await sandbox.run(build_program(extract_python(answer), assertions))
            return read_report(result.stdout, result.stderr, assertions)
        except Exception as exc:  # noqa: BLE001 - a detector must never fail a good run
            logger.debug("answer verification did not run: %s", exc)
            return CheckReport(error=f"{type(exc).__name__}: {exc}"[:300])

    def _finalize(
        self,
        bb: Blackboard,
        started: float,
        *,
        status: str,
        final: str | None,
        failed_task: str | None,
        error_code: str | None = None,
        error_message: str | None = None,
        checks: Any | None = None,
    ) -> RunResult:
        # Cost close-out is used by BOTH paths (success & failure). Two ledgers:
        # billed_usd = cash out (card); credit_usd = value of plan_* usage (not cash).
        billed, credit = self.cost_meter.costs_usd(self.registry)
        return RunResult(
            status=status,
            final=final,
            partial_artifacts=bb.current_artifacts(),
            failed_task=failed_task,
            usage_total=self.cost_meter.totals(),
            cost_usd=billed + credit,
            duration_ms=int((time.perf_counter() - started) * 1000),
            billed_usd=billed,
            credit_usd=credit,
            error_code=error_code,
            error_message=error_message,
            checks=checks,
            routing_decisions={
                task_id: dict(decision) for task_id, decision in self._routing_decisions.items()
            },
            subscription_calls=self._sub_calls,
            cost_estimated=self.cost_meter.has_estimated(),
            capability_notice=self._run_notice(),
        )

    def _run_notice(self) -> str | None:
        """What a reader needs to know to trust this result: a file that did not parse, a
        withheld tool, a missing price."""
        notices = [self._answer_notice, self.capability_notice]
        unpriced = self.cost_meter.unpriced_models(self.registry)
        if unpriced:
            notices.append(
                f"Cost is UNPRICED for {', '.join(unpriced)}: no rate is configured, so "
                "billed_usd counts these calls as $0.00 whatever your provider charges. Set the "
                "matching *_COST_IN / *_COST_OUT to your provider's published rate."
            )
        return " ".join(filter(None, notices)) or None

    def _start_run(self) -> None:
        """Arm the per-run state, whichever path the run takes."""
        raw_cap = os.environ.get("VOLANTE_MAX_SUBSCRIPTION_CALLS", "16")
        # Validate into a local first: a second (illegal, concurrent) caller must not
        # overwrite the in-flight run's cap before the re-entrancy guard rejects it.
        try:
            sub_cap = int(raw_cap)
        except ValueError as exc:
            raise ValueError(
                "VOLANTE_MAX_SUBSCRIPTION_CALLS must be a non-negative integer"
            ) from exc
        if sub_cap < 0:
            raise ValueError("VOLANTE_MAX_SUBSCRIPTION_CALLS must be a non-negative integer")
        if self._initial_subscription_calls > sub_cap:
            raise ValueError("preflight subscription calls exceed VOLANTE_MAX_SUBSCRIPTION_CALLS")
        # A Runtime runs exactly one goal. Its components are single-use too
        # (Supervisor.plan is explicitly non-re-entrant) and the cost meter, subscription
        # counter, task errors, and route trace are all per-run, so a second or
        # overlapping run would report another run's numbers. Refuse loudly with an
        # actionable message instead of silently mixing two runs' accounting; callers
        # build a fresh Runtime per goal (that is what the bootstrap factory returns).
        if self._used:
            raise RuntimeError(
                "this Runtime has already run a goal; Runtime is single-use — "
                "call the runtime factory again for each goal"
            )
        self._used = True
        self._sub_cap = sub_cap
        self._sub_calls = self._initial_subscription_calls
        self._task_errors = {}
        self._routing_decisions = {}

    async def aanswer(
        self,
        goal: str,
        on_text: Callable[[str], None] | None = None,
        *,
        model_ids: Collection[str] | None = None,
    ) -> RunResult:
        """Answer in ONE call: the router still picks the model, nothing is planned.

        A second call follows only when a Python file in the answer does not parse.

        What the CLI, the MCP server and the Web UI do by default. Use :meth:`aexecute`
        when the goal needs a tool (run code, read a file, fetch a URL): one call has none.

        ``model_ids`` restricts the run, failover included, to those models. Raises
        ``NoEligibleModelError``, before any call, when none of them can take the goal.

        A call may last as long as this Runtime's ``call_timeout``: 15 minutes, or as long
        as the provider allows when ``make_direct_runtime_factory`` built it.
        """
        self._start_run()

        async def verify(goal: str, final: str, run_id: str) -> Any:
            try:
                return await self._verify_final(goal, final, run_id)
            finally:
                self._cleanup_run_workspace(run_id)

        result = await answer_directly(
            goal,
            self.router,
            self.projector,
            self._phase_providers,
            self.registry,
            self.cost_meter,
            call_timeout=self.call_timeout,
            on_text=on_text,
            verify=verify if self.verify_answer else None,
            before_call=self._before_model_call,
            model_ids=model_ids,
        )
        result.subscription_calls = self._sub_calls
        self._answer_notice = result.capability_notice
        result.capability_notice = self._run_notice()
        return result

    async def aexecute(
        self,
        goal: str,
        on_text: Callable[[str], None] | None = None,
        on_worker_text: Callable[[str, str], None] | None = None,
    ) -> RunResult:
        # on_text streams the SEQUENTIAL phases (planning + synthesis). on_worker_text
        # streams the text of EVERY task (one-shot & agentic) labelled with task_id, so
        # PARALLEL worker output can be demultiplexed per task (not mixed together).
        # Both None = complete in every phase (zero regression).
        started = time.perf_counter()
        run_id = uuid.uuid4().hex
        self._start_run()
        bb = Blackboard(goal, [])
        try:
            try:
                validate_goal(goal)
            except InvalidGoalError as err:
                code, message = self._phase_error(err, phase="planning")
                return self._finalize(
                    bb,
                    started,
                    status="failed",
                    final=None,
                    failed_task="__planning__",
                    error_code=code,
                    error_message=message,
                )
            try:
                self._configure_call_controls()
                plan = await self._plan_with_fallback(goal, on_text)
            except Exception as err:  # noqa: BLE001 - structured phase close-out
                code, message = self._phase_error(err, phase="planning")
                return self._finalize(
                    bb,
                    started,
                    status="failed",
                    final=None,
                    failed_task="__planning__",
                    error_code=code,
                    error_message=message,
                )

            bb = Blackboard(goal, plan)
            sem = asyncio.Semaphore(self.fan_out)
            done: set[str] = set()
            while len(done) < len(plan):
                wave = [
                    t for t in plan if t.id not in done and all(dep in done for dep in t.depends_on)
                ]
                if not wave:
                    return self._finalize(
                        bb,
                        started,
                        status="failed",
                        final=None,
                        failed_task=None,
                        error_code="scheduler_deadlock",
                        error_message="no runnable tasks remain",
                    )
                results = await asyncio.gather(
                    *(self._run_task(t, bb, run_id, sem, on_worker_text) for t in wave)
                )
                for task, ok in zip(wave, results, strict=True):
                    if not ok:
                        code, message = self._task_errors.get(
                            task.id, ("task_failed", "task failed")
                        )
                        # fail fast between waves: successful same-wave siblings are kept.
                        return self._finalize(
                            bb,
                            started,
                            status="failed",
                            final=None,
                            failed_task=task.id,
                            error_code=code,
                            error_message=message,
                        )
                    done.add(task.id)
            try:
                final = await self._synthesize_with_fallback(goal, bb, on_text)
            except Exception as err:  # noqa: BLE001 - structured phase close-out
                code, message = self._phase_error(err, phase="synthesis")
                return self._finalize(
                    bb,
                    started,
                    status="failed",
                    final=None,
                    failed_task="__synthesis__",
                    error_code=code,
                    error_message=message,
                )
            checks = await self._verify_final(goal, final, run_id) if self.verify_answer else None
            return self._finalize(
                bb,
                started,
                status="success",
                final=final,
                failed_task=None,
                checks=checks,
            )
        finally:
            # Covers success, structured failure, validation exceptions,
            # provider exceptions, and asyncio cancellation.
            try:
                self._clear_call_controls()
            finally:
                self._cleanup_run_workspace(run_id)

    def execute(
        self,
        goal: str,
        on_text: Callable[[str], None] | None = None,
        on_worker_text: Callable[[str, str], None] | None = None,
    ) -> RunResult:
        return asyncio.run(self.aexecute(goal, on_text, on_worker_text))

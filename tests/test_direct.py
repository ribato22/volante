"""One call, with the router still choosing the model.

Volante's own eval says decomposition does not pay: it ties a single call on the
nine-goal suite for 7.7x the money, the reproduced difference on the goal built to give
it headroom is -0.021, and in the regime where one response physically cannot fit the
answer it ties at best. The largest measured lever by a factor of three is which model
answers. So this path keeps the router and drops the rest — and these tests pin the
contract it must not break while doing so.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace

import pytest

from volante.bootstrap import make_direct_runtime_factory
from volante.cost import CostMeter
from volante.direct import answer_directly
from volante.projector import Projector
from volante.providers.base import ProviderError
from volante.registry import Registry
from volante.router import NoEligibleModelError, Router
from volante.runtime import Runtime
from volante.tools.sandbox import ExecResult
from volante.types import (
    CanonicalRequest,
    CanonicalResponse,
    ModelInfo,
    TextBlock,
    Usage,
)
from volante.verify import CheckReport


def _model(mid: str, tier: int = 3, billing: str = "card") -> ModelInfo:
    return ModelInfo(
        id=mid,
        provider="fake",
        strengths={"coding", "reasoning"},
        context_window=8000,
        max_output_tokens=1000,
        supports_tools=False,
        cost_per_1k_in=0.0,
        cost_per_1k_out=0.0,
        tier=tier,
        billing=billing,
    )


class _Provider:
    def __init__(
        self, name: str, reply: str | Exception, stop_reason: str = "end_turn", delay: float = 0
    ) -> None:
        self.name = name
        self._reply = reply
        self._stop_reason = stop_reason
        self._delay = delay
        self.calls = 0
        self.last: CanonicalRequest | None = None

    async def complete(self, req: CanonicalRequest) -> CanonicalResponse:
        self.calls += 1
        self.last = req
        await asyncio.sleep(self._delay)
        if isinstance(self._reply, Exception):
            raise self._reply
        return CanonicalResponse(
            content=[TextBlock(text=self._reply)],
            usage=Usage(prompt_tokens=3, completion_tokens=5),
            model=self.name,
            stop_reason=self._stop_reason,
            latency_ms=1,
        )


async def _run(
    providers: dict[str, _Provider],
    models: list[ModelInfo],
    goal: str = "write a slug function",
    **kwargs,
):
    registry = Registry(models)
    return await answer_directly(
        goal,
        Router(registry),
        Projector(registry),
        providers,  # type: ignore[arg-type]
        registry,
        CostMeter(),
        **kwargs,
    )


async def test_one_model_call_and_the_answer_comes_back() -> None:
    p = _Provider("m", "```python\ndef slug(s): return s\n```")

    result = await _run({"m": p}, [_model("m")])

    assert result.status == "success"
    assert p.calls == 1, "a direct answer is ONE call; more means the path leaked"
    assert "def slug" in result.final


async def test_the_model_gets_the_whole_goal_once() -> None:
    small = replace(_model("m"), context_window=4096, max_output_tokens=1024)
    p = _Provider("m", "answer")
    goal = "a" * 4000 + "KEEP THE MIDDLE" + "b" * 4000

    await _run({"m": p}, [small], goal)

    sent = [message.content[0].text for message in p.last.messages]
    assert sent[-1] == goal
    assert sum(text.count("KEEP THE MIDDLE") for text in sent) == 1


async def test_a_goal_no_model_can_hold_is_refused_before_any_call() -> None:
    """With its middle cut out it would be answered as confidently as any other goal."""
    p = _Provider("m", "answer")

    with pytest.raises(NoEligibleModelError, match="m: goal does not fit.*40000 characters"):
        await _run({"m": p}, [_model("m")], "x" * 40_000)

    assert p.calls == 0


async def test_a_model_too_small_for_the_goal_is_skipped_not_fed_a_part_of_it() -> None:
    down, small = _Provider("large", ProviderError("down", retryable=True)), _Provider("small", "x")
    models = [replace(_model("large", 1), context_window=64_000), _model("small", 4)]

    result = await _run({"large": down, "small": small}, models, "x" * 40_000)

    assert small.calls == 0
    events = result.routing_decisions["__direct__"]["fallback_events"]
    assert [event["reason"] for event in events] == ["provider_unavailable", "context_unavailable"]
    assert result.error_code == "provider_unavailable", "report the model that was asked"
    assert "down" in result.error_message


async def test_the_router_still_chooses_and_the_choice_is_recorded() -> None:
    """The router is the half that pays — dropping the trace with the plan would
    remove the one thing this path is keeping."""
    weak, strong = _Provider("weak", "x"), _Provider("strong", "answer")

    result = await _run({"weak": weak, "strong": strong}, [_model("weak", 1), _model("strong", 4)])

    trace = result.routing_decisions["__direct__"]
    assert trace["executed_model_id"] == "strong"
    assert trace["selected_model_id"] == "strong"
    assert weak.calls == 0


async def test_direct_trace_explains_the_choice() -> None:
    """Why this model, and why not that one: answerable on the default path too."""
    prose = replace(_model("prose", 4), strengths={"reasoning"})

    result = await _run(
        {"prose": _Provider("prose", "x"), "m": _Provider("m", "answer")}, [prose, _model("m")]
    )

    trace = result.routing_decisions["__direct__"]
    assert {"candidates", "rejected_models", "objective"} <= trace.keys()
    assert trace["rejected_models"] == {"prose": ["missing required strengths ['coding']"]}


async def test_a_failing_model_falls_over_to_the_next_ranked_one() -> None:
    boom = _Provider("strong", ProviderError("upstream down", retryable=False))
    ok = _Provider("weak", "recovered")

    result = await _run({"strong": boom, "weak": ok}, [_model("strong", 4), _model("weak", 1)])

    assert result.status == "success"
    assert result.final == "recovered"
    assert (
        result.routing_decisions["__direct__"]["fallback_events"][0]["reason"]
        == "provider_unavailable"
    )


async def test_a_blank_answer_is_a_candidate_failure_not_an_answer() -> None:
    """Same rule as every other phase: a model that terminates with no text has not
    answered, and the next ranked candidate gets its turn."""
    blank = _Provider("strong", "   ")
    ok = _Provider("weak", "real answer")

    result = await _run({"strong": blank, "weak": ok}, [_model("strong", 4), _model("weak", 1)])

    assert result.final == "real answer"
    assert (
        result.routing_decisions["__direct__"]["fallback_events"][0]["reason"] == "invalid_output"
    )


async def test_truncated_answer_moves_to_the_next_model() -> None:
    """A cut-off answer used to raise out of the run: no other model was asked, and the
    call that had been paid for was in no total and no ledger."""
    cut = _Provider("strong", "def slug(s):", stop_reason="max_tokens")
    ok = _Provider("weak", "the whole answer")
    models = [
        replace(_model("strong", 4), cost_per_1k_out=1.0),
        replace(_model("weak", 1), cost_per_1k_out=1.0),
    ]

    result = await _run({"strong": cut, "weak": ok}, models)

    assert result.status == "success"
    assert result.final == "the whole answer"
    event = result.routing_decisions["__direct__"]["fallback_events"][0]
    assert (event["model_id"], event["reason"]) == ("strong", "incomplete_output")
    assert "max_tokens" in event["message"]
    assert result.billed_usd == pytest.approx(0.010), "both calls were billed"


async def test_truncated_answer_without_fallback_keeps_the_partial_text() -> None:
    cut = _Provider("m", "def slug(s):", stop_reason="max_tokens")

    result = await _run({"m": cut}, [replace(_model("m"), cost_per_1k_out=1.0)])

    assert (result.status, result.final) == ("failed", None), "a part is not an answer"
    assert result.partial_artifacts["direct"] == "def slug(s):"
    assert result.billed_usd > 0
    assert result.error_code == "incomplete_output"


async def test_the_best_ranked_partial_text_is_the_one_kept() -> None:
    providers = {
        "strong": _Provider("strong", "strong part", stop_reason="max_tokens"),
        "weak": _Provider("weak", "weak part", stop_reason="max_tokens"),
    }

    result = await _run(providers, [_model("strong", 4), _model("weak", 1)])

    assert result.partial_artifacts["direct"] == "strong part"


async def test_a_caller_that_stops_the_stream_is_not_sent_to_another_model() -> None:
    """`on_text` returning a truthy value means stop, not "ask somebody else"."""
    stopped = _Provider("strong", "enough", stop_reason="early_stop")
    other = _Provider("weak", "unwanted")

    result = await _run(
        {"strong": stopped, "weak": other}, [_model("strong", 4), _model("weak", 1)]
    )

    assert other.calls == 0
    assert (result.status, result.error_code) == ("failed", "incomplete_output")
    assert result.partial_artifacts["direct"] == "enough"


async def test_call_timeout_is_enforced() -> None:
    hung = _Provider("strong", "too late", delay=5)
    ok = _Provider("weak", "in time")
    started = time.perf_counter()

    result = await _run(
        {"strong": hung, "weak": ok}, [_model("strong", 4), _model("weak", 1)], call_timeout=0.2
    )

    assert time.perf_counter() - started < 1
    assert result.final == "in time"
    event = result.routing_decisions["__direct__"]["fallback_events"][0]
    assert event["reason"] == "provider_timeout"
    assert "time limit" in event["message"], "asyncio's own error has no text"


async def test_every_model_timing_out_says_so() -> None:
    result = await _run({"m": _Provider("m", "x", delay=5)}, [_model("m")], call_timeout=0.05)

    assert (result.status, result.error_code) == ("failed", "provider_timeout")
    assert "time limit" in result.error_message


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (ProviderError("plan used up", retryable=False, quota_exhausted=True), "quota_exhausted"),
        (
            ProviderError("no model", retryable=False, candidate_unavailable=True),
            "candidate_unavailable",
        ),
        (ProviderError("overloaded", retryable=True), "provider_unavailable"),
    ],
)
async def test_failover_reasons_use_the_names_the_orchestrated_path_uses(error, reason) -> None:
    result = await _run({"m": _Provider("m", error)}, [_model("m")])

    assert result.routing_decisions["__direct__"]["fallback_events"][0]["reason"] == reason
    assert result.error_code == reason


async def test_every_model_failing_returns_a_structured_failure() -> None:
    boom = _Provider("m", ProviderError("nope", retryable=False))

    result = await _run({"m": boom}, [_model("m")])

    assert result.status == "failed"
    assert result.final is None
    assert result.error_message is not None


async def test_cost_is_metered_exactly_as_the_orchestrated_path_does() -> None:
    """A user comparing the two paths compares these numbers; if direct under-reported
    its cost the comparison this whole change rests on would be rigged."""
    p = _Provider("m", "answer")

    result = await _run({"m": p}, [_model("m")])

    assert result.usage_total["m"].completion_tokens == 5
    assert result.duration_ms >= 0


async def test_an_empty_goal_is_rejected_before_any_call() -> None:
    p = _Provider("m", "answer")
    registry = Registry([_model("m")])

    with pytest.raises(ValueError):
        await answer_directly(
            "   ",
            Router(registry),
            Projector(registry),
            {"m": p},  # type: ignore[arg-type]
            registry,
            CostMeter(),
        )
    assert p.calls == 0


async def test_verify_runs_on_success_with_the_real_goal_and_final() -> None:
    """--verify must work on the direct path, not silently no-op: the flag says
    "check my answer", and one call does not cancel that promise."""
    p = _Provider("m", "the answer")
    seen: dict = {}

    async def verify(goal: str, final: str, run_id: str) -> CheckReport:
        seen["goal"] = goal
        seen["final"] = final
        seen["run_id"] = run_id
        return CheckReport(total=4, failed=[])

    result = await answer_directly(
        "slug it",
        Router(Registry([_model("m")])),
        Projector(Registry([_model("m")])),
        {"m": p},  # type: ignore[arg-type]
        Registry([_model("m")]),
        CostMeter(),
        verify=verify,
    )

    assert result.status == "success"
    assert seen["goal"] == "slug it"
    assert seen["final"] == "the answer"
    assert seen["run_id"]
    assert result.checks is not None
    assert result.checks.total == 4
    assert result.checks.all_passed is True


async def test_verify_does_not_run_when_no_model_answers() -> None:
    boom = _Provider("m", ProviderError("down", retryable=False))
    calls = 0

    async def verify(goal: str, final: str, run_id: str) -> CheckReport:
        nonlocal calls
        calls += 1
        return CheckReport(total=4, failed=[])

    result = await answer_directly(
        "g",
        Router(Registry([_model("m")])),
        Projector(Registry([_model("m")])),
        {"m": boom},  # type: ignore[arg-type]
        Registry([_model("m")]),
        CostMeter(),
        verify=verify,
    )

    assert result.status == "failed"
    assert calls == 0
    assert result.checks is None


async def test_a_broken_verify_callback_cannot_fail_a_good_run() -> None:
    """The detector must never take a good run down with it (same contract as
    Runtime._verify_final: it reports, and the caller decides)."""
    p = _Provider("m", "fine answer")

    async def verify(goal: str, final: str, run_id: str):
        raise RuntimeError("detector crashed")

    result = await answer_directly(
        "g",
        Router(Registry([_model("m")])),
        Projector(Registry([_model("m")])),
        {"m": p},  # type: ignore[arg-type]
        Registry([_model("m")]),
        CostMeter(),
        verify=verify,
    )

    assert result.status == "success"
    assert result.final == "fine answer"
    assert result.checks is None


# --- the same path, the way every surface reaches it ---------------------------- #
# CLI, MCP and the Web UI all go through Runtime.aanswer. It has to keep what aexecute
# promised those callers: one goal per Runtime, the subscription cap, an honest call
# count, and nothing left on disk.


def _runtime(providers: dict[str, _Provider], models: list[ModelInfo]) -> Runtime:
    return make_direct_runtime_factory(Registry(models), providers, models[0].id)()  # type: ignore[arg-type]


async def test_a_runtime_answers_in_one_call_and_keeps_the_route() -> None:
    weak, strong = _Provider("weak", "x"), _Provider("strong", "answer")

    result = await _runtime(
        {"weak": weak, "strong": strong}, [_model("weak", 1), _model("strong", 4)]
    ).aanswer("write a slug function")

    assert result.final == "answer"
    assert (weak.calls, strong.calls) == (0, 1)
    assert result.routing_decisions["__direct__"]["executed_model_id"] == "strong"


async def test_every_physical_subscription_attempt_is_counted() -> None:
    """The quota was consumed whether or not the attempt succeeded, so a run that fell
    over must not report zero."""
    boom = _Provider("strong", ProviderError("down", retryable=False))
    ok = _Provider("weak", "recovered")
    models = [_model("strong", 4, "plan_credit"), _model("weak", 1)]

    result = await _runtime({"strong": boom, "weak": ok}, models).aanswer("g")

    assert result.final == "recovered"
    assert result.subscription_calls == 1


async def test_one_call_stays_inside_the_subscription_cap(monkeypatch) -> None:
    """VOLANTE_MAX_SUBSCRIPTION_CALLS=0 means "never touch my plan" on every path."""
    monkeypatch.setenv("VOLANTE_MAX_SUBSCRIPTION_CALLS", "0")
    sub, card = _Provider("sub", "x"), _Provider("card", "answer")
    models = [_model("sub", 4, "plan_included"), _model("card", 1)]

    result = await _runtime({"sub": sub, "card": card}, models).aanswer("g")

    assert result.final == "answer"
    assert sub.calls == 0
    assert result.subscription_calls == 0


async def test_the_detectors_own_call_is_counted_and_capped(monkeypatch) -> None:
    sub = _Provider("sub", "answer")
    runtime = _runtime({"sub": sub}, [_model("sub", 4, "plan_included")])
    runtime.verify_answer = True
    assert (await runtime.aanswer("g")).subscription_calls == 2

    monkeypatch.setenv("VOLANTE_MAX_SUBSCRIPTION_CALLS", "1")
    sub = _Provider("sub", "answer")
    runtime = _runtime({"sub": sub}, [_model("sub", 4, "plan_included")])
    runtime.verify_answer = True
    result = await runtime.aanswer("g")

    assert result.final == "answer", "the cap stops the detector, not the answer"
    assert sub.calls == 1
    assert result.subscription_calls == 1
    assert "subscription cap" in result.checks.error


async def test_one_call_has_no_total_time_limit_unless_the_caller_sets_one() -> None:
    """One call is the whole answer. The adapters already give up on a silent connection or
    a stuck CLI; a total limit on top would cut off a long answer that is still arriving."""
    runtime = _runtime({"m": _Provider("m", "answer")}, [_model("m")])
    assert runtime.call_timeout == float("inf")
    assert (await runtime.aanswer("g")).final == "answer"

    runtime = _runtime({"m": _Provider("m", "answer", delay=5)}, [_model("m")])
    runtime.call_timeout = 0.05
    assert (await runtime.aanswer("g")).error_code == "provider_timeout"


async def test_verification_leaves_no_workspace_behind(tmp_path) -> None:
    """`volante --verify` left one .runs/<id>/ folder per run in the user's project."""
    runtime = _runtime({"m": _Provider("m", "```python\nassert f() == 1\n```")}, [_model("m")])
    runtime.verify_answer = True
    runtime.runs_dir = tmp_path
    workspaces = []

    class _Sandbox:
        def __init__(self, workspace) -> None:
            workspaces.append(workspace)

        async def run(self, code: str) -> ExecResult:
            return ExecResult('VOLANTE_CHECKS {"failed": [], "total": 3}', "", 0, False)

    runtime.sandbox_factory = _Sandbox  # type: ignore[assignment]

    result = await runtime.aanswer("f() returns 1")

    assert result.checks.all_passed
    assert workspaces, "the detector never reached the sandbox"
    assert list(tmp_path.iterdir()) == []


async def test_the_detector_stays_with_the_model_the_user_named() -> None:
    """`--model sub --verify` must not send the goal to, or bill, some other model."""
    sub, card = _Provider("sub", "answer"), _Provider("card", "answer")
    runtime = _runtime(
        {"sub": sub, "card": card}, [_model("sub", billing="plan_included"), _model("card")]
    )
    runtime.verify_answer = True
    runtime.sandbox_factory = lambda workspace: None  # type: ignore[assignment,return-value]

    await runtime.aanswer("f() returns 1", model_ids=["sub"])

    assert (sub.calls, card.calls) == (2, 0)


async def test_a_runtime_runs_one_goal_whichever_path_it_took() -> None:
    runtime = _runtime({"m": _Provider("m", "answer")}, [_model("m")])
    await runtime.aanswer("first")

    for again in (runtime.aanswer, runtime.aexecute):
        with pytest.raises(RuntimeError, match="single-use"):
            await again("second")


async def test_one_call_says_when_its_zero_is_not_a_price() -> None:
    """An MCP client and the Web UI have no other way to learn that $0.00 means "no rate
    configured" rather than "free". Only the model that answered is named: a warning about
    an idle one would train the reader to skip the notice."""
    models = [
        replace(_model("m", tier=3), provider="openai_compat"),
        replace(_model("idle", tier=1), provider="openai_compat"),
    ]
    providers = {"m": _Provider("m", "answer"), "idle": _Provider("idle", "answer")}

    result = await _runtime(providers, models).aanswer("g")

    assert "UNPRICED for m:" in result.capability_notice


async def test_one_call_neither_probes_docker_nor_talks_about_it(monkeypatch, capsys) -> None:
    """One call has no tools, so whether code could be executed says nothing about it."""

    def _no_probe(*args, **kwargs):
        raise AssertionError("looked for a sandbox for a run that has no tools")

    monkeypatch.setattr("volante.tools.sandbox.resolve_sandbox_mode", _no_probe)

    result = await _runtime({"m": _Provider("m", "answer")}, [_model("m")]).aanswer("g")

    assert result.status == "success"
    assert "run_python" not in (result.capability_notice or "")
    assert capsys.readouterr().err == ""

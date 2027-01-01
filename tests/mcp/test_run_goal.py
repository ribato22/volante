"""Unit tests for the MCP server's engine-facing logic (no `mcp` dep needed)."""

from __future__ import annotations

import pytest
from volante_mcp import server as server_mod
from volante_mcp.server import _default_runtime_factory, format_result, run_goal

from volante.types import RunResult


class _FakeResult:
    def __init__(self, **kw):
        self.status = kw.get("status", "success")
        self.final = kw.get("final", "hello world")
        self.failed_task = kw.get("failed_task")
        self.cost_usd = kw.get("cost_usd", 0.25)
        self.billed_usd = kw.get("billed_usd", 0.0)
        self.credit_usd = kw.get("credit_usd", 0.25)
        self.duration_ms = kw.get("duration_ms", 61569)
        self.error_code = kw.get("error_code")
        self.error_message = kw.get("error_message")
        self.subscription_calls = kw.get("subscription_calls", 2)
        self.routing_decisions = kw.get(
            "routing_decisions",
            {
                "research": {
                    "selected_model_id": "provider/strong",
                    "executed_model_id": "provider/strong",
                    "objective": "quality",
                }
            },
        )


class _FakeRuntime:
    def __init__(self, res: _FakeResult) -> None:
        self._res = res
        self.seen_goal: str | None = None
        self.calls: list[str] = []

    async def aanswer(self, goal, on_text=None):
        self.calls.append("aanswer")
        self.seen_goal = goal
        return self._res

    async def aexecute(self, goal, on_text=None, on_worker_text=None):
        self.calls.append("aexecute")
        self.seen_goal = goal
        return self._res


async def test_run_goal_maps_runresult_to_dict() -> None:
    res = _FakeResult()
    out = await run_goal("Summarize X", runtime_factory=lambda: _FakeRuntime(res))
    assert out["status"] == "success"
    assert out["final"] == "hello world"
    assert out["billed_usd"] == 0.0
    assert out["credit_usd"] == 0.25
    assert out["duration_ms"] == 61569
    assert out["subscription_calls"] == 2
    assert out["routing_decisions"]["research"]["selected_model_id"] == "provider/strong"


async def test_default_is_one_call() -> None:
    """The same goal cost 5 model calls through MCP and 1 through the CLI, for an
    orchestration that 72 paired runs could not show to be better."""
    rt = _FakeRuntime(_FakeResult())
    await run_goal("x", runtime_factory=lambda: rt)
    assert rt.calls == ["aanswer"]


async def test_orchestrate_opts_into_the_dag() -> None:
    rt = _FakeRuntime(_FakeResult())
    await run_goal("x", orchestrate=True, runtime_factory=lambda: rt)
    assert rt.calls == ["aexecute"]


async def test_run_goal_trims_and_forwards_goal() -> None:
    rt = _FakeRuntime(_FakeResult())
    await run_goal("  do the thing  ", runtime_factory=lambda: rt)
    assert rt.seen_goal == "do the thing"


async def test_run_goal_rejects_empty_goal() -> None:
    with pytest.raises(ValueError):
        await run_goal("   ", runtime_factory=lambda: _FakeRuntime(_FakeResult()))


def test_format_result_success_has_answer_and_ledger() -> None:
    s = format_result(
        {
            "status": "success",
            "final": "the answer",
            "billed_usd": 0.0,
            "credit_usd": 0.25,
            "duration_ms": 61569,
            "subscription_calls": 2,
            "routing_decisions": {
                "research": {
                    "selected_model_id": "provider/strong",
                    "executed_model_id": "provider/strong",
                    "objective": "quality",
                }
            },
        }
    )
    assert "the answer" in s
    assert "cash $0.000000" in s
    assert "plan credit $0.250000" in s
    assert "subscription calls 2" in s
    assert "research: provider/strong (quality)" in s
    assert "61.6s" in s


def test_footer_of_a_one_call_run_names_the_model_not_an_internal_key() -> None:
    s = format_result(
        {
            "status": "success",
            "final": "the answer",
            "routing_decisions": {
                "__direct__": {
                    "selected_model_id": "provider/strong",
                    "executed_model_id": "provider/backup",
                }
            },
        }
    )
    assert "routes: provider/strong → provider/backup (quality)" in s
    assert "__direct__" not in s


def test_format_result_failure_notes_failed_task() -> None:
    s = format_result(
        {
            "status": "failed",
            "final": None,
            "failed_task": "research",
            "billed_usd": 0.0,
            "credit_usd": 0.0,
            "duration_ms": 10,
            "error_code": "provider_error",
            "error_message": "provider unavailable",
        }
    )
    assert "failed" in s.lower()
    assert "research" in s
    assert "provider unavailable" in s


async def test_an_unfinished_answer_reaches_the_calling_agent() -> None:
    """It was paid for, and the agent sees nothing but this string."""
    res = RunResult(
        status="failed",
        final=None,
        partial_artifacts={"direct": "half an ans"},
        failed_task="direct",
        error_message="IncompleteOutputError: stopped at max_tokens",
    )

    s = format_result(await run_goal("x", runtime_factory=lambda: _FakeRuntime(res)))

    assert "stopped at max_tokens" in s
    assert "not a complete answer:\n\nhalf an ans\n" in s


async def test_run_goal_verify_flag_wires_the_runtime_detector() -> None:
    """verify must actually arm the engine's detector, not be a documented no-op."""
    rt = _FakeRuntime(_FakeResult())
    rt.verify_answer = None  # prove the flag, not a pre-set default, decides

    await run_goal("g", verify=False, runtime_factory=lambda: rt)
    assert rt.verify_answer is None

    await run_goal("g", verify=True, runtime_factory=lambda: rt)
    assert rt.verify_answer is True


async def test_run_goal_exposes_the_checks_report() -> None:
    """An opt-in detector costs a real call; its report must survive to the caller."""
    from volante.verify import CheckReport

    res = _FakeResult()
    res.checks = CheckReport(total=4, failed=[("src", "boom")])
    out = await run_goal("g", runtime_factory=lambda: _FakeRuntime(res))
    assert out["checks"] == {
        "ran": True,
        "total": 4,
        "failed": [["src", "boom"]],
        "error": None,
        "all_passed": False,
        "summary": "3/4 derived checks passed",
    }
    assert out["checks"]["summary"] == "3/4 derived checks passed"


async def test_a_verification_that_found_nothing_to_check_says_so() -> None:
    from volante.verify import CheckReport

    res = _FakeResult()
    res.checks = CheckReport()
    s = format_result(await run_goal("g", runtime_factory=lambda: _FakeRuntime(res)))
    assert "checks: no checks derived" in s


async def test_run_goal_checks_is_null_when_verification_did_not_run() -> None:
    # "unverified" must be distinguishable from "missing field" on the wire.
    out = await run_goal("g", runtime_factory=lambda: _FakeRuntime(_FakeResult()))
    assert out["checks"] is None


def test_format_result_surfaces_the_checks_report() -> None:
    s = format_result(
        {
            "status": "success",
            "final": "answer",
            "billed_usd": 0.0,
            "credit_usd": 0.25,
            "duration_ms": 10,
            "subscription_calls": 2,
            "checks": {
                "ran": True,
                "total": 4,
                "failed": [["src", "boom"], ["src2", "no"]],
                "error": None,
                "all_passed": False,
                "summary": "2/4 derived checks passed",
            },
        }
    )
    assert "checks: 2/4 derived checks passed" in s
    assert "✗ src   boom" in s
    assert "✗ src2   no" in s


def test_format_result_omits_checks_when_not_run() -> None:
    s = format_result(
        {
            "status": "success",
            "final": "answer",
            "billed_usd": 0.0,
            "credit_usd": 0.0,
            "duration_ms": 10,
            "subscription_calls": 0,
            "checks": None,
        }
    )
    assert "checks:" not in s
    assert "✗" not in s


async def test_default_factory_uses_shared_verified_bootstrap(monkeypatch) -> None:
    sentinel = lambda: _FakeRuntime(_FakeResult())  # noqa: E731
    seen: dict[str, object] = {}

    monkeypatch.setattr(
        "volante.bootstrap.build_providers_from_env",
        lambda **kwargs: ("registry", "providers", "baseline"),
    )

    async def _verified(registry, providers, model_id, *, prefer):
        seen.update(
            registry=registry,
            providers=providers,
            model_id=model_id,
            prefer=prefer,
        )
        return sentinel

    monkeypatch.setattr("volante.bootstrap.make_verified_runtime_factory", _verified)
    server_mod._reset_factory_cache()
    assert await _default_runtime_factory("cash_protect_quota", orchestrate=True) is sentinel
    assert seen == {
        "registry": "registry",
        "providers": "providers",
        "model_id": "baseline",
        "prefer": "cash_protect_quota",
    }


async def test_one_call_factory_skips_the_live_planner_probe(monkeypatch) -> None:
    """The probe is a real subscription call that only a planner needs."""
    sentinel = lambda: _FakeRuntime(_FakeResult())  # noqa: E731
    seen: list[object] = []

    async def _probe(*args, **kwargs):
        raise AssertionError("probed the planner for a run that plans nothing")

    def _direct(registry, providers, model_id, *, prefer):
        seen.append((registry, providers, model_id, prefer))
        return sentinel

    monkeypatch.setattr(
        "volante.bootstrap.build_providers_from_env",
        lambda **kwargs: ("registry", "providers", "baseline"),
    )
    monkeypatch.setattr("volante.bootstrap.make_verified_runtime_factory", _probe)
    monkeypatch.setattr("volante.bootstrap.make_direct_runtime_factory", _direct)
    server_mod._reset_factory_cache()

    assert await _default_runtime_factory("cheap") is sentinel
    assert seen == [("registry", "providers", "baseline", "cheap")]


def test_format_result_marks_estimated_amounts() -> None:
    # volante_run returns ONLY this text, so the footer is the calling agent's sole cost
    # signal: both amounts must be marked (the flag is run-wide) and the caveat spelled
    # out, rather than a bare marker attached to one ledger.
    marked = format_result(
        {
            "status": "success",
            "final": "answer",
            "billed_usd": 0.42,
            "credit_usd": 0.0,
            "duration_ms": 1000,
            "subscription_calls": 0,
            "cost_estimated": True,
        }
    )
    assert "cash ~$0.420000" in marked
    assert "plan credit ~$0.000000" in marked
    assert "estimated" in marked


def test_format_result_leaves_authoritative_amounts_unmarked() -> None:
    plain = format_result(
        {
            "status": "success",
            "final": "answer",
            "billed_usd": 0.42,
            "credit_usd": 0.0,
            "duration_ms": 1000,
            "subscription_calls": 0,
            "cost_estimated": False,
        }
    )
    assert "cash $0.420000" in plain
    assert "~" not in plain
    assert "estimated" not in plain


def test_format_result_surfaces_a_capability_notice() -> None:
    # The IDE agent never sees this server's stderr; without this line a run whose code
    # execution was disabled is indistinguishable from a full-capability one.
    text = format_result(
        {
            "status": "success",
            "final": "answer",
            "billed_usd": 0.0,
            "credit_usd": 0.0,
            "duration_ms": 10,
            "subscription_calls": 0,
            "capability_notice": "Code execution (run_python) is disabled: no Docker daemon.",
        }
    )
    assert "notice: Code execution (run_python) is disabled" in text


def test_format_result_omits_the_notice_when_fully_capable() -> None:
    text = format_result(
        {
            "status": "success",
            "final": "answer",
            "billed_usd": 0.0,
            "credit_usd": 0.0,
            "duration_ms": 10,
            "subscription_calls": 0,
        }
    )
    assert "notice:" not in text


# --- the factory is built to be reused; the MCP server threw it away ---------- #
# bootstrap.make_verified_runtime_factory runs a LIVE plan-gate probe — one real
# `claude -p` spawn on a subscription-only setup — and its own comment records that
# "a verified factory may serve multiple runs. The live gate happened once, so charge
# it exactly once to the first Runtime created from it". The Web UI reuses it. The MCP
# server rebuilt it per tool call, so an IDE agent paid an extra interactive-quota
# call and ~5 s of latency on every single volante_run, forever, re-verifying what the
# previous call verified seconds earlier. Only orchestrated runs plan, so only they probe.


async def test_default_factory_is_built_once_and_reused(monkeypatch) -> None:
    builds = 0
    sentinel = lambda: _FakeRuntime(_FakeResult())  # noqa: E731

    monkeypatch.setattr(
        "volante.bootstrap.build_providers_from_env",
        lambda **kwargs: ("registry", "providers", "baseline"),
    )

    async def _verified(registry, providers, model_id, *, prefer):
        nonlocal builds
        builds += 1
        return sentinel

    monkeypatch.setattr("volante.bootstrap.make_verified_runtime_factory", _verified)
    server_mod._reset_factory_cache()

    for _ in range(3):
        assert await server_mod._default_runtime_factory(None, orchestrate=True) is sentinel

    assert builds == 1, f"the live preflight ran {builds} times for 3 calls"


async def test_each_objective_and_path_gets_its_own_factory(monkeypatch) -> None:
    """`prefer` changes the Router the factory builds, and a one-call factory was never
    probed for planning, so the cache is keyed by both."""
    seen: list[object] = []

    monkeypatch.setattr(
        "volante.bootstrap.build_providers_from_env",
        lambda **kwargs: ("registry", "providers", "baseline"),
    )

    async def _verified(registry, providers, model_id, *, prefer):
        seen.append((prefer, "dag"))
        return lambda: _FakeRuntime(_FakeResult())

    def _direct(registry, providers, model_id, *, prefer):
        seen.append((prefer, "one call"))
        return lambda: _FakeRuntime(_FakeResult())

    monkeypatch.setattr("volante.bootstrap.make_verified_runtime_factory", _verified)
    monkeypatch.setattr("volante.bootstrap.make_direct_runtime_factory", _direct)
    server_mod._reset_factory_cache()

    await server_mod._default_runtime_factory("quality")
    await server_mod._default_runtime_factory("cheap")
    await server_mod._default_runtime_factory("quality", orchestrate=True)
    await server_mod._default_runtime_factory("quality")

    assert seen == [("quality", "one call"), ("cheap", "one call"), ("quality", "dag")]


async def test_unknown_objective_is_rejected_before_anything_is_paid_for(
    monkeypatch,
) -> None:
    """A wrong guess must not cost a live CLI-agent call.

    Validation used to happen inside Router.__init__, one line AFTER the awaited
    preflight, so `prefer="fast"` burnt a real interactive-quota call and ~5 s before
    reporting a name it could have rejected instantly.
    """

    def _explode(**kwargs):
        raise AssertionError("providers were built for an invalid objective")

    monkeypatch.setattr("volante.bootstrap.build_providers_from_env", _explode)
    server_mod._reset_factory_cache()

    with pytest.raises(ValueError, match="fast"):
        await run_goal("do a thing", prefer="fast")

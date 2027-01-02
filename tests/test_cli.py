from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

import volante.cli as cli
from volante import __version__
from volante.bootstrap import make_direct_runtime_factory
from volante.cost import CostMeter
from volante.providers.base import ProviderError
from volante.providers.cli_agent import CliAgentProvider, CliRunResult
from volante.providers.codex import CodexAdapter
from volante.providers.fake import FakeProvider
from volante.registry import Registry
from volante.runtime import Runtime
from volante.types import (
    CanonicalRequest,
    CanonicalResponse,
    ModelInfo,
    RunResult,
    Task,
    TextBlock,
    Usage,
    text,
)
from volante.worker import Worker


def test_parse_args_defaults() -> None:
    args = cli._parse_args(["build a thing"])
    assert args.goal == "build a thing"
    assert args.list_models is False
    assert args.prefer == "quality"  # CLI default objective: strongest capable model
    assert args.provider is None
    assert args.model is None
    assert args.json is False
    assert args.no_stream is False


def test_parse_args_all_flags() -> None:
    args = cli._parse_args(
        ["g", "--prefer", "local", "-P", "ollama", "--model", "m1", "--json", "--no-stream"]
    )
    assert args.prefer == "local"
    assert args.provider == "ollama"
    assert args.model == "m1"
    assert args.json is True
    assert args.no_stream is True


def test_parse_args_list_models_needs_no_goal() -> None:
    args = cli._parse_args(["--list-models", "--json"])
    assert args.goal is None
    assert args.list_models is True
    assert args.json is True


def test_parse_args_rejects_unknown_prefer() -> None:
    with pytest.raises(SystemExit):  # argparse choices guard
        cli._parse_args(["g", "--prefer", "bogus"])


def test_version_flag_registered_and_exits_cleanly(capsys: pytest.CaptureFixture) -> None:
    # `action="version"` prints to stdout and raises SystemExit(0) -- verify both,
    # without needing a fully wired provider/runtime (this must work even with
    # zero configured providers, since it's an argparse-level action).
    with pytest.raises(SystemExit) as exc_info:
        cli._parse_args(["--version"])
    assert exc_info.value.code == 0
    assert capsys.readouterr().out.strip() == __version__


def test_main_version_flag_exits_zero(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--version"])
    assert exc_info.value.code == 0
    assert capsys.readouterr().out.strip() == __version__


# ---- FakeProvider-backed real Runtime (stubs mirror tests/test_runtime.py) ----
def _resp(txt: str, model: str) -> CanonicalResponse:
    return CanonicalResponse(
        content=[TextBlock(text=txt)],
        usage=Usage(prompt_tokens=1000, completion_tokens=1000),
        model=model,
        stop_reason="end_turn",
        latency_ms=1,
    )


def _model(model_id: str, *, billing: str = "card") -> ModelInfo:
    return ModelInfo(
        id=model_id,
        provider="fake",
        strengths={"coding"},
        context_window=100_000,
        max_output_tokens=4_096,
        supports_tools=False,
        cost_per_1k_in=0.001,
        cost_per_1k_out=0.002,
        billing=billing,  # Phase 2 field; default "card"
    )


class _StubSupervisor:
    def __init__(self, plan: list[Task]) -> None:
        self._plan = plan

    async def plan(self, goal: str, on_text=None) -> list[Task]:
        if on_text is not None:
            on_text("[plan]")
        return list(self._plan)


class _StubRouter:
    def __init__(self, mapping: dict[str, str]) -> None:
        self._mapping = mapping

    def route(self, task: Task) -> str:
        return self._mapping[task.id]

    def route_ranked(self, task: Task) -> list[str]:  # Phase 5 runtime calls this
        return [self._mapping[task.id]]


class _StubProjector:
    def project(self, task: Task, model_id: str, bb: object) -> CanonicalRequest:
        return CanonicalRequest(messages=[text("user", task.description)], max_tokens=64)


class _StubSynthesizer:
    async def synthesize(self, goal: str, bb: object, on_text=None) -> str:
        if on_text is not None:
            on_text("[synth]")
        return "FINAL ANSWER"


class _Raiser:
    def __init__(self, name: str, err: Exception) -> None:
        self.name = name
        self._err = err

    async def complete(self, req: CanonicalRequest) -> CanonicalResponse:
        raise self._err


def _runtime(registry, providers, mapping, plan) -> Runtime:
    cm = CostMeter()
    return Runtime(
        _StubSupervisor(plan),
        _StubRouter(mapping),
        _StubProjector(),
        Worker(providers=providers, cost_meter=cm),
        _StubSynthesizer(),
        registry,
        cm,
    )


def _one_task_runtime(*, billing: str = "card"):
    mid = "m1"
    registry = Registry([_model(mid, billing=billing)])
    providers = {mid: FakeProvider(responses=[_resp("art-1", mid)], name=mid)}
    plan = [Task(id="T1", description="do one", type="code", mode="one_shot")]
    return registry, _runtime(registry, providers, {"T1": mid}, plan)


def test_build_probes_the_planner_only_to_orchestrate(monkeypatch) -> None:
    """The probe is a real call on a subscription-only setup, and only a planner needs it."""
    registry, runtime = _one_task_runtime()
    providers = {"m1": object()}
    monkeypatch.setattr(
        cli,
        "build_providers_from_env",
        lambda **kwargs: (registry, providers, "m1"),
    )
    seen: list[tuple] = []

    async def _verified(got_registry, got_providers, model_id, *, prefer):
        seen.append(("probed", got_registry, got_providers, model_id, prefer))
        return lambda: runtime

    def _direct(got_registry, got_providers, model_id, *, prefer):
        seen.append(("one call", got_registry, got_providers, model_id, prefer))
        return lambda: runtime

    monkeypatch.setattr(cli, "make_verified_runtime_factory", _verified)
    monkeypatch.setattr(cli, "make_direct_runtime_factory", _direct)

    assert cli._build(cli._parse_args(["do one"])) == (registry, runtime)
    assert cli._build(cli._parse_args(["do one", "--orchestrate"])) == (registry, runtime)
    assert seen == [
        ("one call", registry, providers, "m1", "quality"),
        ("probed", registry, providers, "m1", "quality"),
    ]


def test_main_no_stream_success_returns_0(monkeypatch, capsys) -> None:
    registry, runtime = _one_task_runtime()
    monkeypatch.setattr(cli, "_build", lambda args: (registry, runtime))

    code = cli.main(["do one", "--orchestrate", "--no-stream"])

    assert code == 0
    out = capsys.readouterr().out
    assert "status: success" in out
    # 1000/1000 tokens x (0.001 in + 0.002 out) = 0.003, all on a "card" model.
    assert "billed_usd: $0.003000" in out
    assert "credit_usd: $0.000000" in out
    assert "duration_ms:" in out
    assert "route[T1]:" not in out  # legacy stub router has no decision API


def test_main_lists_full_model_inventory_without_running_gate(monkeypatch, capsys) -> None:
    models = [
        _model("provider/a"),
        ModelInfo(
            id="local/b",
            provider="ollama",
            strengths={"coding", "reasoning"},
            context_window=16_384,
            max_output_tokens=2_048,
            supports_tools=False,
            cost_per_1k_in=0,
            cost_per_1k_out=0,
            tier=2,
        ),
    ]
    registry = Registry(models)
    monkeypatch.setattr(
        cli,
        "build_providers_from_env",
        lambda **kwargs: (registry, {model.id: object() for model in models}, models[0].id),
    )

    code = cli.main(["--list-models", "--json"])

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["count"] == 2
    assert [item["id"] for item in payload["models"]] == ["provider/a", "local/b"]


def test_main_failed_status_returns_1(monkeypatch, capsys) -> None:
    mid = "m1"
    registry = Registry([_model(mid)])
    providers = {mid: _Raiser(mid, ProviderError("bad", retryable=False, status=400))}
    plan = [Task(id="T1", description="do one", type="code", mode="one_shot")]
    runtime = _runtime(registry, providers, {"T1": mid}, plan)
    monkeypatch.setattr(cli, "_build", lambda args: (registry, runtime))

    code = cli.main(["do one", "--orchestrate", "--no-stream"])

    assert code == 1
    out = capsys.readouterr().out
    assert "status: failed" in out
    assert "failed_task: T1" in out


def test_main_streams_plan_worker_and_synth(monkeypatch, capsys) -> None:
    registry, runtime = _one_task_runtime()
    monkeypatch.setattr(cli, "_build", lambda args: (registry, runtime))

    code = cli.main(["do one", "--orchestrate"])  # streaming ON by default (no --no-stream)

    assert code == 0
    out = capsys.readouterr().out
    assert "[plan]" in out  # supervisor.plan streamed via on_text
    assert "[T1] art-1" in out  # worker delta labeled by task_id
    assert "[synth]" in out  # synthesizer streamed via on_text


def test_summary_shows_zero_subscription_models_for_card(monkeypatch, capsys) -> None:
    registry, runtime = _one_task_runtime()  # billing="card"
    monkeypatch.setattr(cli, "_build", lambda args: (registry, runtime))

    cli.main(["do one", "--orchestrate", "--no-stream"])

    assert "subscription_models: 0" in capsys.readouterr().out


def test_summary_counts_plan_included_and_records_credit(monkeypatch, capsys) -> None:
    registry, runtime = _one_task_runtime(billing="plan_included")
    monkeypatch.setattr(cli, "_build", lambda args: (registry, runtime))

    cli.main(["do one", "--orchestrate", "--no-stream"])

    out = capsys.readouterr().out
    # Honest label: DISTINCT subscription-billed models seen, not a call count
    # (4 calls to one claude-code model would still report 1 here).
    assert "subscription_models: 1" in out
    # Honesty invariant (§5.3): subscription-only run bills $0 cash, records credit.
    assert "billed_usd: $0.000000" in out
    assert "credit_usd: $0.003000" in out


def test_main_json_summary(monkeypatch, capsys) -> None:
    registry, runtime = _one_task_runtime()
    monkeypatch.setattr(cli, "_build", lambda args: (registry, runtime))

    # NOTE: no --no-stream here -- streaming defaults ON, but --json must suppress it
    # on its own (JSON mode = machine mode: exactly one parseable line, no deltas).
    code = cli.main(["do one", "--orchestrate", "--json"])

    assert code == 0
    out = capsys.readouterr().out
    lines = out.strip("\n").splitlines()
    assert len(lines) == 1  # exactly one line: no "[plan]"/"[T1] art-1"/"[synth]" deltas
    payload = json.loads(lines[0])
    assert payload["status"] == "success"
    assert payload["billed_usd"] == pytest.approx(0.003)
    assert payload["credit_usd"] == pytest.approx(0.0)
    assert payload["subscription_models"] == 0
    assert payload["final"] == "FINAL ANSWER"


class _StubRuntime:
    """Records which path the CLI took."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def aanswer(self, goal, on_text=None, model_ids=None):
        self.calls.append("aanswer")
        if on_text is not None:
            on_text("direct ")
            on_text("answer")
        return _done("direct answer")

    async def aexecute(self, goal, on_text=None, on_worker_text=None):
        self.calls.append("aexecute")
        return _done("orchestrated")


def _done(final: str) -> RunResult:
    return RunResult(status="success", final=final, partial_artifacts={}, failed_task=None)


class _SideBySideRuntime:
    """Two workers whose providers send a few characters at a time, as real ones do."""

    def __init__(self, *synthesis: str) -> None:
        self.synthesis = synthesis

    async def aexecute(self, goal, on_text=None, on_worker_text=None):
        on_text("[the plan]")
        for task, piece in [
            ("t1", "def "),
            ("t2", "# Te"),
            ("t1", "f():\n  "),
            ("t2", "xt\n"),
            ("t1", "  pass"),
        ]:
            on_worker_text(task, piece)
        for piece in self.synthesis:
            on_text(piece)
        return _done("".join(self.synthesis) or "def f():\n    pass")


WORKER_LINES = "[the plan]\n[t1] def f():\n[t2] # Text\n[t1]     pass\n"


def test_workers_side_by_side_are_shown_in_whole_lines(monkeypatch, capsys) -> None:
    """Every piece had its own label, so the text read `[t1] def[t1]  f[t1] ():`."""
    runtime = _SideBySideRuntime("the ", "answer")
    monkeypatch.setattr(cli, "_build", lambda args: (Registry([]), runtime))

    assert cli.main(["do it", "--orchestrate"]) == 0

    assert capsys.readouterr().out.startswith(WORKER_LINES + "the answer")


def test_the_last_line_of_a_worker_is_shown_when_no_text_follows(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "_build", lambda args: (Registry([]), _SideBySideRuntime()))

    assert cli.main(["do it", "--orchestrate"]) == 0

    assert capsys.readouterr().out.startswith(WORKER_LINES + "\n\nFINAL:\n")


def test_a_finished_worker_is_shown_to_its_end_before_the_next_one(monkeypatch, capsys) -> None:
    now = [0.0]

    class _OneAfterTheOther:
        async def aexecute(self, goal, on_text=None, on_worker_text=None):
            on_worker_text("t1", "first\nlast")
            now[0] = 30.0
            on_worker_text("t2", "next\n")
            return _done("answer")

    monkeypatch.setattr(cli, "monotonic", lambda: now[0])
    monkeypatch.setattr(cli, "_build", lambda args: (Registry([]), _OneAfterTheOther()))

    assert cli.main(["do it", "--orchestrate"]) == 0

    assert capsys.readouterr().out.startswith("[t1] first\n[t1] last\n[t2] next\n")


class _InterruptRuntime:
    """Emits some streamed text, then a Ctrl-C mid-run (KeyboardInterrupt)."""

    async def aexecute(self, goal, on_text=None, on_worker_text=None):
        if on_text is not None:
            on_text("partial plan so far")
        raise KeyboardInterrupt


def test_main_keyboard_interrupt_prints_partial_and_returns_130(monkeypatch, capsys) -> None:
    registry = Registry([])
    monkeypatch.setattr(cli, "_build", lambda args: (registry, _InterruptRuntime()))

    code = cli.main(["do one", "--orchestrate"])  # streaming ON so the partial is collected

    assert code == 130  # 128 + SIGINT
    out = capsys.readouterr().out
    assert "partial plan so far" in out  # streamed before the interrupt
    assert "[interrupted]" in out


class _RaisingRuntime:
    """Simulates Supervisor.plan/Synthesizer.synthesize failures (bad API key,
    network error, or a real card planner returning an unparseable plan) escaping
    Runtime.aexecute unhandled -- main() must not let this raise a raw traceback."""

    async def aexecute(self, goal, on_text=None, on_worker_text=None):
        raise ProviderError("bad api key", retryable=False, status=401)


def test_main_planner_provider_error_returns_nonzero_no_traceback(monkeypatch, capsys) -> None:
    registry = Registry([])
    monkeypatch.setattr(cli, "_build", lambda args: (registry, _RaisingRuntime()))

    code = cli.main(["do one", "--orchestrate", "--no-stream"])

    assert code != 0
    err = capsys.readouterr().err
    assert "ProviderError" in err
    assert "bad api key" in err


class _BrokenStdout:
    """Simulates a reader that closed the pipe early (`volante goal | head`)."""

    def write(self, s: str) -> int:
        raise BrokenPipeError()

    def flush(self) -> None:
        raise BrokenPipeError()

    def fileno(self) -> int:
        raise OSError("no real fd under test")


def test_main_broken_pipe_exits_cleanly_without_raising(monkeypatch) -> None:
    registry, runtime = _one_task_runtime()
    monkeypatch.setattr(cli, "_build", lambda args: (registry, runtime))
    monkeypatch.setattr(cli.sys, "stdout", _BrokenStdout())

    code = cli.main(["do one", "--orchestrate", "--no-stream"])  # must not raise BrokenPipeError

    assert code == 0


def test_main_keyboard_interrupt_during_build_returns_130(monkeypatch, capsys) -> None:
    # _build (registry/provider wiring + the §7.1 planner-gate probe) can itself run
    # a live provider call; Ctrl-C there must also exit 130, never a traceback.
    def _raise_build(args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_build", _raise_build)

    code = cli.main(["do one"])

    assert code == 130
    assert "[interrupted]" in capsys.readouterr().out


def test_console_script_declared() -> None:
    root = Path(__file__).resolve().parents[1]  # repo root (tests/ -> ..)
    data = tomllib.loads((root / "pyproject.toml").read_text())
    assert data["project"]["scripts"]["volante"] == "volante.cli:main"
    from volante.cli import main

    assert callable(main)


def test_parse_args_usage_needs_no_goal() -> None:
    args = cli._parse_args(["--usage"])
    assert args.goal is None
    assert args.usage is True


def test_main_usage_reports_disabled_ledger(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv("VOLANTE_USAGE_LOG", "")
    assert cli.main(["--usage"]) == 0
    assert "disabled" in capsys.readouterr().out.lower()


def test_main_usage_lists_recorded_runs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, tmp_path: Path
) -> None:
    from volante.observability import record_run

    monkeypatch.setenv("VOLANTE_USAGE_LOG", str(tmp_path / "usage.jsonl"))
    record_run(
        {"status": "success", "billed_usd": 0.02},
        goal="teach me routing",
        prefer="quality",
        source="mcp",
    )
    assert cli.main(["--usage"]) == 0
    out = capsys.readouterr().out
    assert "teach me routing" in out
    assert "[mcp]" in out


def test_main_usage_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, tmp_path: Path
) -> None:
    from volante.observability import record_run

    monkeypatch.setenv("VOLANTE_USAGE_LOG", str(tmp_path / "usage.jsonl"))
    record_run({"status": "success"}, goal="g", prefer="quality", source="cli")
    assert cli.main(["--usage", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["total_runs"] == 1
    assert payload["runs"][0]["goal"] == "g"


def _result(*, estimated: bool) -> RunResult:
    return RunResult(
        status="success",
        final="hi",
        partial_artifacts={},
        failed_task=None,
        cost_usd=0.003,
        duration_ms=1200,
        billed_usd=0.003,
        credit_usd=0.0,
        cost_estimated=estimated,
    )


def _card_registry() -> Registry:
    return Registry(
        [
            ModelInfo(
                id="m",
                provider="fake",
                strengths={"coding"},
                context_window=1000,
                max_output_tokens=100,
                supports_tools=False,
                cost_per_1k_in=1.0,
                cost_per_1k_out=1.0,
                billing="card",
                tier=3,
            )
        ]
    )


def test_summary_marks_estimated_costs() -> None:
    # The estimate caveat must travel with the dollar figures, not just exist on the
    # RunResult: a reader of the summary would otherwise treat inferred amounts as
    # provider-reported.
    registry = _card_registry()
    marked = cli._summary_lines(_result(estimated=True), registry)[1]
    plain = cli._summary_lines(_result(estimated=False), registry)[1]
    assert "estimated" in marked
    assert "estimated" not in plain


def test_summary_json_exposes_the_estimate_flag() -> None:
    registry = _card_registry()
    marked = json.loads(cli._summary_json(_result(estimated=True), registry))
    plain = json.loads(cli._summary_json(_result(estimated=False), registry))
    assert marked["cost_estimated"] is True
    assert plain["cost_estimated"] is False


def test_summary_json_does_not_drop_the_checks() -> None:
    """--json is machine mode; the checks report must survive the round-trip the
    way the human summary does, or a JSON consumer cannot tell a verified answer
    from an unverified one."""
    from volante.verify import CheckReport

    registry = _card_registry()
    base = _result(estimated=False)
    bare = json.loads(cli._summary_json(base, registry))
    assert bare["checks"] is None

    checked = _result(estimated=False)
    checked.checks = CheckReport(total=4, failed=[("x", "boom")])
    payload = json.loads(cli._summary_json(checked, registry))
    assert payload["checks"] == {
        "ran": True,
        "total": 4,
        "failed": [["x", "boom"]],
        "error": None,
        "all_passed": False,
        "summary": "3/4 derived checks passed",
    }


def test_a_verification_that_found_nothing_to_check_says_so() -> None:
    """The call that should write the checks was paid for, and silence reads like a pass."""
    from volante.verify import CheckReport

    result = _result(estimated=False)
    result.checks = CheckReport()

    lines = cli._summary_lines(result, _card_registry())

    assert any(line.startswith("checks: no checks derived") for line in lines)


def test_usage_listing_marks_estimated_rows_and_totals(tmp_path: Path, monkeypatch, capsys) -> None:
    ledger = tmp_path / "usage.jsonl"
    ledger.write_text(
        json.dumps(
            {
                "ts": "2026-07-27T00:00:00Z",
                "source": "mcp",
                "status": "success",
                "goal": "g",
                "billed_usd": 4.0,
                "credit_usd": 1.0,
                "duration_ms": 10,
                "subscription_calls": 0,
                "cost_estimated": True,
            }
        )
        + "\n"
        + json.dumps(
            {
                "ts": "2026-07-27T00:00:01Z",
                "source": "cli",
                "status": "success",
                "goal": "h",
                "billed_usd": 0.4,
                "credit_usd": 0.1,
                "duration_ms": 10,
                "subscription_calls": 0,
                "cost_estimated": False,
            }
        )
        + "\n"
    )
    monkeypatch.setenv("VOLANTE_USAGE_LOG", str(ledger))

    assert cli.main(["--usage"]) == 0

    out = capsys.readouterr().out
    assert "cash ~$4.0000" in out  # estimated row is marked
    assert "cash  $0.4000" in out  # authoritative row is not
    assert "of which estimated: 1 run(s)" in out  # the aggregate says so too


def test_the_default_answers_in_one_call(monkeypatch, capsys) -> None:
    """One call is the DEFAULT, and it must really be taken.

    Across 72 paired runs orchestration scored -0.047 against it [95% CI -0.135,
    +0.041] at 8.8x the cost — the interval bounds its best case near +0.04. A default
    that quietly still orchestrated would charge an order of magnitude for that.
    """
    runtime = _StubRuntime()
    monkeypatch.setattr(cli, "_build", lambda args: (Registry([]), runtime))

    assert cli.main(["do one"]) == 0
    assert runtime.calls == ["aanswer"]
    assert "direct answer" in capsys.readouterr().out


def test_the_route_line_names_a_task_only_when_there_is_one() -> None:
    """`__direct__` is the key the one call is stored under, not something to show."""
    result = _result(estimated=False)
    result.routing_decisions = {
        "__direct__": {"selected_model_id": "a/x", "executed_model_id": "a/x"},
        "T1": {"selected_model_id": "a/y", "executed_model_id": "a/z"},
    }

    lines = cli._summary_lines(result, Registry([]))

    assert "route: selected=a/x executed=a/x objective=quality" in lines
    assert "route[T1]: selected=a/y executed=a/z objective=quality" in lines


class _Spy:
    """Answers, or raises `error`, and counts how often it was asked."""

    def __init__(self) -> None:
        self.calls = 0
        self.error: Exception | None = None
        self.stop_reason = "end_turn"
        self.text = "answer"
        self.later: list[str] = []  # what it answers after `text`

    async def complete(self, req: CanonicalRequest) -> CanonicalResponse:
        self.calls += 1
        if self.error is not None:
            raise self.error
        if self.calls > 1 and self.later:
            self.text = self.later.pop(0)
        return CanonicalResponse(
            content=[TextBlock(text=self.text)],
            usage=Usage(prompt_tokens=3, completion_tokens=5),
            model="spy",
            stop_reason=self.stop_reason,
            latency_ms=1,
        )

    async def stream(self, req: CanonicalRequest, on_text) -> CanonicalResponse:
        response = await self.complete(req)
        for start in range(0, len(self.text), 4):
            on_text(self.text[start : start + 4])
        return response


def _inventory(monkeypatch, *models: ModelInfo) -> dict[str, _Spy]:
    """Configure the CLI with `models`, the first being the default planner."""
    spies = {model.id: _Spy() for model in models}
    monkeypatch.setattr(
        cli,
        "build_providers_from_env",
        lambda **_: (Registry(list(models)), spies, models[0].id),
    )
    return spies


def _tiered(mid: str, tier: int, provider: str = "a") -> ModelInfo:
    return replace(_priced(mid, 0.001, 0.002), tier=tier, provider=provider)


def test_model_flag_pins_the_one_call_path(monkeypatch, capsys) -> None:
    spies = _inventory(monkeypatch, _tiered("m/big", 4), _tiered("m/small", 1))

    assert cli.main(["--model", "m/small", "--json", "do it"]) == 0

    trace = json.loads(capsys.readouterr().out)["routing_decisions"]["__direct__"]
    assert trace["executed_model_id"] == "m/small"
    assert spies["m/big"].calls == 0


def test_provider_flag_restricts_the_one_call_path(monkeypatch, capsys) -> None:
    """Failover too: it stays with the provider the user named."""
    spies = _inventory(
        monkeypatch,
        _tiered("a/best", 4),
        _tiered("b/first", 3, provider="b"),
        _tiered("b/second", 2, provider="b"),
    )
    spies["b/first"].error = ProviderError("down", retryable=False)

    assert cli.main(["--provider", "b", "--json", "do it"]) == 0

    assert {mid: spy.calls for mid, spy in spies.items()} == {
        "a/best": 0,
        "b/first": 1,
        "b/second": 1,
    }


def test_pinned_model_that_fails_the_hard_filter_is_refused(monkeypatch, capsys) -> None:
    """Answering with some other model would hide that the named one cannot do this."""
    prose = replace(_tiered("m/prose", 1), strengths={"reasoning"})
    spies = _inventory(monkeypatch, _tiered("m/big", 4), prose)

    assert cli.main(["--model", "m/prose", "--no-stream", "do it"]) == 2

    assert "m/prose: missing required strengths ['coding']" in capsys.readouterr().err
    assert [spy.calls for spy in spies.values()] == [0, 0]


@pytest.mark.parametrize(
    "flags",
    [["--model", "typo"], ["--provider", "typo"], ["--provider", "b", "--model", "a/x"]],
)
def test_flags_that_match_no_model_are_a_setup_error(monkeypatch, capsys, flags) -> None:
    spies = _inventory(monkeypatch, _tiered("a/x", 4), _tiered("b/y", 1, provider="b"))

    assert cli.main([*flags, "do it"]) == 2

    assert " ".join(flags) in capsys.readouterr().err
    assert [spy.calls for spy in spies.values()] == [0, 0]


def test_failed_paid_run_is_in_the_ledger(monkeypatch, tmp_path, capsys) -> None:
    """A cut-off answer used to end in an exception: exit 1, and no record of the money."""
    ledger = tmp_path / "usage.jsonl"
    monkeypatch.setenv("VOLANTE_USAGE_LOG", str(ledger))
    _inventory(monkeypatch, _tiered("m", 3))["m"].stop_reason = "max_tokens"

    assert cli.main(["--no-stream", "do it"]) == 1

    (line,) = ledger.read_text(encoding="utf-8").splitlines()
    record = json.loads(line)
    assert record["status"] == "failed"
    assert record["billed_usd"] > 0
    assert "error: incomplete_output" in capsys.readouterr().out


def test_a_streamed_answer_is_printed_once(monkeypatch, capsys) -> None:
    """The default streamed the whole answer and then printed all of it again."""
    _inventory(monkeypatch, _tiered("m", 3))["m"].text = "def slug(s): ..."

    assert cli.main(["do it"]) == 0

    assert capsys.readouterr().out.startswith("def slug(s): ...\n\nstatus: success\n")


def test_final_follows_a_stream_that_held_more_than_the_answer(monkeypatch, capsys) -> None:
    spies = _inventory(monkeypatch, _tiered("m/big", 4), _tiered("m/small", 1))
    spies["m/big"].text, spies["m/big"].stop_reason = "half an ans", "max_tokens"
    spies["m/small"].text = "the whole answer"

    assert cli.main(["do it"]) == 0

    assert "\n\nFINAL:\nthe whole answer\nstatus: success\n" in capsys.readouterr().out


@pytest.mark.parametrize(("second", "shown"), [("def f(): ...", 1), ("def f(", 0)])
def test_only_a_corrected_answer_is_printed_after_the_stream(
    monkeypatch, capsys, second, shown
) -> None:
    """A correction that failed left the first answer, and that one is already on screen."""
    first = "```python\nimport os\n\ndef f(:\n```"
    spy = _inventory(monkeypatch, _tiered("m", 3))["m"]
    spy.text, spy.later = first, [f"```python\nimport os\n\n{second}\n```"]

    assert cli.main(["do it"]) == 0

    out = capsys.readouterr().out
    assert out.startswith(first + "\n")
    assert out.count(first) == 1
    assert out.count("\n\nFINAL:\n") == out.count(second + "\n```\nstatus:") == shown
    assert "\nnotice: " in out


def test_the_summary_of_a_failed_stream_starts_on_its_own_line(monkeypatch, capsys) -> None:
    spy = _inventory(monkeypatch, _tiered("m", 3))["m"]
    spy.text, spy.stop_reason = "half an ans", "max_tokens"

    assert cli.main(["do it"]) == 1

    assert capsys.readouterr().out.startswith("half an ans\n\nstatus: failed")


def test_an_unfinished_answer_is_shown_when_it_was_not_streamed(monkeypatch, capsys) -> None:
    """It was paid for. Streamed, it is on screen; otherwise this is the only way to it."""
    spy = _inventory(monkeypatch, _tiered("m", 3))["m"]
    spy.text, spy.stop_reason = "half an ans", "max_tokens"

    assert cli.main(["--no-stream", "do it"]) == 1
    shown = capsys.readouterr().out
    assert cli.main(["--json", "do it"]) == 1
    payload = json.loads(capsys.readouterr().out)

    assert "UNFINISHED, not a complete answer:\nhalf an ans\nstatus: failed" in shown
    assert (payload["final"], payload["partial_text"]) == (None, "half an ans")


def test_a_codex_answer_in_two_messages_is_printed_once(monkeypatch, capsys) -> None:
    """Codex sends whole messages, and its adapter joins them with a line break."""
    said = [
        {"type": "item.completed", "item": {"type": "agent_message", "text": text}}
        for text in ("Let me think.", "The answer is 4.")
    ]
    usage = {"input_tokens": 1, "output_tokens": 1}
    lines = [json.dumps(event) for event in (*said, {"type": "turn.completed", "usage": usage})]

    async def runner(argv, *, stdin, env, timeout, on_line=None):
        for line in lines:
            on_line(line)
        return CliRunResult("\n".join(lines), "", 0)

    codex = CliAgentProvider(CodexAdapter(), model="", runner=runner)
    model = _tiered("codex/default", 3)
    monkeypatch.setattr(
        cli,
        "build_providers_from_env",
        lambda **_: (Registry([model]), {model.id: codex}, model.id),
    )

    assert cli.main(["2 + 2"]) == 0

    out = capsys.readouterr().out
    assert out.startswith("Let me think.\nThe answer is 4.\n")
    assert out.count("The answer is 4.") == 1


def test_prefer_cheap_is_reported_as_cheap(monkeypatch, capsys) -> None:
    _inventory(monkeypatch, _tiered("m", 3))

    assert cli.main(["--prefer", "cheap", "--no-stream", "do it"]) == 0

    assert "objective=cheap" in capsys.readouterr().out


def test_orchestrate_opts_back_into_the_dag_path(monkeypatch) -> None:
    """Still one flag away, because a tool loop is work a single call cannot do."""
    runtime = _StubRuntime()
    monkeypatch.setattr(cli, "_build", lambda args: (Registry([]), runtime))

    assert cli.main(["--orchestrate", "do one"]) == 0
    assert runtime.calls == ["aexecute"]


def test_the_orchestrate_flag_reaches_the_builder() -> None:
    """The decision is made in _build; a flag the builder never sees does nothing."""
    assert cli._parse_args(["--orchestrate", "g"]).orchestrate is True
    assert cli._parse_args(["g"]).orchestrate is False


def _priced(mid: str, cin: float, cout: float) -> ModelInfo:
    return ModelInfo(
        id=mid,
        provider="openai_compat",
        strengths={"coding"},
        context_window=8000,
        max_output_tokens=1000,
        supports_tools=False,
        cost_per_1k_in=cin,
        cost_per_1k_out=cout,
    )


def test_a_run_priced_at_zero_says_so_next_to_the_zero(monkeypatch, capsys) -> None:
    """The only inaccuracy this meter can produce that LOOKS correct.

    A model configured with no rates — which is what the three-variable quickstart
    gives you — prices every call at zero, so the footer reads $0.000000 while real
    money left the account. The caveat has to sit beside the figure it qualifies,
    not in documentation the reader has already skipped. Once: it used to print twice.
    """
    registry = Registry([_priced("m", 0.0, 0.0)])
    reply = CanonicalResponse(
        content=[TextBlock(text="answer")],
        usage=Usage(prompt_tokens=100, completion_tokens=50),
        model="m",
        stop_reason="end_turn",
        latency_ms=1,
    )
    runtime = make_direct_runtime_factory(registry, {"m": FakeProvider([reply])}, "m")()
    monkeypatch.setattr(cli, "_build", lambda args: (registry, runtime))

    assert cli.main(["g", "--no-stream"]) == 0

    lines = capsys.readouterr().out.splitlines()
    said = [i for i, line in enumerate(lines) if "_COST_IN" in line]
    cost = next(i for i, line in enumerate(lines) if line.startswith("billed_usd: $0.000000"))
    assert said == [cost + 2]
    assert "UNPRICED for m:" in lines[said[0]]


# --- Windows ------------------------------------------------------------------ #
_ANSWERS_WITH_AN_ARROW = """
import volante.cli as cli
from volante.bootstrap import make_direct_runtime_factory
from volante.providers.fake import FakeProvider
from volante.registry import Registry
from volante.types import CanonicalResponse, ModelInfo, TextBlock, Usage

model = ModelInfo(
    id="m", provider="fake", strengths={"coding"}, context_window=100_000,
    max_output_tokens=4_096, supports_tools=False, cost_per_1k_in=0.0, cost_per_1k_out=0.0,
)
reply = CanonicalResponse(
    content=[TextBlock(text="a \u2192 b")], usage=Usage(1, 1), model="m",
    stop_reason="end_turn", latency_ms=1,
)
registry = Registry([model])
factory = make_direct_runtime_factory(registry, {"m": FakeProvider([reply])}, "m", prefer="quality")
cli._build = lambda args: (registry, factory())
raise SystemExit(cli.main(["draw an arrow"]))
"""


def test_piped_output_is_utf8_on_windows() -> None:
    """A pipe gets the legacy code page there, and it cannot encode most model output.

    The run was paid for before the crash. Other systems use UTF-8 already.
    """
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}

    done = subprocess.run(
        [sys.executable, "-c", _ANSWERS_WITH_AN_ARROW], capture_output=True, env=env, timeout=60
    )

    assert done.returncode == 0, done.stderr.decode(errors="replace")
    assert "a \u2192 b" in done.stdout.decode("utf-8")


_MCP_SERVER_THAT_LOGS_AN_ARROW = """
import sys
import volante_mcp

class Server:
    def run(self):
        print("a \u2192 b", file=sys.stderr)

volante_mcp.build_server = Server
volante_mcp.main()
"""


def test_mcp_server_log_is_utf8_on_windows() -> None:
    """The MCP specification says stderr is UTF-8, and the quota warning holds a dash."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}

    done = subprocess.run(
        [sys.executable, "-c", _MCP_SERVER_THAT_LOGS_AN_ARROW],
        capture_output=True,
        env=env,
        timeout=60,
    )

    assert done.returncode == 0, done.stderr.decode(errors="replace")
    assert "a \u2192 b" in done.stderr.decode("utf-8")


@pytest.mark.skipif(os.name != "nt", reason="only Windows looks in the current folder")
@pytest.mark.parametrize("surface", ["cli", "mcp"])
def test_a_program_in_the_current_folder_is_not_run(tmp_path: Path, monkeypatch, surface) -> None:
    """Volante runs inside cloned repos, and one could bring its own docker.exe."""
    shutil.copy(Path(os.environ["SYSTEMROOT"], "System32", "whoami.exe"), tmp_path / "planted.exe")
    monkeypatch.chdir(tmp_path)
    # Registers the restore, then removes it: the surface under test sets it for real.
    monkeypatch.setenv("NoDefaultCurrentDirectoryInExePath", "x")
    monkeypatch.delenv("NoDefaultCurrentDirectoryInExePath")
    assert subprocess.run(["planted"], capture_output=True).returncode == 0  # Windows' default

    if surface == "cli":
        assert cli.main(["--usage"]) == 0
    else:
        import volante_mcp

        class _Server:
            def run(self) -> None: ...

        monkeypatch.setattr(volante_mcp, "build_server", _Server)
        volante_mcp.main()

    with pytest.raises(FileNotFoundError):
        subprocess.run(["planted"], capture_output=True)

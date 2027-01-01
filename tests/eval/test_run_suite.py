from __future__ import annotations

import pytest
from eval.guard import Guard
from eval.harness import run_agentic_single, run_orchestration, run_suite
from eval.tasks import EVAL_SUITE

from eval import guard as guard_module
from eval import harness
from volante.breaker import BREAKER
from volante.providers.base import ProviderError
from volante.providers.fake import FakeProvider
from volante.registry import Registry
from volante.types import (
    CanonicalResponse,
    ModelInfo,
    RunResult,
    TextBlock,
    ToolUseBlock,
    Usage,
)

FENCE = "`" * 3

# Right for some of the hidden cases of both goals used here, `slugify` and `roman`, so it
# beats an empty answer and broken code, which pass none.
_PARTLY_RIGHT = (
    "def slugify(text):\n    return text.lower().replace(' ', '-')\n"
    "def to_roman(n):\n    return 'I' * n\n"
    "def from_roman(s):\n    return len(s)\n"
)
STRONG = f"{FENCE}python\n{_PARTLY_RIGHT}{FENCE}\n"
WEAK = ""

SCORE_KEYS = {"code", "has_tests", "has_readme", "composite"}
ARM_NAMES = {"baseline", "orchestration", "agentic"}
AGG_KEYS = {"wins", "ties", "cost_total", "any_estimated"}

# Kode tool agentic: HANYA menulis solution.py rusak -> skor 0.
_A_WEAK_CODE = "open('solution.py','w').write('def f():\\n    return 1\\n')\n"
_A_MID_CODE = f"open('solution.py','w').write({_PARTLY_RIGHT!r})\n"


def _model(model_id: str = "strong-model") -> ModelInfo:
    return ModelInfo(
        id=model_id,
        provider="anthropic",
        strengths={"coding"},
        context_window=200_000,
        max_output_tokens=4_096,
        supports_tools=True,
        cost_per_1k_in=0.003,
        cost_per_1k_out=0.015,
    )


def _registry() -> Registry:
    return Registry([_model()])


def _text_resp(text_val: str, *, estimated: bool = False) -> CanonicalResponse:
    return CanonicalResponse(
        content=[TextBlock(text=text_val)],
        usage=Usage(10, 20, estimated=estimated),
        model="strong-model",
        stop_reason="end_turn",
        latency_ms=5,
    )


def _tool_resp(code: str) -> CanonicalResponse:
    return CanonicalResponse(
        content=[ToolUseBlock(id="u1", name="run_python", input={"code": code})],
        usage=Usage(10, 20),
        model="strong-model",
        stop_reason="tool_use",
        latency_ms=5,
    )


def _agentic(code: str) -> list[CanonicalResponse]:
    # Loop AgenticWorker mengonsumsi: tool_use -> eksekusi -> end_turn.
    return [_tool_resp(code), _text_resp("done")]


# Biaya baseline per-respons: 10/1000*0.003 + 20/1000*0.015 = 0.00033.
BASE_COST_EACH = 10 / 1000 * 0.003 + 20 / 1000 * 0.015
ORCH_COST_EACH = 0.01


class _StubRuntime:
    """Runtime stand-in: aexecute() mengembalikan RunResult dengan final yang
    ditentukan per-goal (final_for(goal)). Tanpa jaringan."""

    def __init__(self, final_for, *, estimated: bool = False) -> None:
        self._final_for = final_for
        self._estimated = estimated

    async def aexecute(self, goal: str) -> RunResult:
        return RunResult(
            status="success",
            final=self._final_for(goal),
            partial_artifacts={},
            failed_task=None,
            usage_total={"orch": Usage(50, 80, estimated=self._estimated)},
            cost_usd=ORCH_COST_EACH,
            duration_ms=100,
        )


def _factory(final_for, *, estimated: bool = False):
    calls: list[str] = []

    def make_runtime() -> _StubRuntime:
        calls.append("x")
        return _StubRuntime(final_for, estimated=estimated)

    return make_runtime, calls


async def test_run_suite_shape_when_orchestration_is_best():
    make_runtime, _ = _factory(lambda goal: STRONG)
    provider = FakeProvider(
        responses=(
            [_text_resp(WEAK), *_agentic(_A_WEAK_CODE)]
            + [_text_resp(WEAK), *_agentic(_A_WEAK_CODE)]
        )
    )
    result = await run_suite(
        EVAL_SUITE[:2], make_runtime, provider, "strong-model", _registry(), k=1
    )
    assert set(result) == {"per_goal", "aggregate"}
    per_goal = result["per_goal"]
    assert len(per_goal) == 2
    assert [g["id"] for g in per_goal] == ["slugify", "roman"]
    for g in per_goal:
        assert {"id", "winner", "scores"} <= set(g)
        assert set(g["scores"]) == ARM_NAMES
        for arm in ARM_NAMES:
            assert SCORE_KEYS <= set(g["scores"][arm])
        assert g["winner"] == "orchestration"
    agg = result["aggregate"]
    assert AGG_KEYS <= set(agg)
    assert agg["wins"] == {"baseline": 0, "orchestration": 2, "agentic": 0}
    assert agg["ties"] == 0
    assert set(agg["cost_total"]) == ARM_NAMES
    assert agg["cost_total"]["orchestration"] == pytest.approx(2 * ORCH_COST_EACH)
    assert agg["cost_total"]["baseline"] == pytest.approx(2 * BASE_COST_EACH)
    assert agg["any_estimated"] is False


async def test_run_suite_counts_the_goals_an_arm_is_best_on():
    # baseline & orchestration lemah; agentic sebagian benar -> agentic menang.
    make_runtime, _ = _factory(lambda goal: WEAK)
    provider = FakeProvider(
        responses=(
            [_text_resp(WEAK), *_agentic(_A_MID_CODE)] + [_text_resp(WEAK), *_agentic(_A_MID_CODE)]
        )
    )
    result = await run_suite(
        EVAL_SUITE[:2], make_runtime, provider, "strong-model", _registry(), k=1
    )
    agg = result["aggregate"]
    assert agg["wins"]["agentic"] == 2
    assert agg["wins"]["orchestration"] == 0
    assert agg["wins"]["baseline"] == 0


async def test_run_suite_when_each_goal_has_another_best_arm():
    # slugify: orch STRONG -> orch menang; roman: orch lemah, agentic MID -> agentic.
    make_runtime, _ = _factory(lambda goal: STRONG if "slugify" in goal else WEAK)
    provider = FakeProvider(
        responses=(
            [_text_resp(WEAK), *_agentic(_A_WEAK_CODE)] + [_text_resp(WEAK), *_agentic(_A_MID_CODE)]
        )
    )
    result = await run_suite(
        EVAL_SUITE[:2], make_runtime, provider, "strong-model", _registry(), k=1
    )
    agg = result["aggregate"]
    assert agg["wins"]["orchestration"] == 1
    assert agg["wins"]["agentic"] == 1
    assert agg["wins"]["baseline"] == 0


async def test_run_suite_respects_k():
    make_runtime, calls = _factory(lambda goal: STRONG)
    per_iter = [_text_resp(WEAK), *_agentic(_A_WEAK_CODE)]
    provider = FakeProvider(responses=per_iter * 4)
    result = await run_suite(
        EVAL_SUITE[:2], make_runtime, provider, "strong-model", _registry(), k=2
    )
    # make_runtime dipanggil k kali per goal (2 goal * k=2).
    assert len(calls) == 4
    # Aggregate cost includes every physical evaluation run, not only the final
    # repetition for each goal.
    assert result["aggregate"]["cost_total"]["baseline"] == pytest.approx(4 * BASE_COST_EACH)
    assert result["aggregate"]["cost_total"]["orchestration"] == pytest.approx(4 * ORCH_COST_EACH)


async def test_run_suite_any_estimated_flag():
    make_runtime, _ = _factory(lambda goal: STRONG, estimated=True)
    provider = FakeProvider(
        responses=(
            [_text_resp(WEAK), *_agentic(_A_WEAK_CODE)]
            + [_text_resp(WEAK), *_agentic(_A_WEAK_CODE)]
        )
    )
    result = await run_suite(
        EVAL_SUITE[:2], make_runtime, provider, "strong-model", _registry(), k=1
    )
    assert result["aggregate"]["any_estimated"] is True


class _DownFor(FakeProvider):
    """Answers like FakeProvider, except that one call of the baseline arm always fails."""

    def __init__(self, goal_word: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self._goal_word = goal_word

    async def complete(self, req):
        if req.run_id == "baseline" and self._goal_word in req.messages[0].content[0].text:
            raise ProviderError("Overloaded", retryable=True, status=529)
        return await super().complete(req)


async def test_an_outage_is_reported_and_never_scored(monkeypatch):
    """It used to end the suite with a traceback and throw away every goal already paid for."""
    monkeypatch.setattr(guard_module, "RETRY_WAITS_S", ())
    make_runtime, _ = _factory(lambda goal: STRONG)
    guard = Guard(_registry())
    provider = _DownFor("roman", responses=[_text_resp(WEAK), *_agentic(_A_WEAK_CODE)])

    result = await run_suite(
        EVAL_SUITE[:2],
        make_runtime,
        guard.wrap({"strong-model": provider})["strong-model"],
        "strong-model",
        _registry(),
        k=1,
        guard=guard,
    )

    assert [g["id"] for g in result["per_goal"]] == ["slugify"]
    assert result["aggregate"]["void"] == [{"goal": "roman", "run": 0, "reason": "Overloaded"}]


async def test_every_paid_answer_is_handed_over_as_it_arrives():
    """Not after the repeat: stopping it in the last arm would lose the two before."""
    provider = FakeProvider(responses=[_text_resp("an answer"), *_agentic(_A_MID_CODE)])
    rows: list[dict] = []
    handed_over: list[str] = []

    class _Looks(_StubRuntime):
        async def aexecute(self, goal: str) -> RunResult:
            handed_over.extend(row["arm"] for row in rows)
            return await super().aexecute(goal)

    result = await run_suite(
        EVAL_SUITE[:1],
        lambda: _Looks(lambda goal: STRONG),
        provider,
        "strong-model",
        _registry(),
        k=1,
        record=rows.append,
    )

    assert handed_over == ["baseline"]
    assert [(r["goal"], r["run"], r["arm"]) for r in rows] == [
        ("slugify", 0, "baseline"),
        ("slugify", 0, "orchestration"),
        ("slugify", 0, "agentic"),
    ]
    assert rows[0]["result"]["output"] == "an answer"
    assert rows[1]["result"]["final"] == STRONG
    assert "def slugify" in rows[2]["result"]["solution_code"]
    assert 0.0 < rows[2]["score"]["composite"] < 1.0
    arms = result["per_goal"][0]["arms"]
    assert arms["baseline"]["tokens"] == {"in": 10, "out": 20}
    assert arms["orchestration"]["tokens"] == {"in": 50, "out": 80}
    assert arms["agentic"]["tokens"] == {"in": 20, "out": 40}


async def test_a_crash_in_grading_does_not_lose_the_answer(monkeypatch):
    def _crash(*args):
        raise RuntimeError("a bug in the scorer")

    monkeypatch.setattr(harness, "score_task", _crash)
    make_runtime, _ = _factory(lambda goal: STRONG)
    provider = FakeProvider(responses=[_text_resp("an answer")])
    rows: list[dict] = []

    with pytest.raises(RuntimeError, match="a bug in the scorer"):
        await run_suite(
            EVAL_SUITE[:1],
            make_runtime,
            provider,
            "strong-model",
            _registry(),
            k=1,
            record=rows.append,
        )

    assert [row["result"]["output"] for row in rows] == ["an answer"]


async def test_a_row_counts_the_calls_that_the_engine_cut_off():
    """They are billed without a usage figure, so the cost of that run is too low."""
    guard = Guard(_registry())

    class _CutOff(_StubRuntime):
        async def aexecute(self, goal: str) -> RunResult:
            guard.cut_off += 2
            return await super().aexecute(goal)

    provider = FakeProvider(responses=[_text_resp(WEAK), *_agentic(_A_WEAK_CODE)] * 2)
    rows: list[dict] = []

    await run_suite(
        EVAL_SUITE[:1],
        lambda: _CutOff(lambda goal: STRONG),
        provider,
        "strong-model",
        _registry(),
        k=2,
        guard=guard,
        record=rows.append,
    )

    assert [row["cut_off"] for row in rows if row["arm"] == "orchestration"] == [2, 2]


async def test_a_failed_orchestration_says_why():
    class _Failing(_StubRuntime):
        async def aexecute(self, goal: str) -> RunResult:
            run = await super().aexecute(goal)
            run.status, run.final, run.error_message = "failed", None, "planner gave up"
            return run

    provider = FakeProvider(responses=[_text_resp(WEAK), *_agentic(_A_WEAK_CODE)])

    result = await run_suite(
        EVAL_SUITE[:1], lambda: _Failing(lambda g: ""), provider, "strong-model", _registry(), k=1
    )

    arm = result["per_goal"][0]["arms"]["orchestration"]
    assert (arm["errors"], arm["error_sample"]) == (1, "planner gave up")


async def test_no_arm_inherits_an_open_circuit_from_the_one_before():
    """The breaker lives as long as the process, and a CLI run is one process. Here two
    timeouts in one goal would get the next goal refused and scored 0.0."""

    def trip() -> None:
        for _ in range(5):
            BREAKER.record_failure("strong-model", kind="timeout")

    seen: list[bool] = []

    class _Looks(_StubRuntime):
        async def aexecute(self, goal: str) -> RunResult:
            seen.append(BREAKER.is_open("strong-model"))
            return await super().aexecute(goal)

    trip()
    await run_orchestration("g", _Looks(lambda goal: STRONG))
    trip()
    provider = FakeProvider(responses=_agentic(_A_MID_CODE))
    res = await run_agentic_single("g", provider, "strong-model", _registry())

    assert seen == [False]
    assert res.error is None

from __future__ import annotations

import asyncio
import inspect
import json
import socket
from pathlib import Path

import eval.run as run
import pytest
from eval.run import format_report

from eval import calibrate_models, guard, harness
from volante.providers.fake import FakeProvider
from volante.registry import Registry
from volante.router import Router
from volante.runtime import Runtime
from volante.types import CanonicalResponse, ModelInfo, RunResult, Task, TextBlock, Usage

_ARM_NAMES = ("baseline", "orchestration", "agentic")


def _scores(comp: float) -> dict:
    return {"code": comp, "has_tests": 0.0, "has_readme": 0.0, "composite": comp}


def _arm(comp: float, cost: float, ms: int = 1, est: bool = False) -> dict:
    return {"composite": comp, "cost": cost, "ms": ms, "estimated": est}


def _per_goal(
    gid: str,
    winner: str = "orchestration",
    *,
    b: float = 0.3,
    o: float = 0.7,
    a: float = 0.5,
    b_cost: float = 0.002,
    o_cost: float = 0.01,
    a_cost: float = 0.005,
    est: bool = False,
) -> dict:
    return {
        "id": gid,
        "winner": winner,
        "arms": {
            "baseline": _arm(b, b_cost, est=est),
            "orchestration": _arm(o, o_cost),
            "agentic": _arm(a, a_cost),
        },
        "scores": {
            "baseline": _scores(b),
            "orchestration": _scores(o),
            "agentic": _scores(a),
        },
    }


def _result(per_goal: list[dict], *, any_estimated: bool = False) -> dict:
    wins = {n: sum(1 for g in per_goal if g["winner"] == n) for n in _ARM_NAMES}
    ties = sum(1 for g in per_goal if g["winner"] == "tie")
    cost_total = {n: sum(g["arms"][n]["cost"] for g in per_goal) for n in _ARM_NAMES}
    return {
        "per_goal": per_goal,
        "aggregate": {
            "wins": wins,
            "ties": ties,
            "cost_total": cost_total,
            "any_estimated": any_estimated,
        },
    }


def test_format_report_lists_every_goal_id():
    per = [_per_goal("slugify"), _per_goal("roman", winner="baseline")]
    report = format_report(_result(per))
    assert "slugify" in report
    assert "roman" in report


def test_format_report_names_all_three_arms():
    report = format_report(_result([_per_goal("slugify")]))
    for name in _ARM_NAMES:
        assert name in report


def test_format_report_returns_str():
    report = format_report(_result([_per_goal("slugify")]))
    assert isinstance(report, str)
    assert report.strip() != ""


def test_format_report_gives_the_mean_of_each_arm():
    per = [_per_goal("slugify", b=1.0, o=0.5, a=0.0), _per_goal("roman", b=0.5, o=0.5, a=0.5)]
    mean = [line.split() for line in format_report(_result(per)).splitlines() if "MEAN" in line]
    assert mean == [["MEAN", "0.750", "0.500", "0.250"]]


def test_format_report_when_nothing_was_measured():
    result = _result([])
    result["aggregate"]["void"] = [{"goal": "roman", "run": 0, "reason": "Overloaded"}]
    assert "NOT MEASURED: goal(s) [roman]" in format_report(result)


def test_format_report_mentions_estimated_when_flagged():
    per = [_per_goal("slugify", est=True)]
    report = format_report(_result(per, any_estimated=True))
    assert "estimated" in report.lower()


def test_format_report_omits_estimated_when_all_measured():
    report = format_report(_result([_per_goal("slugify")], any_estimated=False))
    assert "estimated" not in report.lower()


def test_format_report_warns_when_agentic_arm_errored():
    # H1 surfacing: aggregate.agentic_errors > 0 harus memunculkan peringatan agar
    # skor 0.0 arm agentic tak dibaca sebagai hasil kapabilitas.
    result = _result([_per_goal("slugify")])
    result["aggregate"]["agentic_errors"] = 2
    report = format_report(result)
    assert "agentic arm failed" in report.lower()
    assert "2 run" in report


def test_format_report_no_agentic_warning_when_clean():
    report = format_report(_result([_per_goal("slugify")]))
    assert "agentic arm failed" not in report.lower()


def test_format_report_warns_when_goal_unmeasured():
    # H2 surfacing: aggregate.unmeasured_goals non-kosong -> peringatan runner rusak.
    result = _result([_per_goal("slugify")])
    result["aggregate"]["unmeasured_goals"] = ["slugify"]
    report = format_report(result)
    assert "no trusted result" in report.lower()
    assert "slugify" in report


def test_format_report_no_unmeasured_warning_when_all_measured():
    report = format_report(_result([_per_goal("slugify")]))
    assert "no trusted result" not in report.lower()


# --- slot provider OpenAI-compatible generik (OPENAI_COMPAT_*) ---------------


def test_openai_compat_from_env_none_when_unset():
    assert run._openai_compat_from_env({}) is None


def test_openai_compat_from_env_standard_defaults():
    # Safe defaults: context 128k, output 8k, tools off, cost 0, derived id.
    info, base_url, api_key, wire = run._openai_compat_from_env(
        {
            "OPENAI_COMPAT_BASE_URL": "https://x/v1",
            "OPENAI_COMPAT_MODEL": "gemini-2.5-flash",
        }
    )
    assert base_url == "https://x/v1"
    assert wire == "gemini-2.5-flash"
    assert api_key == "none"  # placeholder default (endpoint lokal sering tak butuh key)
    assert info.id == "openai-compat/gemini-2.5-flash"
    assert info.provider == "openai_compat"
    assert info.context_window == 128_000
    assert info.max_output_tokens == 8_192
    assert info.supports_tools is False
    assert info.cost_per_1k_in == 0.0
    assert info.cost_per_1k_out == 0.0
    assert info.strengths == {"coding", "reasoning"}


def test_openai_compat_from_env_overrides():
    info, _, api_key, _ = run._openai_compat_from_env(
        {
            "OPENAI_COMPAT_BASE_URL": "https://x/v1",
            "OPENAI_COMPAT_MODEL": "m",
            "OPENAI_COMPAT_KEY": "sk-123",
            "OPENAI_COMPAT_NAME": "google/gemini-flash",
            "OPENAI_COMPAT_CONTEXT": "1000000",
            "OPENAI_COMPAT_MAX_OUTPUT": "65536",
            "OPENAI_COMPAT_TOOLS": "false",
            "OPENAI_COMPAT_COST_IN": "0.0001",
            "OPENAI_COMPAT_COST_OUT": "0.0004",
        }
    )
    assert api_key == "sk-123"
    assert info.id == "google/gemini-flash"
    assert info.context_window == 1_000_000
    assert info.max_output_tokens == 65_536
    assert info.supports_tools is False
    assert info.cost_per_1k_in == 0.0001
    assert info.cost_per_1k_out == 0.0004


def test_openai_compat_from_env_requires_model():
    with pytest.raises(RuntimeError, match="OPENAI_COMPAT_MODEL"):
        run._openai_compat_from_env({"OPENAI_COMPAT_BASE_URL": "https://x/v1"})


def test_openai_compat_model_routable_for_all_task_types():
    # Strengths cover all one-shot types; agentic capability requires explicit opt-in.
    info, *_ = run._openai_compat_from_env(
        {
            "OPENAI_COMPAT_BASE_URL": "https://x/v1",
            "OPENAI_COMPAT_MODEL": "m",
            "OPENAI_COMPAT_TOOLS": "true",
        }
    )
    router = Router(Registry([info]))
    for ttype in ("code", "research", "write", "analyze"):
        task = Task(id="t", description="d", type=ttype, mode="one_shot")
        assert router.route(task) == info.id
    agentic = Task(id="a", description="d", type="code", mode="agentic")
    assert router.route(agentic) == info.id


def test_openai_compat_strengths_are_strict_per_slot_metadata() -> None:
    info, *_ = run._openai_compat_from_env(
        {
            "OPENAI_COMPAT_BASE_URL": "https://x/v1",
            "OPENAI_COMPAT_MODEL": "code-only",
            "OPENAI_COMPAT_STRENGTHS": "coding,debugging",
        }
    )
    assert info.strengths == {"coding", "debugging"}


def test_build_providers_wires_openai_compat_slot(monkeypatch):
    # Slot generik ter-wire: provider + ModelInfo di registry + jadi baseline bila
    # tak ada Anthropic. (Konstruksi OpenAICompatProvider offline -> nol jaringan.)
    for k in ("ANTHROPIC_API_KEY", "MOONSHOT_API_KEY", "OLLAMA_BASE_URL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", "https://x/v1")
    monkeypatch.setenv("OPENAI_COMPAT_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("OPENAI_COMPAT_NAME", "google/gemini-flash")
    registry, providers, baseline = run.build_providers_from_env()
    assert baseline == "google/gemini-flash"
    assert "google/gemini-flash" in providers
    assert registry.get("google/gemini-flash").context_window == 128_000


# --- beberapa slot OpenAI-compatible (OPENAI_COMPAT_* + _2_*/_3_*) ------------


def test_all_openai_compat_none_when_unset():
    assert run._all_openai_compat_from_env({}) == []


def test_all_openai_compat_collects_slot1_and_numbered():
    env = {
        "OPENAI_COMPAT_BASE_URL": "https://a/v1",
        "OPENAI_COMPAT_MODEL": "gemini-flash-latest",
        "OPENAI_COMPAT_NAME": "google/gemini-flash",
        "OPENAI_COMPAT_2_BASE_URL": "https://api.groq.com/openai/v1",
        "OPENAI_COMPAT_2_MODEL": "llama-3.3-70b-versatile",
        "OPENAI_COMPAT_2_NAME": "groq/llama-3.3",
        "OPENAI_COMPAT_2_COST_OUT": "0.0006",
    }
    slots = run._all_openai_compat_from_env(env)
    assert [s[0].id for s in slots] == ["google/gemini-flash", "groq/llama-3.3"]
    info2, base2, _key2, wire2 = slots[1]
    assert base2 == "https://api.groq.com/openai/v1"
    assert wire2 == "llama-3.3-70b-versatile"
    assert info2.cost_per_1k_out == 0.0006  # harga per-slot benar (bukan numpang slot lain)


def test_all_openai_compat_rejects_gap_instead_of_hiding_inventory():
    # Slot 3 without slot 2 is invalid; silently omitting it makes the inventory false.
    env = {
        "OPENAI_COMPAT_BASE_URL": "https://a/v1",
        "OPENAI_COMPAT_MODEL": "m1",
        "OPENAI_COMPAT_3_BASE_URL": "https://c/v1",
        "OPENAI_COMPAT_3_MODEL": "m3",
    }
    with pytest.raises(RuntimeError, match="contiguous"):
        run._all_openai_compat_from_env(env)


def test_openai_compat_tools_rejects_unknown_boolean() -> None:
    with pytest.raises(RuntimeError, match="must be a boolean"):
        run._openai_compat_from_env(
            {
                "OPENAI_COMPAT_BASE_URL": "https://a/v1",
                "OPENAI_COMPAT_MODEL": "m1",
                "OPENAI_COMPAT_TOOLS": "definitely",
            }
        )


def test_all_openai_compat_numbered_slot_requires_model():
    with pytest.raises(RuntimeError, match="OPENAI_COMPAT_2_MODEL"):
        run._all_openai_compat_from_env(
            {
                "OPENAI_COMPAT_BASE_URL": "https://a/v1",
                "OPENAI_COMPAT_MODEL": "m1",
                "OPENAI_COMPAT_2_BASE_URL": "https://b/v1",  # tanpa _2_MODEL
            }
        )


def _clear_provider_env(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "MOONSHOT_API_KEY", "OLLAMA_BASE_URL"):
        monkeypatch.delenv(k, raising=False)
    for n in ("", "_2", "_3", "_4"):
        for suf in ("_BASE_URL", "_MODEL", "_KEY", "_NAME", "_COST_OUT"):
            monkeypatch.delenv(f"OPENAI_COMPAT{n}{suf}", raising=False)


def test_build_providers_wires_multiple_compat_slots(monkeypatch):
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", "https://a/v1")
    monkeypatch.setenv("OPENAI_COMPAT_MODEL", "gemini-flash-latest")
    monkeypatch.setenv("OPENAI_COMPAT_NAME", "google/gemini-flash")
    monkeypatch.setenv("OPENAI_COMPAT_2_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("OPENAI_COMPAT_2_MODEL", "llama-3.3-70b-versatile")
    monkeypatch.setenv("OPENAI_COMPAT_2_NAME", "groq/llama-3.3")
    registry, providers, baseline = run.build_providers_from_env()
    assert baseline == "google/gemini-flash"  # slot 1 dulu -> baseline
    assert {"google/gemini-flash", "groq/llama-3.3"} <= set(providers)
    assert registry.get("groq/llama-3.3").provider == "openai_compat"


def test_build_providers_duplicate_compat_id_raises(monkeypatch):
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", "https://a/v1")
    monkeypatch.setenv("OPENAI_COMPAT_MODEL", "m")
    monkeypatch.setenv("OPENAI_COMPAT_NAME", "dup/x")
    monkeypatch.setenv("OPENAI_COMPAT_2_BASE_URL", "https://b/v1")
    monkeypatch.setenv("OPENAI_COMPAT_2_MODEL", "m2")
    monkeypatch.setenv("OPENAI_COMPAT_2_NAME", "dup/x")  # id sama -> error jelas
    with pytest.raises(RuntimeError, match="duplicate model_id"):
        run.build_providers_from_env()


def test_the_headline_interval_counts_goals_not_repeats() -> None:
    """Five identical runs of one goal are one fact, not five.

    Measured on the repo suite: every arm scored identically across all five runs of
    every goal, so pooling fifteen "pairs" from three goals reported
    +0.333 [+0.063, +0.604] -- an interval excluding zero, built from three distinct
    facts counted five times each. It is the same error this project fixed in
    calibration one release earlier, where `confidence` counted RUNS.
    """
    from eval.run import _pooled_delta

    per_goal = [
        {"series": {"baseline": [1.0] * 5, "orchestration": [1.0] * 5}},
        {"series": {"baseline": [1.0] * 5, "orchestration": [1.0] * 5}},
        {"series": {"baseline": [0.0] * 5, "orchestration": [1.0] * 5}},
    ]

    text = _pooled_delta(per_goal, "orchestration_vs_baseline")

    assert "n=3 GOALS" in text
    assert "INCLUDES zero" in text
    # The per-run figure survives, labelled as what it is and nothing more.
    assert "n=15 runs" in text
    assert "Do NOT read this as the arm comparison" in text


def test_a_single_goal_gets_no_interval_at_all() -> None:
    """One goal cannot bound anything across goals, however many times it is run."""
    from eval.run import _pooled_delta

    text = _pooled_delta(
        [{"series": {"baseline": [0.0] * 20, "orchestration": [1.0] * 20}}],
        "orchestration_vs_baseline",
    )

    assert "no interval across goals is possible" in text
    assert "95% CI" not in text.split("per-run")[0]


def test_eval_refuses_windows_before_paying(monkeypatch) -> None:
    """The scorer cannot run there, so every model call would be paid for nothing."""

    def _paid(*args, **kwargs):
        raise AssertionError("a model call was reached")

    monkeypatch.setattr(run, "build_providers_from_env", _paid)
    monkeypatch.setattr(calibrate_models, "measure", _paid)
    monkeypatch.setattr("os.name", "nt")

    with pytest.raises(SystemExit, match="needs POSIX"):
        asyncio.run(run.main([]))
    with pytest.raises(SystemExit, match="needs POSIX"):
        calibrate_models.main(["--models", "a,b"])


def test_format_report_tells_a_lost_repeat_from_a_goal_without_any() -> None:
    result = _result([_per_goal("slugify")])
    result["aggregate"]["void"] = [
        {"goal": "slugify", "run": 2, "reason": "Overloaded"},
        {"goal": "roman", "run": 0, "reason": "cost cap reached: $1.00 of $1.00"},
        {"goal": "calc", "run": 0, "reason": "cost cap reached: $1.00 of $1.00"},
    ]

    report = format_report(result)

    assert "LOST: 3 repeat(s), on [calc, roman, slugify]. First reason: Overloaded" in report
    assert "NOT MEASURED: goal(s) [calc, roman]" in report


def test_format_report_says_when_orchestration_gave_no_answer() -> None:
    goal = _per_goal("slugify")
    goal["arms"]["orchestration"].update(errors=2, error_sample="planner gave up")

    report = format_report(_result([goal]))

    assert "orchestration gave no answer in 2 run(s)" in report
    assert "planner gave up" in report


ARTIFACTS = Path(run.__file__).parent / "artifacts"


def test_a_published_table_can_be_rebuilt_without_paying(capsys, monkeypatch) -> None:
    monkeypatch.setattr(run, "build_providers_from_env", lambda: pytest.fail("would pay"))

    asyncio.run(run.main(["--report", str(ARTIFACTS / "results-wide-fair.json")]))

    out = capsys.readouterr().out
    assert "-0.034  [95% CI -0.113, +0.045]  n=6 GOALS" in out
    assert "better on 0 goals, equal on 4, worse on 2" in out
    assert "agentic - baseline" in out
    # The file says "baseline" for the equal ones too: a tie went to the cheaper arm then.
    saved = json.loads((ARTIFACTS / "results-wide-fair.json").read_text(encoding="utf-8"))
    assert saved["result"]["aggregate"]["ties"] == 0
    assert "ties=4" in out


def test_the_january_2027_page_says_what_its_files_say(capsys) -> None:
    folder = ARTIFACTS / "2027-01"
    page = (folder / "README.md").read_text(encoding="utf-8")

    asyncio.run(run.main(["--report", *map(str, folder.glob("flash-*.json"))]))

    out = capsys.readouterr().out
    assert "+0.053  [95% CI -0.058, +0.163]  n=19 GOALS" in out
    assert "better on 1 goals, equal on 18, worse on 0" in out
    assert "[95% interval -0.058 to +0.163]" in page
    assert "| Mean score, from 0 to 1 | 0.947 | 1.000 | 0.947 |" in page
    for name in ("flash-1-eval", "flash-1-depth", "flash-1-repo", "glm54-wide"):
        saved = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
        for g in saved["result"]["per_goal"]:
            arms = [g["arms"][a] for a in _ARM_NAMES]
            score = ", ".join(f"{a['composite']:.2f}" for a in arms)
            cents = ", ".join(f"{100 * a['cost']:.1f}" for a in arms)
            seconds = ", ".join(f"{a['ms'] / 1000:.0f}" for a in arms)
            assert f"| `{g['id']}` | {score} | {cents} | {seconds} |" in page


def test_a_suite_split_over_two_runs_reads_as_one(capsys, tmp_path) -> None:
    whole = ARTIFACTS / "results-wide-fair.json"
    halves = []
    for n, part in enumerate((slice(0, 2), slice(2, 6))):
        artifact = json.loads(whole.read_text(encoding="utf-8"))
        artifact["result"]["per_goal"] = artifact["result"]["per_goal"][part]
        halves.append(tmp_path / f"{n}.json")
        halves[n].write_text(json.dumps(artifact), encoding="utf-8")

    asyncio.run(run.main(["--report", str(whole)]))
    expected = capsys.readouterr().out
    asyncio.run(run.main(["--report", *map(str, halves)]))

    assert capsys.readouterr().out == expected
    with pytest.raises(SystemExit, match="each run once"):
        asyncio.run(run.main(["--report", str(whole), str(halves[0])]))


def test_repeats_that_ran_apart_read_as_one_run(capsys, tmp_path) -> None:
    """One round over every goal at a time: a budget that runs out then costs repeats, not
    goals."""
    whole = json.loads((ARTIFACTS / "results-wide-fair.json").read_text(encoding="utf-8"))
    first = whole["result"]["per_goal"][0]
    first["series"]["baseline"] = [1.0, 0.0, 0.5]
    first["scores"]["baseline"]["composite"] = first["arms"]["baseline"]["composite"] = 0.5
    for goal in whole["result"]["per_goal"]:
        for arm in goal["arms"].values():
            arm |= {"errors": 0, "error_sample": None}
    first["arms"]["orchestration"] |= {"errors": 2, "error_sample": "no plan"}
    files = [tmp_path / "whole.json"]
    files[0].write_text(json.dumps(whole), encoding="utf-8")
    for n in range(3):
        artifact = json.loads(files[0].read_text(encoding="utf-8"))
        for goal in artifact["result"]["per_goal"]:
            for name, arm in goal["arms"].items():
                goal["series"][name] = [score := goal["series"][name][n]]
                goal["scores"][name]["composite"] = arm["composite"] = score
                arm["cost"] /= 3
                arm["ms"] += n
                if arm["errors"]:  # in two of the three rounds
                    arm |= {"errors": 1, "error_sample": "no plan"} if n else {"errors": 0}
        files.append(tmp_path / f"round-{n}.json")
        files[-1].write_text(json.dumps(artifact), encoding="utf-8")

    asyncio.run(run.main(["--report", str(files[0])]))
    expected = capsys.readouterr().out
    asyncio.run(run.main(["--report", *map(str, files[1:])]))

    assert capsys.readouterr().out == expected
    assert "gave no answer in 2 run(s)" in expected


def test_a_repeat_with_another_synthesis_is_refused(tmp_path) -> None:
    """A goal that is run again by hand needs the flags of its suite. The score then measures
    something else, and nothing in the table shows it."""
    files = [tmp_path / "round.json", tmp_path / "again.json"]
    for file, synthesis in zip(files, ("assemble", "summarize"), strict=True):
        artifact = json.loads((ARTIFACTS / "results-wide-fair.json").read_text(encoding="utf-8"))
        half = slice(0, 3) if synthesis == "assemble" else slice(3, 6)
        artifact["result"]["per_goal"] = artifact["result"]["per_goal"][half]
        file.write_text(json.dumps(artifact | {"synthesis": synthesis}), encoding="utf-8")

    with pytest.raises(SystemExit, match="one --synthesis"):
        asyncio.run(run.main(["--report", *map(str, files)]))


@pytest.fixture
def paid(monkeypatch) -> FakeProvider:
    """`main` with a fake model and a fake Runtime, so that what it writes can be read."""
    answer = CanonicalResponse([TextBlock("an answer")], Usage(1000, 1000), "m-1", "end_turn", 1)
    provider = FakeProvider(responses=[answer] * 50)
    info = ModelInfo("m", "anthropic", {"coding"}, 200_000, 4_096, True, 0.002, 0.010)

    class _Runtime:
        async def aexecute(self, goal: str) -> RunResult:
            return RunResult("success", "done", {}, None, cost_usd=0.5)

    monkeypatch.setenv("VOLANTE_SANDBOX", "subprocess")
    monkeypatch.setattr(
        run, "build_providers_from_env", lambda: (Registry([info]), {"m": provider}, "m")
    )
    monkeypatch.setattr(run, "make_runtime_factory", lambda *args, **kwargs: _Runtime)
    monkeypatch.setattr(run, "require_posix", harness.require_posix)  # conftest's skip on Windows
    return provider


def test_main_keeps_every_answer_and_what_it_cost(paid, tmp_path, capsys) -> None:
    out = tmp_path / "r.json"

    asyncio.run(run.main(["--goal", "roman", "--k", "1", "--json", str(out)]))

    artifact = json.loads(out.read_text(encoding="utf-8"))
    assert artifact["suite"] == ["roman"]
    assert artifact["reported_models"] == ["m-1"]
    assert artifact["prices_per_1k_usd"] == {"m": [0.002, 0.010]}
    assert artifact["spent_usd"] == pytest.approx(0.024), "one call each for two arms"
    assert (artifact["calls_cut_off"], artifact["calls_broken"]) == (0, 0)
    rows = [json.loads(x) for x in (tmp_path / "r.runs.jsonl").read_text("utf-8").splitlines()]
    assert [r["arm"] for r in rows] == ["baseline", "orchestration", "agentic"]
    assert rows[0]["result"]["output"] == "an answer"


def test_the_result_file_is_strict_json(paid, tmp_path) -> None:
    """One repeat has no detectable effect. Python writes that as `Infinity`, which no strict
    parser reads."""
    out = tmp_path / "r.json"

    asyncio.run(run.main(["--goal", "roman", "--k", "1", "--json", str(out)]))

    def refuse(constant: str) -> None:
        pytest.fail(f"{constant} in the result file")

    json.loads(out.read_text(encoding="utf-8"), parse_constant=refuse)


def test_main_stops_at_the_cap_and_keeps_the_goals_it_finished(paid, tmp_path, capsys) -> None:
    out = tmp_path / "r.json"

    asyncio.run(run.main(["--k", "1", "--max-cost-usd", "0.02", "--json", str(out)]))

    artifact = json.loads(out.read_text(encoding="utf-8"))
    assert [g["id"] for g in artifact["result"]["per_goal"]] == ["slugify"]
    assert len(artifact["result"]["aggregate"]["void"]) == 8
    printed = capsys.readouterr().out
    assert "LOST: 8 repeat(s)" in printed
    assert "spent: $0.0240" in printed


def test_main_has_saved_the_finished_goals_when_a_later_one_crashes(
    paid, tmp_path, monkeypatch
) -> None:
    out = tmp_path / "r.json"
    answers = iter([RunResult("success", "done", {}, None, cost_usd=0.5)])

    class _Runtime:
        async def aexecute(self, goal: str) -> RunResult:
            return next(answers)

    monkeypatch.setattr(run, "make_runtime_factory", lambda *args, **kwargs: _Runtime)

    with pytest.raises(RuntimeError):  # what a coroutine makes of the StopIteration
        asyncio.run(run.main(["--k", "1", "--json", str(out)]))

    artifact = json.loads(out.read_text(encoding="utf-8"))
    assert [g["id"] for g in artifact["result"]["per_goal"]] == ["slugify"]
    assert artifact["suite"][:2] == ["slugify", "roman"]


def test_the_bill_covers_every_file_and_names_what_it_misses(paid, tmp_path, capsys) -> None:
    files = []
    for n, goal in enumerate(("slugify", "roman")):
        files.append(tmp_path / f"{n}.json")
        asyncio.run(run.main(["--goal", goal, "--k", "1", "--json", str(files[n])]))
    artifact = json.loads(files[1].read_text(encoding="utf-8"))
    artifact |= {"calls_cut_off": 3, "calls_broken": 2}
    files[1].write_text(json.dumps(artifact), encoding="utf-8")
    capsys.readouterr()

    asyncio.run(run.main(["--report", *map(str, files)]))

    printed = capsys.readouterr().out
    assert "spent: $0.0480" in printed
    assert "5 call(s) ended without usage" in printed
    assert "3 by the engine's time limit" in printed


@pytest.mark.parametrize(
    "slot",
    [
        {"ANTHROPIC_API_KEY": "test-key", "ANTHROPIC_BASE_URL": "{url}"},
        {
            "OPENAI_COMPAT_BASE_URL": "{url}",
            "OPENAI_COMPAT_MODEL": "m",
            "OPENAI_COMPAT_KEY": "test-key",
            "OPENAI_COMPAT_TOOLS": "true",
        },
    ],
    ids=["claude", "openai-compatible"],
)
def test_a_connection_that_stays_silent_is_a_lost_call(slot, monkeypatch, tmp_path) -> None:
    """Both limits were 120 s. In a worker's call the engine's came first, so an outage that
    sends no error was scored 0.0, and only for orchestration."""
    engine_limit = inspect.signature(Runtime).parameters["call_timeout"].default
    assert getattr(run, "SILENCE_TIMEOUT_S", engine_limit) < engine_limit
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("VOLANTE_SANDBOX", "subprocess")
    monkeypatch.setattr(run, "require_posix", harness.require_posix)
    monkeypatch.setattr(run, "SILENCE_TIMEOUT_S", 0.2)
    monkeypatch.setattr(guard, "RETRY_WAITS_S", ())
    out = tmp_path / "r.json"

    with socket.create_server(("127.0.0.1", 0)) as silent:
        url = f"http://127.0.0.1:{silent.getsockname()[1]}"
        for name, value in slot.items():
            monkeypatch.setenv(name, value.format(url=url))
        args = ["--goal", "roman", "--k", "1", "--json", str(out)]
        asyncio.run(asyncio.wait_for(run.main(args), timeout=20))

    result = json.loads(out.read_text(encoding="utf-8"))["result"]
    assert [v["goal"] for v in result["aggregate"]["void"]] == ["roman"]
    assert result["per_goal"] == []


def test_main_never_overwrites_a_paid_run(paid, tmp_path) -> None:
    for name in ("r.json", "r.runs.jsonl"):
        (tmp_path / name).write_text("paid for", encoding="utf-8")
        with pytest.raises(SystemExit, match="already exists"):
            asyncio.run(run.main(["--json", str(tmp_path / "r.json")]))
        (tmp_path / name).unlink()
    assert paid._index == 0


def test_main_refuses_a_fan_out_that_would_wait_forever(paid) -> None:
    with pytest.raises(SystemExit, match="--fan-out must be at least 1"):
        asyncio.run(run.main(["--fan-out", "0"]))
    assert paid._index == 0


def test_main_refuses_a_goal_the_suite_does_not_have(paid) -> None:
    with pytest.raises(SystemExit, match="no goal 'rmoan' in suite 'eval'"):
        asyncio.run(run.main(["--goal", "rmoan"]))
    assert paid._index == 0


def test_main_can_keep_the_engine_within_the_parallel_calls_an_account_allows(
    paid, monkeypatch, tmp_path
) -> None:
    used = []

    class _Runtime:
        fan_out = 3

        async def aexecute(self, goal: str) -> RunResult:
            used.append(self.fan_out)
            return RunResult("success", "done", {}, None, cost_usd=0.5)

    monkeypatch.setattr(run, "make_runtime_factory", lambda *args, **kwargs: _Runtime)
    saved = []
    for n, flag in enumerate(([], ["--fan-out", "1"])):
        out = tmp_path / f"{n}.json"
        asyncio.run(run.main(["--goal", "roman", "--k", "1", "--json", str(out), *flag]))
        saved.append(json.loads(out.read_text(encoding="utf-8"))["fan_out"])

    assert used == [3, 1]
    assert saved == [None, 1]

"""Runner manual untuk eval-suite: banding orkestrasi vs baseline atas EVAL_SUITE.

Dijalankan langsung oleh user (butuh API/Ollama nyata): konfigurasi provider
dibaca dari env, lalu run_suite dieksekusi dan laporannya dicetak. `format_report`
bersifat murni (tanpa jaringan) dan itulah bagian yang di-unit-test; `main()` +
`build_providers_from_env()` menyentuh jaringan dan dijalankan manual. Wiring provider
(`build_providers_from_env`, `make_runtime_factory`, helper OpenAI-compat) kini tinggal
di `volante.bootstrap` dan hanya di-re-export di sini agar `run.<name>` tetap resolve.

Contoh::

    ANTHROPIC_API_KEY=sk-... uv run python -m eval.run
"""

from __future__ import annotations

import asyncio
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.guard import Guard
from eval.harness import EVAL_K, aggregate, compare_arms, require_posix, run_suite
from eval.tasks import EVAL_SUITE

from volante import __version__
from volante.bootstrap import (
    _all_openai_compat_from_env,  # noqa: F401  re-export utk tests/eval/test_run.py
    _openai_compat_from_env,  # noqa: F401  re-export utk tests/eval/test_run.py
    build_providers_from_env,
    make_runtime_factory,
)
from volante.providers.anthropic import AnthropicProvider
from volante.providers.openai_compat import OpenAICompatProvider
from volante.runtime import Runtime

# How long a connection may be silent. It has to end before the time that the engine gives a
# call: otherwise the engine's limit comes first, and an outage that sends no error is scored
# as a failure of orchestration. Much less would end healthy calls, because an API can hold a
# tool's argument back until all of it is written.
SILENCE_TIMEOUT_S = 300.0


def _pooled_delta(per_goal: list[dict], key: str) -> str | None:
    """The paired interval, with the GOAL as the unit — plus the per-run one, labelled.

    The per-run interval was the headline here and it was wrong. Runs within a goal are
    not independent observations of "does this arm help": on the repo suite every arm
    scored identically across all five runs of every goal, so pooling fifteen "pairs"
    from three goals reported +0.333 [+0.063, +0.604] — an interval that excludes zero
    built from three distinct facts counted five times each. By goal it is
    +0.333 [-1.101, +1.768], which includes zero and is the honest statement.

    This is the same error this project fixed in calibration one release earlier, where
    `confidence` counted RUNS and five repeats of one goal read as five observations.
    The unit a claim generalises over is the goal; repeats reduce measurement error
    inside a goal and extend the claim to nothing. The per-run figure is still printed
    because it is a real bound on within-goal noise — just not on the arm comparison.
    """
    from eval.stats import paired_delta

    arm = key.split("_vs_")[0]
    run_base: list[float] = []
    run_other: list[float] = []
    goal_base: list[float] = []
    goal_other: list[float] = []
    for g in per_goal:
        series = g.get("series")
        if not series or arm not in series:
            return None
        base_runs = series["baseline"]
        other_runs = series[arm]
        if not base_runs or not other_runs:
            return None
        run_base.extend(base_runs)
        run_other.extend(other_runs)
        goal_base.append(sum(base_runs) / len(base_runs))
        goal_other.append(sum(other_runs) / len(other_runs))
    if len(run_base) < 2:
        return None

    lines: list[str] = []
    if len(goal_base) >= 2:
        by_goal = paired_delta(goal_base, goal_other)
        verdict = (
            "the interval excludes zero"
            if by_goal.significant
            else "the interval INCLUDES zero — this is not evidence of a difference"
        )
        lines.append(
            f"{by_goal.mean:+.3f}  [95% CI {by_goal.ci_low:+.3f}, "
            f"{by_goal.ci_high:+.3f}]  n={by_goal.n} GOALS\n"
            f"  {verdict}. Smallest effect this many goals could have detected: "
            f"±{by_goal.detectable:.3f}"
        )
        gains = [other - base for base, other in zip(goal_base, goal_other, strict=True)]
        better, worse = sum(d > 1e-9 for d in gains), sum(d < -1e-9 for d in gains)
        lines.append(
            f"  better on {better} goals, equal on {len(gains) - better - worse}, worse on {worse}"
        )
    else:
        lines.append(
            f"only {len(goal_base)} goal(s): no interval across goals is possible, and "
            "a per-run interval would describe repeats rather than the arms"
        )

    per_run = paired_delta(run_base, run_other)
    lines.append(
        f"  per-run, for within-goal noise only: {per_run.mean:+.3f} "
        f"[{per_run.ci_low:+.3f}, {per_run.ci_high:+.3f}] n={per_run.n} runs. "
        "Do NOT read this as the arm comparison: repeats of one goal are not "
        "independent evidence about arms."
    )
    return "\n".join(lines)


def format_report(result: dict) -> str:
    """Render hasil run_suite 3-arm jadi tabel per-goal + agregat.

    There is no overall verdict: the plurality of goals said "BASELINE" about equal scores.
    The two intervals are the result.

    Kolom composite per arm (baseline/orchestration/agentic) diambil dari
    g["scores"][arm]["composite"]; pemenang per goal dari g["winner"]. Bila
    aggregate.any_estimated True, tambahkan peringatan memuat kata "estimated"
    (sebagian biaya ditaksir karena provider tak mengirim usage)."""
    per_goal = result["per_goal"]
    agg = result["aggregate"]

    header = f"{'GOAL':<19}{'WINNER':<15}{'BASE':>7}{'ORCH':>7}{'AGEN':>7}"
    lines: list[str] = [header, "-" * len(header)]
    for g in per_goal:
        s = g["scores"]
        lines.append(
            f"{g['id']:<19}{g['winner']:<15}"
            f"{s['baseline']['composite']:>7.2f}"
            f"{s['orchestration']['composite']:>7.2f}"
            f"{s['agentic']['composite']:>7.2f}"
        )
    lines.append("-" * len(header))
    if per_goal:
        means = (
            sum(g["scores"][arm]["composite"] for g in per_goal) / len(per_goal)
            for arm in ("baseline", "orchestration", "agentic")
        )
        lines.append(f"{'MEAN':<34}" + "".join(f"{mean:>7.3f}" for mean in means))
    wins = agg["wins"]
    lines.append(
        f"wins: baseline={wins['baseline']}  "
        f"orchestration={wins['orchestration']}  "
        f"agentic={wins['agentic']}  ties={agg['ties']}"
    )
    cost = agg["cost_total"]
    lines.append(
        f"totals: baseline ${cost['baseline']:.6f}  "
        f"orchestration ${cost['orchestration']:.6f}  "
        f"agentic ${cost['agentic']:.6f}"
    )

    # Three numbers published from this harness had to be corrected downward because a
    # point estimate read as a finding, so the interval now travels with it.
    for arm in ("orchestration", "agentic"):
        pooled = _pooled_delta(per_goal, f"{arm}_vs_baseline")
        if pooled is not None:
            lines.append("")
            lines.append(f"{arm} - baseline, paired over every run:")
            lines.append(f"  {pooled}")
    if agg["any_estimated"]:
        lines.append(
            "WARNING: some costs are estimated (a provider returned no usage); "
            "treat the cost comparison with caution."
        )
    void = agg.get("void", [])
    if void:
        goals = {v["goal"] for v in void}
        lines.append(
            f"LOST: {len(void)} repeat(s), on [{', '.join(sorted(goals))}]. "
            f"First reason: {void[0]['reason']}"
        )
        missing = sorted(goals - {g["id"] for g in per_goal})
        if missing:
            lines.append(f"NOT MEASURED: goal(s) [{', '.join(missing)}]: every repeat was lost.")
    unanswered = [g["arms"]["orchestration"] for g in per_goal]
    unanswered = [arm for arm in unanswered if arm.get("errors")]
    if unanswered:
        lines.append(
            f"NOTE: orchestration gave no answer in {sum(a['errors'] for a in unanswered)} "
            f"run(s), scored 0.0. First reason: {unanswered[0]['error_sample']}"
        )
    agentic_errors = agg.get("agentic_errors", 0)
    if agentic_errors:
        lines.append(
            f"WARNING: agentic arm failed {agentic_errors} run(s) with a terminal "
            "error (infra/provider or loop-exhausted); its 0.0 scores may reflect "
            "failure, not capability — do not read them as a capability result."
        )
    unmeasured = agg.get("unmeasured_goals", [])
    if unmeasured:
        joined = ", ".join(unmeasured)
        lines.append(
            f"WARNING: goal(s) [{joined}] produced NO trusted result on ANY arm — "
            "the reference runner likely crashed/emitted nothing (a broken scorer, "
            "not a real 0.0). These scores are harness artifacts; fix the runner "
            "before trusting the table."
        )
    return "\n".join(lines)


def _merge(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """The repeats of one goal that ran apart, as one entry with what the report reads."""
    if len(runs) == 1:
        return runs[0]
    series = {arm: [s for run in runs for s in run["series"][arm]] for arm in runs[0]["series"]}
    arms = {}
    for arm, scores in series.items():
        parts = [run["arms"][arm] for run in runs]
        samples = [part["error_sample"] for part in parts if part.get("error_sample")]
        arms[arm] = {
            "composite": sum(scores) / len(scores),
            "cost": sum(part["cost"] for part in parts),
            "estimated": any(part["estimated"] for part in parts),
            "measured": any(part["measured"] for part in parts),
            "errors": sum(part.get("errors", 0) for part in parts),
            "error_sample": samples[0] if samples else None,
        }
    return {"id": runs[0]["id"], "arms": arms, "scores": arms, "series": series}


def _report(artifacts: list[dict[str, Any]]) -> str:
    """Several artifacts as one table: processes can share a suite, and rounds its repeats."""
    if len({a["planner_model_id"] for a in artifacts}) > 1:
        raise SystemExit("--report needs artifacts of one model")
    kinds = {(a.get("suite_name"), a.get("synthesis")) for a in artifacts}
    if len(kinds) > len({suite for suite, _ in kinds}):
        raise SystemExit("--report needs one --synthesis in a suite: it changes what is scored")
    runs: dict[str, list[dict[str, Any]]] = {}
    for goal in (goal for a in artifacts for goal in a["result"]["per_goal"]):
        same = runs.setdefault(goal["id"], [])
        if goal in same or (same and not ("series" in goal and "series" in same[0])):
            raise SystemExit("--report needs each run once, and repeats need their series")
        same.append(goal)
    per_goal = [_merge(same) for same in runs.values()]
    for goal in per_goal:
        goal["winner"] = compare_arms(goal["arms"])["winner"]  # old files gave a tie to the cheaper
    void = [v for a in artifacts for v in a["result"]["aggregate"].get("void", [])]
    lines = [format_report({"per_goal": per_goal, "aggregate": aggregate(per_goal, void)})]
    if all("spent_usd" in a for a in artifacts):
        lines.append(f"spent: ${sum(a['spent_usd'] for a in artifacts):.4f}, lost repeats included")
        cut_off = sum(a["calls_cut_off"] for a in artifacts)
        broken = sum(a.get("calls_broken", 0) for a in artifacts)
        if cut_off + broken:
            lines.append(
                f"NOTE: {cut_off + broken} call(s) ended without usage: {cut_off} by the engine's "
                f"time limit, {broken} by a broken connection. What they cost is missing here."
            )
    return "\n".join(lines)


async def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(
        prog="eval",
        description="3-arm suite: baseline vs orchestration vs agentic-single.",
    )
    parser.add_argument(
        "--json",
        metavar="FILE",
        default=None,
        help=(
            "also write the complete result as JSON — a self-describing artifact "
            "(models, k, per-goal scores, costs) so a published number can be traced "
            "back to the run that produced it. It is saved after every goal, and every "
            "arm's full output goes to the same name with .runs.jsonl as it arrives. A file "
            "that exists already is never overwritten"
        ),
    )
    parser.add_argument(
        "--report",
        nargs="+",
        metavar="FILE",
        help="print the table for the goals in these artifacts and stop: no model is called",
    )
    parser.add_argument(
        "--goal",
        action="append",
        metavar="ID",
        help="run only this goal of the suite; repeat it for more than one",
    )
    parser.add_argument(
        "--max-cost-usd",
        type=float,
        default=math.inf,
        metavar="USD",
        help=(
            "send no further call once this much is spent. Calls already under way finish, "
            "so the bill can end slightly above it; what was not measured is listed"
        ),
    )
    parser.add_argument(
        "--k",
        type=int,
        default=EVAL_K,
        help=(
            f"runs per goal per arm (default {EVAL_K}). A small k cannot separate a real "
            "difference from run-to-run noise; raise it before believing a narrow result"
        ),
    )
    parser.add_argument(
        "--fan-out",
        type=int,
        metavar="N",
        help=(
            "workers that the engine runs at a time (default: the engine's own). Lower it when "
            "the account allows fewer parallel calls: orchestration then only takes longer"
        ),
    )
    parser.add_argument(
        "--suite",
        choices=("eval", "depth", "repo", "wide"),
        default="eval",
        help=(
            "which goals to run (default eval, the nine-goal suite every published "
            "artifact measured). 'depth' is the guardkit goal, which scores stated "
            "edge-case requirements rather than the happy path. 'repo' hands the model "
            "an existing project and asks for a change, scoring it as change x "
            "regression — the only suite here that can see a model breaking something "
            "nobody asked it to touch. 'wide' is its six-goal subset where one change "
            "must land in six files with independent parts, which is the only shape "
            "where decomposition has a structural case at all"
        ),
    )
    parser.add_argument(
        "--synthesis",
        choices=("summarize", "assemble"),
        default="summarize",
        help=(
            "how the orchestration arm turns artifacts into a final answer (default "
            "summarize). 'assemble' concatenates them with no model call, which is "
            "what a goal whose PRODUCT is the artifact wants — a summarising pass "
            "would funnel every worker's output back through one bounded call"
        ),
    )
    args = parser.parse_args(argv)
    if args.report:
        print(_report([json.loads(Path(p).read_text(encoding="utf-8")) for p in args.report]))
        return
    if args.k < 1:
        raise SystemExit("--k must be at least 1")
    if args.fan_out is not None and args.fan_out < 1:
        raise SystemExit("--fan-out must be at least 1")
    if args.suite == "depth":
        from eval.tasks_depth import DEPTH_SUITE

        suite = DEPTH_SUITE
    elif args.suite == "repo":
        from eval.tasks_repo import REPO_SUITE

        suite = REPO_SUITE
    elif args.suite == "wide":
        from eval.tasks_repo import WIDE_SUITE

        suite = WIDE_SUITE
    else:
        suite = EVAL_SUITE
    for goal_id in args.goal or ():
        if goal_id not in {t.id for t in suite}:
            raise SystemExit(f"no goal {goal_id!r} in suite {args.suite!r}")
    if args.goal:
        suite = [t for t in suite if t.id in args.goal]

    artifact_path = Path(args.json).expanduser() if args.json else None
    runs_path = artifact_path.with_suffix(".runs.jsonl") if artifact_path else None
    for path in (artifact_path, runs_path):
        if path is not None and path.exists():
            raise SystemExit(f"{path} already exists, and a paid run is not overwritten")

    def record(row: dict[str, Any]) -> None:
        if runs_path is not None:
            runs_path.parent.mkdir(parents=True, exist_ok=True)
            with runs_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, default=str) + "\n")

    require_posix()
    # The agentic arm executes model-written code, so the suite cannot run without a
    # sandbox. Check BEFORE any provider call: failing here costs nothing, while failing
    # mid-suite would waste the money already spent on the earlier arms.
    from volante.tools.sandbox import resolve_sandbox_mode

    mode, reason = resolve_sandbox_mode()
    if mode == "unavailable":
        raise SystemExit(f"eval needs a code-execution sandbox: {reason}")

    registry, providers, model_id = build_providers_from_env()
    for provider in providers.values():
        if isinstance(provider, AnthropicProvider | OpenAICompatProvider):
            provider._client = provider._client.with_options(timeout=SILENCE_TIMEOUT_S)
    guard = Guard(registry, max_usd=args.max_cost_usd)
    providers = guard.wrap(providers)
    factory = make_runtime_factory(registry, providers, model_id, synthesis=args.synthesis)

    def make_runtime() -> Runtime:
        runtime = factory()
        if args.fan_out is not None:
            runtime.fan_out = args.fan_out
        return runtime

    per_goal: list[dict[str, Any]] = []
    void: list[dict[str, Any]] = []
    for task in suite:
        part = await run_suite(
            [task],
            make_runtime,
            providers[model_id],
            model_id,
            registry,
            k=args.k,
            guard=guard,
            record=record,
        )
        per_goal += part["per_goal"]
        void += part["aggregate"]["void"]
        artifact = {
            "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
            "volante_version": __version__,
            "planner_model_id": model_id,
            "inventory": sorted(m.id for m in registry.all()),
            "reported_models": sorted(guard.reported_models),
            "prices_per_1k_usd": {
                m.id: [m.cost_per_1k_in, m.cost_per_1k_out] for m in registry.all()
            },
            # Everything paid, void comparisons included. A call that the engine's time limit
            # or a broken connection ended sent no usage back, so it is only counted.
            "spent_usd": guard.spent_usd,
            "calls_cut_off": guard.cut_off,
            "calls_broken": guard.broken,
            "k": args.k,
            "fan_out": args.fan_out,  # None: the engine's own
            # Recorded because they change what the number MEANS: a score is only
            # comparable to another score from the same goals and the same synthesis.
            "suite_name": args.suite,
            "synthesis": args.synthesis,
            "suite": [t.id for t in suite],
            "result": {"per_goal": per_goal, "aggregate": aggregate(per_goal, void)},
        }
        if artifact_path is not None:  # after every goal, so that a crash loses at most one
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_text(
                json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
    print(_report([artifact]))
    if artifact_path is not None:
        print(f"\nwrote {artifact_path} and {runs_path}")


if __name__ == "__main__":
    asyncio.run(main())

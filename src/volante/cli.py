from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import sys
from time import monotonic
from typing import Any

from volante import __version__
from volante.bootstrap import (
    build_providers_from_env,
    make_direct_runtime_factory,
    make_verified_runtime_factory,
)
from volante.registry import Registry
from volante.router import NoEligibleModelError
from volante.runtime import Runtime
from volante.types import RunResult

# The four routing objectives; the user-facing default is quality.
_PREFER_CHOICES = ("cash_protect_quota", "quality", "local", "cheap")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="volante",
        description="Send GOAL to one of your configured models and print the answer.",
    )
    parser.add_argument(
        "--version",
        action="version",
        # Use the in-package single source of truth (hatch derives the built
        # distribution version from this), so it is independent of the PyPI
        # distribution name (`volante`).
        version=__version__,
    )
    parser.add_argument("goal", nargs="?", help="what you want done")
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="list every configured/detected model in Volante's routing inventory and exit",
    )
    parser.add_argument(
        "--orchestrate",
        action="store_true",
        help=(
            "plan a task DAG, run the tasks, and synthesize — instead of answering in "
            "one call. Needed when the goal requires a TOOL LOOP (running code, reading "
            "a file, fetching a URL), which a single call cannot do. Otherwise it costs "
            "several times as much for no demonstrated gain: 8.8x across 72 paired runs in "
            "2026 (difference -0.047, 95%% CI [-0.135, +0.041]), and 5.5x over 19 goals with "
            "GLM-5.3-Flash in January 2027 (+0.053, 95%% CI [-0.058, +0.163])"
        ),
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help=(
            "check the answer by RUNNING it: derive assertions from your goal, execute "
            "them against the result in the sandbox, and report which passed. Costs one "
            "extra model call. A clean report is evidence, not a guarantee — measured "
            "against edit-shaped defects it caught 5 of 6 — and a failing check can be "
            "the CHECK being wrong. Read them; do not just count them"
        ),
    )
    parser.add_argument(
        "--usage",
        action="store_true",
        help="show the recent usage ledger (~/.volante/usage.jsonl) and exit",
    )
    parser.add_argument(
        "--calibrate",
        metavar="MEASUREMENTS_JSON",
        default=None,
        help=(
            "convert your measured per-model scores into a quality-profiles file the "
            "router can use as evidence, then exit (see --calibrate-out)"
        ),
    )
    parser.add_argument(
        "--calibrate-out",
        metavar="FILE",
        default="quality-profiles.json",
        help="where --calibrate writes the profiles (default: quality-profiles.json)",
    )
    parser.add_argument(
        "--calibrate-source",
        metavar="LABEL",
        default=None,
        help="provenance label recorded in each profile (default: the input filename)",
    )
    parser.add_argument(
        "--calibrate-feedback",
        metavar="LEDGER",
        action="append",
        default=[],
        help=(
            "also merge verified runs recorded in this feedback ledger into the "
            "measurements before building profiles; repeatable. When omitted, the "
            "default ledger (~/.volante/feedback.jsonl, written by --verify runs) is "
            "merged automatically if it exists. Only runs whose derived checks ALL "
            "passed become evidence — a run the detector flagged is often flagged "
            "because its own CHECK was wrong"
        ),
    )
    parser.add_argument(
        "--no-calibrate-feedback",
        action="store_true",
        help="never merge a feedback ledger, even the default one",
    )
    parser.add_argument(
        "--prefer",
        choices=_PREFER_CHOICES,
        default="quality",
        help=(
            "routing objective (default: quality — best predicted task fit from "
            "the configured inventory). cash_protect_quota reserves subscription "
            "quota; local prioritizes local models; cheap prioritizes configured price"
        ),
    )
    parser.add_argument(
        "--provider",
        "-P",
        default=None,
        help=(
            "answer only with this provider's models "
            "(with --orchestrate: plan and synthesize with them)"
        ),
    )
    parser.add_argument(
        "--model",
        metavar="ID",
        default=None,
        help="answer only with this model (with --orchestrate: plan and synthesize with it)",
    )
    parser.add_argument(
        "--json", action="store_true", help="print the run summary as one JSON line"
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="print the answer once it is complete instead of streaming it",
    )
    args = parser.parse_args(argv)
    if args.goal is None and not (args.list_models or args.usage or args.calibrate):
        parser.error("the following arguments are required: goal")
    return args


def _allowed_models(args: argparse.Namespace, registry: Registry) -> list[str] | None:
    """The models --provider and --model restrict this run to; None means all of them."""
    if args.provider is None and args.model is None:
        return None
    return [
        model.id
        for model in registry.all()
        if args.provider in (None, model.provider) and args.model in (None, model.id)
    ]


def _build(args: argparse.Namespace) -> tuple[Registry, Runtime]:
    """Build (registry, fresh runtime) from env via bootstrap. The CLI opts into
    subscription providers (include_subscription=True); actual registration still
    requires CLAUDE_CODE_ENABLED / CODEX_ENABLED inside build_providers_from_env,
    which prints the honest "consumes interactive subscription quota" warning
    (§7.2/§9). The shared bootstrap factory performs the live compatibility gate
    for subscription-only planners, so CLI, MCP, and Web UI enforce one policy; a
    one-call run plans nothing and is not charged for that gate."""
    registry, providers, model_id = build_providers_from_env(
        prefer=args.prefer, include_subscription=True
    )
    allowed = _allowed_models(args, registry)
    if allowed is not None:
        if not allowed:
            flags = (("--provider", args.provider), ("--model", args.model))
            wanted = " ".join(f"{flag} {value}" for flag, value in flags if value is not None)
            raise RuntimeError(f"no configured model matches {wanted}; see --list-models")
        model_id = allowed[0]
    # One call is the DEFAULT. Measured across 72 paired runs, orchestration scored
    # -0.047 against it [95% CI -0.135, +0.041] at 8.8x the cost: the interval bounds
    # its best case at roughly +0.04, which is not worth an order of magnitude. It stays
    # one flag away for the work it is genuinely needed for — a tool loop.
    if args.orchestrate:
        make_runtime = asyncio.run(
            make_verified_runtime_factory(registry, providers, model_id, prefer=args.prefer)
        )
    else:
        make_runtime = make_direct_runtime_factory(
            registry, providers, model_id, prefer=args.prefer
        )
    runtime = make_runtime()
    runtime.verify_answer = args.verify
    return registry, runtime


def _subscription_models(result: RunResult, registry: Registry) -> int:
    """Number of DISTINCT subscription-billed models observed in usage_total
    (plan_included / plan_credit) -- NOT a call count (e.g. 4 calls to one
    claude-code model still reports 1 here). Physical call count is separately
    exposed as ``RunResult.subscription_calls``."""
    n = 0
    for model_id in result.usage_total:
        try:
            info = registry.get(model_id)
        except ValueError:  # Registry.get raises on unknown model_id
            continue
        if info.billing in ("plan_included", "plan_credit"):
            n += 1
    return n


def _summary_lines(result: RunResult, registry: Registry) -> list[str]:
    head = f"status: {result.status}"
    if result.failed_task:
        head += f"  failed_task: {result.failed_task}"
    # An estimate marker must travel WITH the dollar figures. The flag is per-run, and a
    # provider can report an authoritative dollar total while omitting token counts, so
    # the wording says SOME amounts may be inferred rather than claiming all of them are.
    estimate = (
        "  (estimated — a provider reported no token counts for at least one call)"
        if result.cost_estimated
        else ""
    )
    lines = [
        head,
        f"billed_usd: ${result.billed_usd:.6f}   credit_usd: ${result.credit_usd:.6f}{estimate}",
        f"duration_ms: {result.duration_ms}   "
        f"subscription_models: {_subscription_models(result, registry)}   "
        f"subscription_calls: {result.subscription_calls}",
    ]
    if result.capability_notice:
        # Directly under the figures, because it may be what qualifies them: a model with no
        # configured rate reads $0.000000 while real money leaves the account. Printed on
        # success too: a degraded run that never executed code must not read like a
        # full-capability one.
        lines.append(f"notice: {result.capability_notice}")
    checks = getattr(result, "checks", None)
    if checks is not None:
        lines.append(f"checks: {checks.summary()}")
        for src, why in checks.failed[:5]:
            # The check itself, not just a count: it can be the part that is wrong,
            # and only the text lets a reader tell which kind this is.
            lines.append(f"  ✗ {src}   {why}")
        if len(checks.failed) > 5:
            lines.append(f"  … and {len(checks.failed) - 5} more")
    if result.error_code:
        lines.append(
            f"error: {result.error_code}"
            + (f" — {result.error_message}" if result.error_message else "")
        )
    for task_id, decision in result.routing_decisions.items():
        selected = decision.get("selected_model_id")
        executed = decision.get("executed_model_id") or selected
        objective = decision.get("objective", "quality")
        candidates = decision.get("candidates", [])
        selected_score = next(
            (item.get("score") for item in candidates if item.get("model_id") == selected),
            None,
        )
        score = f" score={selected_score:.2f}" if isinstance(selected_score, float) else ""
        label = "route" if task_id == "__direct__" else f"route[{task_id}]"
        lines.append(
            f"{label}: selected={selected} executed={executed} objective={objective}{score}"
        )
    return lines


def _summary_json(result: RunResult, registry: Registry) -> str:
    checks = getattr(result, "checks", None)
    return json.dumps(
        {
            "status": result.status,
            "final": result.final,
            "partial_text": result.partial_text,
            "failed_task": result.failed_task,
            "billed_usd": result.billed_usd,
            "credit_usd": result.credit_usd,
            "cost_usd": result.cost_usd,
            "cost_estimated": result.cost_estimated,
            "capability_notice": result.capability_notice,
            "duration_ms": result.duration_ms,
            "subscription_models": _subscription_models(result, registry),
            "subscription_calls": result.subscription_calls,
            "error_code": result.error_code,
            "error_message": result.error_message,
            "routing_decisions": result.routing_decisions,
            "checks": (
                {
                    "ran": checks.ran,
                    "total": checks.total,
                    "failed": [[src, why] for src, why in checks.failed],
                    "error": checks.error,
                    "all_passed": checks.all_passed,
                    "summary": checks.summary(),
                }
                if checks is not None
                else None
            ),
        }
    )


def _inventory_payload(registry: Registry) -> dict[str, object]:
    models: list[dict[str, object]] = []
    for model in registry.all():
        profile = registry.quality_profile(model.id)
        models.append(
            {
                "id": model.id,
                "provider": model.provider,
                "strengths": sorted(model.strengths),
                "tier": model.tier,
                "billing": model.billing,
                "context_window": model.context_window,
                "max_output_tokens": model.max_output_tokens,
                "supports_tools": model.supports_tools,
                "cost_per_1k_in": model.cost_per_1k_in,
                "cost_per_1k_out": model.cost_per_1k_out,
                "quality_profile": (
                    {
                        "source": profile.source,
                        "task_scores": dict(profile.task_scores),
                        "overall_score": profile.overall_score,
                        "reliability_score": profile.reliability_score,
                        "confidence": profile.confidence,
                    }
                    if profile is not None
                    else None
                ),
            }
        )
    return {
        "models": models,
        "count": len(models),
        "availability_note": (
            "Inventory contains explicitly configured or locally detected models; "
            "remote entitlement and live availability are verified only when called."
        ),
    }


def _print_inventory(registry: Registry, *, json_mode: bool) -> None:
    payload = _inventory_payload(registry)
    if json_mode:
        print(json.dumps(payload))
        return
    print(f"Configured model inventory: {payload['count']}")
    models = payload["models"]
    if not isinstance(models, list):  # internal shape guard
        raise TypeError("inventory models must be a list")
    for item in models:
        if not isinstance(item, dict):  # internal shape guard
            raise TypeError("inventory model must be an object")
        profile = item["quality_profile"]
        evidence = (
            f"profile={profile.get('source')}"
            if isinstance(profile, dict)
            else "profile=metadata-only"
        )
        print(
            f"- {item['id']}  provider={item['provider']}  tier={item['tier']}  "
            f"billing={item['billing']}  tools={str(item['supports_tools']).lower()}  "
            f"{evidence}"
        )
    print(str(payload["availability_note"]))


def _print_usage(*, json_mode: bool, limit: int = 20) -> None:
    """Render the recent usage ledger for terminal users — the same records the Web UI
    'Usage' dashboard shows, including goals delegated from an IDE via MCP."""
    from volante.observability import read_runs, summarize, usage_log_path

    path = usage_log_path()
    runs = read_runs(limit=limit)
    summary = summarize(runs)
    if json_mode:
        print(json.dumps({"path": str(path) if path else None, "summary": summary, "runs": runs}))
        return
    if path is None:
        print("Usage logging is disabled (VOLANTE_USAGE_LOG is empty).")
        return
    if not runs:
        print(f"No usage recorded yet at {path}.")
        return
    print(f"Usage ledger: {path}")
    print(
        f"runs: {summary['total_runs']}   "
        f"success: {summary['successes']}/{summary['total_runs']}   "
        f"cash: ${summary['total_billed_usd']:.6f}   "
        f"plan credit: ${summary['total_credit_usd']:.6f}   "
        f"subscription calls: {summary['total_subscription_calls']}"
    )
    if summary.get("estimated_runs"):
        # Say how much of the totals is inferred rather than tagging the whole figure.
        print(
            f"  of which estimated: {summary['estimated_runs']} run(s)   "
            f"~${summary['estimated_billed_usd']:.6f} cash   "
            f"~${summary['estimated_credit_usd']:.6f} plan credit"
        )
    print(f"showing last {len(runs)} (newest first):")
    for run in runs:
        status = run.get("status", "?")
        goal = str(run.get("goal", "")).replace("\n", " ")
        if len(goal) > 60:
            goal = goal[:57] + "..."
        # "~" marks a run whose amounts Volante inferred (provider sent no token usage).
        approx = "~" if run.get("cost_estimated") else " "
        print(
            f"- {run.get('ts', '?')}  [{run.get('source', '?')}]  {status:8}  "
            f"cash {approx}${float(run.get('billed_usd') or 0.0):.4f}  "
            f"credit {approx}${float(run.get('credit_usd') or 0.0):.4f}  "
            f"{int(run.get('duration_ms') or 0)}ms  {goal!r}"
        )


def _run_calibration(args: argparse.Namespace) -> int:
    """Turn measured scores into router evidence. No provider calls, so no cost."""
    from collections.abc import Mapping

    from volante.calibrate import (
        CalibrationError,
        build_profiles,
        calibrate_file,
        write_profiles_file,
    )
    from volante.feedback import (
        FeedbackError,
        load_ledger,
        measurements_from_observations,
        merge_measurements,
    )

    source = args.calibrate_source or f"measurements:{os.path.basename(args.calibrate)}"
    replacing = os.path.exists(args.calibrate_out)
    feedback_lines: list[str] = []
    try:
        from volante.feedback import (
            FeedbackError,
            feedback_log_path,
            feedback_max_age_days,
            load_ledger,
            measurements_from_observations,
            merge_measurements,
        )

        if args.no_calibrate_feedback:
            ledger_paths: list[str] = []
        elif args.calibrate_feedback:
            ledger_paths = list(args.calibrate_feedback)
        else:
            default = feedback_log_path()
            ledger_paths = [str(default)] if default is not None and os.path.exists(default) else []
            if not ledger_paths:
                feedback_lines.append(
                    "feedback: no ledger at "
                    f"{default or 'VOLANTE_FEEDBACK_FILE'} — run --verify to record "
                    "real-usage evidence"
                )
        if not ledger_paths:
            profiles = calibrate_file(args.calibrate, args.calibrate_out, source=source)
        else:
            with open(args.calibrate, encoding="utf-8") as handle:
                base = json.loads(handle.read())
            if not isinstance(base, Mapping):
                raise CalibrationError("measurements must be a JSON object")
            merged: dict[str, Any] = dict(base)
            graded_total = 0
            added_total = 0
            skipped_lines = 0
            discarded_total: dict[str, int] = {}
            max_age_days = feedback_max_age_days()
            for ledger_path in ledger_paths:
                observations, skipped = load_ledger(ledger_path)
                extra, discarded = measurements_from_observations(
                    observations, max_age_days=max_age_days
                )
                merged, added = merge_measurements(merged, extra)
                graded_total += sum(
                    len(entries) for tasks in extra.values() for entries in tasks.values()
                )
                added_total += added
                skipped_lines += skipped
                for reason, count in discarded.items():
                    discarded_total[reason] = discarded_total.get(reason, 0) + count
            profiles = build_profiles(merged, source=source)
            write_profiles_file(profiles, args.calibrate_out)
            window = f" (recency cutoff: {max_age_days} day(s)" if max_age_days > 0 else ""
            feedback_lines.append(
                f"feedback: {graded_total} clean verification run(s) graded from "
                f"{len(ledger_paths)} ledger(s){window}; {added_total} were new "
                f"evidence, {skipped_lines} unreadable line(s)"
            )
            if discarded_total:
                reasons = ", ".join(
                    f"{count} {reason}" for reason, count in sorted(discarded_total.items())
                )
                feedback_lines.append(
                    "  set aside (only clean, fresh runs are quality evidence): " + reasons
                )
    except (CalibrationError, FeedbackError, OSError, ValueError) as exc:
        print(f"volante: calibration failed: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(
            json.dumps(
                {
                    "out": args.calibrate_out,
                    "profiles": profiles,
                    "feedback": feedback_lines,
                }
            )
        )
        return 0
    verb = "Replaced" if replacing else "Wrote"
    print(f"{verb} {len(profiles)} quality profile(s) in {args.calibrate_out}")
    if replacing:
        print(
            "  (the previous file was overwritten, not merged — models missing from "
            "this run lost their evidence)"
        )
    for model_id, profile in sorted(profiles.items()):
        scores = ", ".join(
            f"{task}={value:.2f}" for task, value in sorted(profile["task_scores"].items())
        )
        reliability = profile.get("reliability_score")
        detail = f"- {model_id}  {scores}  confidence={profile['confidence']:.2f}"
        if reliability is not None:
            detail += f"  reliability={reliability:.2f}"
        print(detail)
    for line in feedback_lines:
        print(line)
    _warn_unknown_profile_models(profiles)
    print(
        f"Point Volante at it to make the router use this evidence:\n"
        f"  export VOLANTE_QUALITY_PROFILES_FILE={args.calibrate_out}"
    )
    # The file alone will not change a routing decision at this sample size, and
    # saying otherwise would be the most useful-sounding lie this command could tell.
    # The router blends profile with declared tier in proportion to confidence, which
    # counts DISTINCT GOALS (goals/(goals+3)) — re-running one goal does not raise it.
    # Measured, the routing loss with the real profile was identical to using no profile
    # at all, while declaring these tiers gave the entire benefit for free.
    from volante.calibrate import suggest_tiers

    by_task = suggest_tiers(profiles)
    if by_task:
        print(
            "\nDeclare a tier as well — at this coverage the profile alone will "
            "not outweigh\na tier that disagrees with it (confidence is "
            "goals/(goals+3), counting DISTINCT\ngoals; ~27 per task type are needed "
            "before it does, and re-running one goal does\nnot help). One tier cannot "
            "match every task type, so pick the row\nfor the work you actually run:"
        )
        models = sorted({m for tiers in by_task.values() for m in tiers})
        header = "  " + "task".ljust(10) + "".join(m.split("/")[-1][:18].rjust(20) for m in models)
        print(header)
        for task in sorted(by_task):
            row = "  " + task.ljust(10)
            for model_id in models:
                tier = by_task[task].get(model_id)
                row += (f"tier {tier}" if tier else "-").rjust(20)
            print(row)
        print("  (set the matching *_TIER for each model's slot)")
    return 0


def _warn_unknown_profile_models(profiles: dict) -> None:
    """Warn about ids absent from the configured inventory.

    A profiles file naming a model Volante does not have makes EVERY later `volante` command
    fail at startup (the loader is strict by design), so it is worth catching here rather
    than as a mystery error on an unrelated run.
    """
    try:
        registry, _, _ = build_providers_from_env(include_subscription=True)
    except Exception:  # noqa: BLE001 - no providers configured is fine; skip the check
        return
    known = {model.id for model in registry.all()}
    unknown = sorted(set(profiles) - known)
    if unknown:
        print(
            "warning: these measured models are not in your configured inventory, and "
            "Volante refuses to start while a profiles file names an unknown model: "
            + ", ".join(unknown),
            file=sys.stderr,
        )


async def _aexecute(
    runtime: Runtime,
    goal: str,
    *,
    orchestrate: bool,
    stream: bool,
    collected: list[str],
    model_ids: list[str] | None = None,
) -> RunResult:
    def show(text: str) -> None:
        collected.append(text)
        sys.stdout.write(text)
        sys.stdout.flush()

    # Workers run side by side and send a few characters at a time. A line is held until it is
    # complete, or until its worker has been quiet for a while: a last line has no line break.
    held: dict[str, str] = {}
    heard: dict[str, float] = {}

    def show_line(task_id: str, line: str) -> None:
        start = "" if not collected or collected[-1].endswith("\n") else "\n"
        show(f"{start}[{task_id}] {line}\n")

    def show_held(quiet_s: float = 0.0) -> None:
        for task_id, line in held.items():
            if line and monotonic() - heard[task_id] >= quiet_s:
                show_line(task_id, line)
                held[task_id] = ""

    def on_worker(task_id: str, delta: str) -> None:
        heard[task_id] = monotonic()
        show_held(quiet_s=2.0)
        *lines, held[task_id] = (held.get(task_id, "") + delta).split("\n")
        for line in lines:
            show_line(task_id, line)

    def on_text(delta: str) -> None:  # the answer, or planning + synthesis
        show_held()
        show(delta)

    if not orchestrate:
        return await runtime.aanswer(goal, on_text if stream else None, model_ids=model_ids)
    if not stream:
        return await runtime.aexecute(goal)
    try:
        return await runtime.aexecute(goal, on_text=on_text, on_worker_text=on_worker)
    finally:
        show_held()


def _handle_broken_pipe() -> int:
    """The reader closed the pipe early (e.g. `volante goal | head`). Redirect stdout to
    os.devnull so the interpreter's shutdown flush doesn't raise a SECOND
    BrokenPipeError (the classic 'Exception ignored in: <...>' noise), then exit
    cleanly -- a closed downstream reader is not a volante failure."""
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
    except OSError:
        pass  # stdout has no real fd (e.g. under test) -- nothing to redirect
    return 0


def _print_interrupted(collected: list[str]) -> int:
    # Ctrl-C mid-run: there is no RunResult. Print whatever partial text streamed
    # (empty if interrupted before any streaming started, e.g. during _build's
    # planner-gate probe), then exit 130 — never a traceback.
    sys.stdout.write("\n\n[interrupted] partial output:\n")
    sys.stdout.write("".join(collected))
    sys.stdout.write("\n")
    sys.stdout.flush()
    return 130


def _windows_defaults() -> None:
    """Replace two Windows defaults that do not suit a tool run inside cloned repos."""
    # A program is looked up in the current folder before PATH, so a repo could bring its
    # own docker.exe. This is the system's own switch for that.
    os.environ.setdefault("NoDefaultCurrentDirectoryInExePath", "1")
    # A pipe gets the legacy code page, which cannot encode most model output.
    if not os.environ.get("PYTHONIOENCODING"):
        for stream in (sys.stdout, sys.stderr):
            if isinstance(stream, io.TextIOWrapper) and not stream.isatty():
                stream.reconfigure(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    from volante.observability import configure_logging, record_run

    if os.name == "nt":
        _windows_defaults()
    configure_logging()
    args = _parse_args(argv)
    collected: list[str] = []
    if args.usage:
        _print_usage(json_mode=args.json)
        return 0
    if args.calibrate:
        return _run_calibration(args)
    if args.list_models:
        try:
            registry, _, _ = build_providers_from_env(include_subscription=True)
        except (RuntimeError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        _print_inventory(registry, json_mode=args.json)
        return 0
    try:
        registry, runtime = _build(args)
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        # _build can itself make a live provider call (the §7.1 planner-gate probe
        # for a subscription-only setup); Ctrl-C there must also exit cleanly.
        return _print_interrupted(collected)
    # --json is machine mode: it must print exactly one parseable JSON line, so it
    # disables streaming regardless of --no-stream (which only matters in text mode).
    stream = not args.no_stream and not args.json
    try:
        result = asyncio.run(
            _aexecute(
                runtime,
                args.goal,
                orchestrate=args.orchestrate,
                stream=stream,
                collected=collected,
                model_ids=_allowed_models(args, registry),
            )
        )
        record_run(result, goal=args.goal, prefer=args.prefer, source="cli")
        # The feedback loop: a run that ran the check detector leaves its observation
        # in the feedback ledger, so `--calibrate --calibrate-feedback` can turn real
        # verified runs into router evidence. Best-effort by design: attribution is
        # single-model only, so orchestrated runs are skipped, and a ledger problem
        # must never fail the run that produced the observation.
        from volante.feedback import feedback_log_path, record_observation

        feedback_path = feedback_log_path()
        if feedback_path is not None:
            record_observation(feedback_path, result=result, goal=args.goal)
        if args.json:
            print(_summary_json(result, registry))
        else:
            final = str(result.final or "").strip()
            # A stream that began with the whole answer went on with no more than a note about it.
            if final and not "".join(collected).strip().startswith(final):
                print("\n\nFINAL:\n" + final)
            elif collected:
                print("\n")  # the answer, or what there was of it, is already on screen
            elif result.partial_text:
                print("UNFINISHED, not a complete answer:\n" + result.partial_text.strip())
            for line in _summary_lines(result, registry):
                print(line)
    except KeyboardInterrupt:
        return _print_interrupted(collected)
    except BrokenPipeError:
        # Downstream reader closed early (e.g. `volante goal | head`), possibly mid-stream
        # or mid-summary; a closed pipe is not a volante failure.
        return _handle_broken_pipe()
    except NoEligibleModelError as exc:
        # Refused before any call: the inventory, or the model named with --model, cannot
        # take this goal. A setup problem like the ones _build reports, not a failed run.
        print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - user-facing entrypoint: no raw tracebacks.
        # Supervisor.plan/Worker/Synthesizer can raise ProviderError (network/auth) or
        # ValueError (planner returned an unparseable/invalid plan) uncaught by Runtime;
        # print a clean one-liner instead of a traceback.
        print(f"volante: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0 if result.status == "success" else 1

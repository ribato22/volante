"""The detector must be trustworthy in exactly one direction.

Its whole value rests on one measured property: across 11 code goals, 2 runs each, it
produced 0 false negatives — it never reported a clean run for a wrong answer. These
tests pin the mechanics that property depends on, above all that a solution which does
not import is reported as a FAILURE and not as "nothing failed".
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from volante.projector import PHASE_MAX_OUTPUT_TOKENS
from volante.verify import (
    CheckReport,
    build_program,
    extract_python,
    parse_assertions,
    read_report,
)


def test_assertions_are_taken_from_the_derivation_and_nothing_else() -> None:
    derived = (
        "Here are the checks:\n\n```python\n"
        "# from the worked example\n"
        "assert slug('Hi There') == 'hi-there'\n"
        "print('ignore me')\n"
        "assert slug('a') == 'a'\n"
        "```\n"
    )
    assert parse_assertions(derived, "write slug") == [
        "assert slug('Hi There') == 'hi-there'",
        "assert slug('a') == 'a'",
    ]


def test_a_line_that_is_not_python_is_no_check() -> None:
    """It fails for a right and for a wrong answer alike, so it says nothing about either.

    Small models wrote both of these in January 2027: an error in words, and a lost bracket.
    """
    derived = (
        "```python\n"
        "assert parse('45s') == 45\n"
        "assert parse('5x') raises ValueError\n"
        "assert flatten({'a': {'b': 1}} == {'a.b': 1}\n"
        "```\n"
    )
    assert parse_assertions(derived, "write parse") == ["assert parse('45s') == 45"]


@pytest.mark.parametrize(
    ("rule", "error"),
    [
        ("parse('') raises ValueError", "ValueError"),
        ("parse('') raises an error", "Exception"),
        ("parse('') raises EmptyValueError", "Exception"),
    ],
)
def test_an_error_that_the_goal_does_not_name_can_be_any_error(rule, error) -> None:
    """Small models ask for a ValueError all the same, and a right answer may raise its own."""
    derived = "```python\nassert raises(ValueError, lambda: parse(''))\n```"

    assert parse_assertions(derived, f"Write parse. {rule}.") == [
        f"assert raises({error}, lambda: parse(''))"
    ]


def test_a_fence_inside_a_string_does_not_truncate_the_answer() -> None:
    """Same defect the eval scorer had: the block closed mid-string-literal and the
    extracted code could not import, which scored working solutions 0.000."""
    answer = (
        '```python\ndef f():\n    return 1\n\n\nREADME = """\n# docs\n\n```bash\nx\n```\n"""\n```\n'
    )
    import ast

    ast.parse(extract_python(answer))


def test_a_solution_that_does_not_import_is_a_failure_not_a_clean_run() -> None:
    """The one way this detector could become dangerous.

    No marker on stdout means the program never reached its checks. Reading that as
    "zero failures" would report a module that cannot even be imported as verified —
    the exact false negative the design has none of.
    """
    report = read_report("", "SyntaxError: invalid syntax", ["assert f() == 1"])

    assert not report.all_passed
    assert report.error is not None
    assert "SyntaxError" in report.error


def test_a_clean_run_reports_every_check_passing() -> None:
    report = read_report('VOLANTE_CHECKS {"failed": [], "total": 3}', "", ["a", "b", "c"])

    assert report.all_passed
    assert report.summary() == "3/3 derived checks passed"


def test_failures_carry_the_check_and_the_reason() -> None:
    """A reader has to be able to tell a wrong CHECK from wrong CODE: either can be the
    reason a check failed. A bare count cannot show that."""
    report = read_report(
        'VOLANTE_CHECKS {"failed": [["assert f() == 2", "AssertionError: "]], "total": 4}',
        "",
        ["a", "b", "c", "d"],
    )

    assert not report.all_passed
    assert report.failed == [("assert f() == 2", "AssertionError: ")]
    assert report.summary() == "3/4 derived checks passed"


def test_an_empty_report_is_not_a_pass() -> None:
    """`total == 0` means verification never ran. It must not read as success."""
    assert not CheckReport().all_passed
    assert not CheckReport().ran


def test_the_program_runs_the_answer_before_its_checks() -> None:
    program = build_program("def f():\n    return 1", ["assert f() == 1"])

    assert program.index("def f()") < program.index("_ASSERTS")
    assert "assert f() == 1" in program


def _check(answer: str, *checks: str) -> CheckReport:
    """What the program reports when this Python runs it. The sandbox adds only isolation."""
    program = build_program(answer, list(checks))
    done = subprocess.run(
        [sys.executable, "-I", "-c", program], capture_output=True, text=True, timeout=60
    )
    return read_report(done.stdout, done.stderr, list(checks))


@pytest.mark.parametrize(
    ("body", "failures"),
    [
        ("raise ValueError(text)", []),
        ("return None", ["AssertionError: "]),
        ("raise KeyError(text)", ["KeyError: ''"]),
        ("return undefined", ["NameError: name 'undefined' is not defined"]),
    ],
    ids=["as the goal says", "the rule was forgotten", "another error", "a crash"],
)
def test_a_check_can_say_that_an_input_raises(body, failures) -> None:
    report = _check(f"def parse(text):\n    {body}", "assert raises(ValueError, lambda: parse(''))")

    assert report.total == 1
    assert [why for _, why in report.failed] == failures


def test_a_missing_function_is_not_the_error_that_was_asked_for() -> None:
    report = _check("def other(): ...", "assert raises(Exception, lambda: parse(''))")

    assert [why for _, why in report.failed] == ["NameError: name 'parse' is not defined"]


def test_the_raises_of_the_answer_is_left_alone() -> None:
    """The goal may ask for a function of that name. Its results are results."""
    answer = "def raises(salary, pct):\n    return salary * (100 + pct) / 100"
    checks = [f"assert raises({n}, 10) == {n * 1.1:.1f}" for n in (True, 100, 200)]
    derived = "```python\n" + "\n".join(checks) + "\n```"

    assert parse_assertions(derived, "Write raises(salary, pct).") == checks
    assert _check(answer, *checks).all_passed


def test_an_exit_is_an_error_too_and_does_not_end_the_checks() -> None:
    """For "main([]) exits with an error" three of four small models expected a ValueError."""
    answer = "import sys\n\n\ndef main(argv):\n    return argv[0] if argv else sys.exit('usage')"
    report = _check(
        answer,
        "assert raises(Exception, lambda: main([]))",
        "assert main([]) == 'a'",
        "assert main(['a']) == 'a'",
    )

    assert report.total == 3
    assert report.failed == [("assert main([]) == 'a'", "SystemExit: usage")]


@pytest.mark.parametrize(("limit", "failures"), [("n < 0", []), ("n < -9", ["AssertionError: "])])
def test_a_generator_runs_before_its_error_is_looked_for(limit, failures) -> None:
    """Calling one runs none of its code, so a right answer looked as if it raised nothing."""
    answer = f"def down(n):\n    if {limit}:\n        raise ValueError(n)\n    yield n"
    report = _check(answer, "assert raises(ValueError, lambda: down(-1))")

    assert [why for _, why in report.failed] == failures


# --- wired into a real Runtime ----------------------------------------------- #


async def _run(
    goal: str,
    answer: str,
    *,
    verify: bool,
    sandbox=None,
    limits=(8000, 1000),
    derived="assert f() == 1",
):
    """Drive a Runtime whose worker and synthesis both return `answer`."""
    from volante.cost import CostMeter
    from volante.registry import Registry
    from volante.types import ModelInfo, Task

    class _Plan:
        async def plan(self, goal, on_text=None):
            return [Task(id="t1", description="do it", type="code", mode="one_shot")]

    class _Route:
        def route_ranked(self, task):
            return ["m"]

    class _Project:
        def project(self, task, model_id, bb):
            from volante.types import CanonicalRequest, text

            return CanonicalRequest(messages=[text("user", "go")], max_tokens=64)

    class _Provider:
        name = "m"

        def __init__(self):
            self.calls = 0
            self.verify_budget = None
            self.verify_prompt = ""

        async def complete(self, req):
            from volante.types import CanonicalResponse, TextBlock, Usage

            self.calls += 1
            if req.task_id == "__verify__":
                self.verify_budget = req.max_tokens
                self.verify_prompt = req.messages[0].content[0].text
            # The verification pass asks for checks, not for another answer.
            body = f"```python\n{derived}\n```" if req.task_id == "__verify__" else answer
            return CanonicalResponse(
                content=[TextBlock(text=body)],
                usage=Usage(prompt_tokens=1, completion_tokens=1),
                model="m",
                stop_reason="end_turn",
                latency_ms=1,
            )

    class _Synth:
        async def synthesize(self, goal, bb, on_text=None):
            return answer

    from volante.projector import Projector  # noqa: F401 - proves the real one is unused
    from volante.runtime import Runtime
    from volante.supervisor import Supervisor
    from volante.worker import Worker

    meter = CostMeter()
    provider = _Provider()
    supervisor = Supervisor(provider, "m", meter)
    supervisor.plan = _Plan().plan  # type: ignore[method-assign]
    registry = Registry(
        [
            ModelInfo(
                id="m",
                provider="fake",
                strengths={"coding"},
                context_window=limits[0],
                max_output_tokens=limits[1],
                supports_tools=False,
                cost_per_1k_in=0.0,
                cost_per_1k_out=0.0,
            )
        ]
    )
    runtime = Runtime(
        supervisor,
        _Route(),
        _Project(),
        Worker({"m": provider}, meter),
        _Synth(),
        registry,
        meter,
        verify_answer=verify,
        sandbox_factory=sandbox,
    )
    return await runtime.aexecute(goal), provider


async def test_verification_is_off_unless_asked_for() -> None:
    """It costs a model call and a sandbox run, and its checks can be wrong."""
    result, provider = await _run("write f", "```python\ndef f():\n    return 1\n```", verify=False)

    assert result.status == "success"
    assert result.checks is None


@pytest.mark.parametrize(
    ("limits", "expected"),
    [((1_000_000, 128_000), PHASE_MAX_OUTPUT_TOKENS), ((4_096, 512), 512)],
    ids=["room to think", "never more than the model can write"],
)
async def test_the_checks_are_derived_within_a_usable_budget(limits, expected) -> None:
    """At 900 tokens a model that thinks first runs out before its first assertion, and
    the run reports "not enough evidence" for a call that was paid for."""
    no_sandbox = {"sandbox": lambda _workspace: None}  # running the checks is not the point
    _, provider = await _run("write f", "x = 1", verify=True, limits=limits, **no_sandbox)

    assert provider.verify_budget == expected


@pytest.mark.parametrize(
    ("rule", "told"),
    [
        ("f('') raises ValueError", True),
        ("f('') is an error", True),
        ("f('') gives an InvalidText exception", True),
        ("f('') raises StopIteration", True),
        ("Throw error if the text is empty", True),
        ("f('a') is 1", False),
        ("f(x, n) is x raised to the power n", False),
        ("f(a, b) is the mean squared error", False),
        ("f(throws) counts the throws of a die", False),
        ("f(lines) counts the lines with 'ERROR'", False),
    ],
)
async def test_only_a_goal_with_an_error_brings_up_how_to_check_one(rule, told) -> None:
    """Without that line small models made up a form, and Claude left the rule unchecked. In a
    goal without errors it made small models check for some that nobody asked for."""
    no_sandbox = {"sandbox": lambda _workspace: None}  # running the checks is not the point
    _, provider = await _run(f"Write f. {rule}.", "x = 1", verify=True, **no_sandbox)

    assert f"Write f. {rule}." in provider.verify_prompt
    assert ("`assert raises(ValueError, lambda: f(x))`" in provider.verify_prompt) is told


async def test_the_goal_decides_which_error_a_check_expects() -> None:
    programs = []

    class _Sandbox:
        async def run(self, program):
            programs.append(program)
            raise RuntimeError("the program is all this test needs")

    check = "assert raises(ValueError, lambda: f(''))"
    await _run(
        "Write f. f('') raises ValueError.",
        "x = 1",
        verify=True,
        sandbox=lambda _workspace: _Sandbox(),
        derived=check,
    )

    assert check in programs[0]


async def test_a_derivation_failure_never_fails_the_run() -> None:
    """A detector that can break a good run is worse than no detector.

    Here the sandbox itself explodes; the answer must come back untouched, with the
    report saying only that the checks could not run.
    """

    def _broken_sandbox(workspace):
        class _Boom:
            async def run(self, code):
                raise OSError("sandbox unavailable")

        return _Boom()

    result, _ = await _run(
        "write f",
        "```python\ndef f():\n    return 1\n```",
        verify=True,
        sandbox=_broken_sandbox,
    )

    assert result.status == "success"
    assert result.final is not None
    assert result.checks is not None
    assert result.checks.error is not None
    assert not result.checks.all_passed


async def test_verify_makes_no_call_when_no_sandbox_is_available(monkeypatch) -> None:
    """Without one the checks cannot run, so asking a model to write them buys nothing."""
    monkeypatch.delenv("VOLANTE_SANDBOX", raising=False)
    monkeypatch.delenv("AIORCH_SANDBOX", raising=False)
    monkeypatch.setattr("volante.tools.sandbox.docker_available", lambda: False)
    monkeypatch.setattr("volante.tools.sandbox._WINDOWS", False)  # its advice is shorter

    result, provider = await _run("write f", "x = 1", verify=True, sandbox=None)

    assert provider.verify_budget is None, "the checks were paid for and could not run"
    assert result.status == "success"
    assert result.checks.error.startswith("SandboxUnavailableError")
    assert "reach the network" in result.checks.error, "the risk of the way out, not half of it"


# --- "not enough evidence" is a third answer, and it is what keeps this safe --- #
# Grounding the assertions in the goal cut false positives from 57% to 0% — and broke
# the only property that made the detector worth having. With so few checks surviving,
# `resolve` kept ONE, passed it, and scored 0.875: a false negative, the outcome that
# must never happen. Reporting "not enough to say" instead of "fine" is what makes the
# precision affordable.


def test_a_single_grounded_check_is_not_a_pass() -> None:
    report = read_report('VOLANTE_CHECKS {"failed": [], "total": 1}', "", ["a"])

    assert not report.all_passed
    assert report.inconclusive
    assert "not enough to verify" in report.summary()


def test_checks_that_only_expect_errors_are_not_a_pass() -> None:
    """An answer that rejects bad input and returns 0 for everything else passes them all.

    For a goal without a worked example, qwen2.5-coder wrote three of these and nothing more.
    """
    answer = "def minutes(text):\n    if ':' not in text:\n        raise ValueError\n    return 0"
    errors = [f"assert raises(ValueError, lambda: minutes({bad!r}))" for bad in ("", "x", "5")]
    report = _check(answer, *errors)

    assert not report.failed
    assert not report.all_passed
    assert report.inconclusive
    assert report.summary().startswith("only 3 error check(s) could be grounded in the goal")
    no_error = "assert not raises(ValueError, lambda: minutes('1:00'))"
    assert _check(answer, *errors, no_error).inconclusive
    assert _check(answer, *errors, "assert minutes('0:00') == 0").all_passed


def test_enough_grounded_checks_passing_is_a_pass() -> None:
    report = read_report('VOLANTE_CHECKS {"failed": [], "total": 3}', "", ["a", "b", "c"])

    assert report.all_passed
    assert not report.inconclusive


def test_a_failure_counts_even_when_the_checks_are_few() -> None:
    """Thin evidence cannot confirm, but it can still refute: one check that FAILED is
    a real signal, while one that passed is not."""
    report = read_report(
        'VOLANTE_CHECKS {"failed": [["assert f() == 1", "AssertionError: "]], "total": 1}',
        "",
        ["a"],
    )

    assert not report.all_passed
    assert not report.inconclusive
    assert report.failed


def test_no_checks_at_all_says_why() -> None:
    """A goal with no worked example is not a broken run — it is a goal that cannot be
    checked, and the user can fix that by stating one."""
    report = read_report('VOLANTE_CHECKS {"failed": [], "total": 0}', "", [])

    assert not report.all_passed
    assert "states no worked example" in report.summary()
    # A small model also writes none from a goal that does state one.
    assert "or the model wrote no check" in report.summary()

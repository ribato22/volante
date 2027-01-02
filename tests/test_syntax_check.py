"""The Python files in an answer have to parse. Nothing else about them is judged.

Every default answer passes through this check, and a hit costs a second model call. So many of
these tests are about answers that must NOT be a hit. The others are about the second answer: it
may only take the place of the first one when nothing got lost.
"""

from __future__ import annotations

import json
import re
import time
import warnings
from collections.abc import Iterator
from pathlib import Path
from textwrap import indent

import pytest

from volante.syntax_check import correct_once, first_syntax_error

FILE = "def f():\n    return 1"
# How one call failed `guardkit` in January 2027: the example holds the quotes that end the
# docstring.
BROKEN_FILE = '''def parse(line):
    """Split a line.

    >>> parse('"say ""hi"""')
    """
    return line'''


def _block(source: str, tag: str = "python", ticks: str = "```") -> str:
    return f"{ticks}{tag}\n{source}\n{ticks}\n"


def test_a_file_that_does_not_parse_is_found_and_its_line_named() -> None:
    error = first_syntax_error("Here it is:\n\n" + _block(BROKEN_FILE))

    assert error is not None
    assert "unterminated string literal" in error.msg
    assert error.lineno == 4
    assert "say " in (error.text or "")


@pytest.mark.parametrize(
    "answer",
    [
        _block(FILE) + "\n`test_f.py`:\n\n" + _block(BROKEN_FILE),
        _block(FILE + "\n\n# README.md\n\n# Title\nRun it like this."),
        _block(FILE + '\n\nREADME = """\n# Title'),
        _block(BROKEN_FILE, tag="Python", ticks="````"),
        _block(BROKEN_FILE, tag='python title="parse.py"'),
        _block(BROKEN_FILE).replace("\n", "\r\n"),
        _block("# Title\n\n" + _block(">>> f()\n1"), "markdown", "````") + _block(BROKEN_FILE),
        _block("# Title\n\n" + _block("pip install x", "bash") + "\nEnd.", "markdown")
        + _block(BROKEN_FILE),
        _block('"""Usage:\n\n```\nf()\n```\n"""\nimport os') + _block(BROKEN_FILE),
        "```python\n" + FILE + "\n\n" + _block("# Title", "markdown") + _block(BROKEN_FILE),
        "```\n\n" + _block(BROKEN_FILE),
        "```python\n" + BROKEN_FILE,
        _block(BROKEN_FILE.partition("\n")[2].replace("    ", "") + "\n\n" + FILE),
        "1. Write it:\n\n" + indent(_block(BROKEN_FILE), "   ") + "\n2. Run it.\n",
    ],
    ids=[
        "second file",
        "prose at the end",
        "string never closed",
        "long fence",
        "title",
        "crlf",
        "after a readme",
        "after a readme with the same fence",
        "after a docstring with fences",
        "after a fence left out",
        "after a stray fence",
        "never closed",
        "in the docstring of the module",
        "in a list",
    ],
)
def test_a_broken_file_is_found_wherever_it_is(answer) -> None:
    assert first_syntax_error(answer) is not None


@pytest.mark.parametrize(("indent_of_fence", "ticks"), [("    ", "```"), ("", "````")])
def test_the_error_is_the_one_in_the_code_not_a_fence_in_a_docstring(
    indent_of_fence, ticks
) -> None:
    """The model is shown this line. A wrong one sends it to code that is fine."""
    example = indent("```\nf()\n```", indent_of_fence)
    source = f'def f():\n    """Usage:\n\n{example}\n    """\n\n\ndef g(:\n    return 1'

    error = first_syntax_error(_block(source, ticks=ticks))

    assert error is not None
    assert (error.lineno, (error.text or "").strip()) == (10, "def g(:")


@pytest.mark.parametrize(
    "answer",
    [
        _block(FILE),
        _block(">>> f()\n1"),
        _block("# Usage\n>>> f()\n1"),
        _block("f(line: str, *, strict: bool = True) -> list[str]"),
        _block("def f(line: str) -> list[str]"),
        _block("def f(\n    line: str,\n) -> list[str]"),
        _block(FILE) + "\n" + _block("# Title\n\n" + _block(">>> f()\n1"), "markdown", "````"),
        _block(FILE) + "\n" + _block("# Title\n\n" + _block(">>> f()\n1") + "\nEnd.", "markdown"),
        _block(f'{FILE}\n\n\nREADME = """\n# Title\n```bash\npip install x\n```\n"""'),
        _block(f'{FILE}\n\n\nREADME = """\n```python\nimport f\n>>> f()\n```\n"""'),
        "```python\n" + FILE + "\n\n" + _block("# Title", "markdown"),
        "```python\n>>> f()\n1\n\n" + _block(FILE),
        "1. Write it:\n\n" + indent(_block(FILE), "   ") + "\n2. Run it.\n",
        _block("    def f(self):\n        return 1"),
        _block("import os\n\n%matplotlib inline"),
        _block("import os\n\n!pip install x"),
        _block("import x from 'x'\nfunction f( {", "js"),
        _block("import os\ndef f(:", ""),
        "import os\ndef f(:\n",
        "No code at all.",
    ],
    ids=[
        "valid",
        "console",
        "console after a comment",
        "signature",
        "signature with def",
        "signature in lines",
        "console in a readme",
        "console in a readme with the same fence",
        "fence in a string",
        "console in a string",
        "fence left out",
        "fence left out after a console",
        "in a list",
        "indented excerpt",
        "notebook magic",
        "notebook shell",
        "another language",
        "no tag",
        "no fence",
        "prose",
    ],
)
def test_an_answer_without_a_broken_file_is_left_alone(answer) -> None:
    assert first_syntax_error(answer) is None


def test_the_users_own_code_may_be_quoted_as_it_is() -> None:
    """Somebody asks why their code fails. The answer shows it, and then how it should be."""
    theirs = "import sys\n\nprint(sys.argv[1"
    answer = f"A bracket is open:\n\n{_block(theirs)}\nSo:\n\n{_block(theirs + '])')}"

    assert first_syntax_error(answer, f"Why does this fail?\n\n    {theirs}\n") is None
    assert first_syntax_error(answer, "Why does my script fail?") is not None


def test_python_that_cannot_be_judged_is_left_alone() -> None:
    """The parser gives up on these with MemoryError, RecursionError and UnicodeEncodeError."""
    for hard in ["-" * 100_000 + "1", "1+" * 20_000 + "1", "'\ud800'", "'\0'"]:
        assert first_syntax_error(_block(f"def f():\n    return {hard}")) is None


def test_an_answer_full_of_console_sessions_takes_no_time() -> None:
    """None of them parses. The check runs on the event loop, so other runs wait for it."""
    answer = _block(">>> split('a,b')\n['a', 'b']\n" * 6) * 200

    start = time.perf_counter()
    assert first_syntax_error(answer) is None
    assert time.perf_counter() - start < 2


def test_the_check_prints_no_warning_about_the_answer() -> None:
    """Python 3.12 and later would print `invalid escape sequence` on the user's terminal."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert first_syntax_error(_block("def f():\n    return '\\d'")) is None

    assert seen == []


def _saved_answers() -> Iterator[tuple[dict, str]]:
    """Every answer of the January 2027 comparison, with its run."""
    saved = Path(__file__).parents[1] / "eval" / "artifacts" / "2027-01"
    for path in sorted(saved.glob("*.runs.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            run = json.loads(line)
            result = run["result"]
            answer = result.get("output") or result.get("final") or result.get("final_text")
            if answer:
                yield run, answer


def test_of_the_answers_saved_in_january_2027_only_the_broken_one_is_a_hit() -> None:
    hits = [run for run, answer in _saved_answers() if first_syntax_error(answer)]

    assert sum(1 for _ in _saved_answers()) == 75
    assert [(run["goal"], run["arm"], run["score"]["code"]) for run in hits] == [
        ("guardkit", "baseline", 0)
    ]


def test_every_file_in_those_answers_is_looked_at() -> None:
    """Real answers put files after READMEs and docstrings that have fences of their own."""
    files = 0
    for run, answer in _saved_answers():
        for block in re.finditer(r"^```python\n(.*?\n)```$", answer, re.MULTILINE | re.DOTALL):
            a_file = re.search(r"^(?:from|import|def|class) ", block[1], re.MULTILINE)
            if a_file and first_syntax_error(block[0]) is None:
                files += 1
                broken = f"{answer[: block.end(1)]}def broken(:\n{answer[block.end(1) :]}"
                assert first_syntax_error(broken), (run["goal"], run["arm"], block.start())

    assert files > 200


# --- what the second answer has to keep -------------------------------------------- #

STORE = """import json


class Store:
    def get(self, key):
        return self.data[key]

    def delete(self, key):
        del self.data[key]


print(json.dumps({})"""
ANSWER = f"""The store, its settings and what to install.

`store.py`:

{_block(STORE)}
`config.yaml`:

{_block("path: data", "yaml")}
`requirements.txt`:

{_block("requests", "")}"""
CORRECTED = ANSWER.replace("({})", "({}))")


async def _correct(first: str, second: str) -> tuple[str, str]:
    async def ask(follow_up, show) -> str:
        return second

    answer, note = await correct_once("a store", first, ask)
    assert note is not None
    return answer, note


@pytest.mark.parametrize(
    ("second", "why"),
    [
        (
            CORRECTED.replace("    def delete(self, key):\n        del self.data[key]\n", ""),
            "delete",
        ),
        (CORRECTED.partition("`config.yaml`")[0], "a yaml block"),
        (CORRECTED.partition("`requirements.txt`")[0], "a block"),
        (ANSWER.replace("```python", "```text"), "a python block"),
        (ANSWER.replace(_block(STORE), _block(STORE, ticks="~~~")), "a python block"),
        ("I closed the bracket.", "block"),
    ],
    ids=["method", "file", "file without a tag", "other tag", "other fence", "everything"],
)
async def test_a_second_answer_that_lacks_something_is_not_used(second, why) -> None:
    answer, note = await _correct(ANSWER, second)

    assert answer == ANSWER
    assert "Not corrected: the second answer left out " in note
    assert note.endswith(f"{why}.")


@pytest.mark.parametrize(("lines", "left"), [(200, 170), (200, 1), (3, 1)])
async def test_a_script_cut_short_is_not_used(lines, left) -> None:
    script = [f"print('line {n}')" for n in range(lines)]
    first = _block("\n".join(["import sys", *script, "print("]))

    answer, note = await _correct(first, _block("\n".join([*script[-left:], "print()"])))

    assert answer == first
    assert note.endswith("the second answer left out part of the code.")


async def test_a_second_answer_that_is_never_closed_is_checked_too() -> None:
    answer, note = await _correct(_block(STORE), "```python\n" + STORE)

    assert answer == _block(STORE)
    assert "the second answer does not parse either" in note


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (ANSWER, CORRECTED),
        ("A long story about stores. " * 40 + ANSWER, CORRECTED.partition("\n\n")[2]),
        (_block(BROKEN_FILE), _block('def parse(line):\n    """Split a line."""\n    return line')),
        (
            _block(FILE + "\n\n# README.md\n\n" + "How to run it, in many words. " * 20),
            _block(FILE) + "\n" + _block("How to run it, in many words. " * 20, "markdown"),
        ),
    ],
    ids=[
        "as it was",
        "without the story",
        "a short file without the faulty example",
        "the readme in a block of its own",
    ],
)
async def test_a_second_answer_that_has_everything_is_used(first, second) -> None:
    answer, note = await _correct(first, second)

    assert answer == second
    assert note.endswith("This is the second answer.")

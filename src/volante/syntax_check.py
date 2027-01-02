"""Ask the model once more when a Python file in its answer does not parse.

Such a file looks complete, and nobody notices until they run it. With a rule about the layout of
files in the prompt, 1 synthesis in 8 still held one: usually a README inside the Python block. So
did the one answer with which a single call failed its goal in January 2027 (``guardkit``,
eval/artifacts/2027-01).

Narrow on purpose. A model that tags a block ``python`` says that it is Python, and only that claim
is checked: nothing here judges the code, or knows whether Python was wanted. And it is one more
call, not a loop: a second answer that is no better, or that lacks something, is not used.
"""

from __future__ import annotations

import ast
import re
import sys
import textwrap
import warnings
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator
from typing import Any

from volante.providers.base import ProviderError
from volante.types import CanonicalMessage, text

# What the reader of a stream sees after the first answer. The second one is not streamed: two
# long ones in a row are hard to tell apart.
_MORE_MAY_FOLLOW = (
    "\n\n[A Python file above does not parse. "
    "If the model can correct it, the whole answer follows again.]\n"
)

# A line that opens or closes a block: its indent, the backticks, and the tag of what it opens.
_FENCE = re.compile(r"^([ \t]*)(`{3,})([^`\r\n]*)\r?$", re.MULTILINE)
# A block with one of these is a file. A signature, a console session or another excerpt has
# none, and does not have to parse.
_FILE_LINE = re.compile(
    r"^(?:import\s|from\s+\S+\s+import\s|(?:async\s+def|def|class)\s.*:[ \t]*(?:#.*)?\r?$)",
    re.MULTILINE,
)
_DEFINED = re.compile(r"^[ \t]*(?:async )?(?:def|class) (\w+)", re.MULTILINE)
# shortcut: this is the Python that runs Volante, so on 3.11 the syntax of 3.12 counts as a
# mistake, and Python 2 always does. Read the version from the goal once people ask for one.
_PYTHON = f"Python {sys.version_info.major}.{sys.version_info.minor}"


def _tag(fence: re.Match[str]) -> str:
    return (fence[3].lower().split() or [""])[0]


def _syntax_error(source: str) -> SyntaxError | None:
    """Why ``source`` is not Python. None when it is, and when the parser gives up on it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Python would print them on the user's terminal
        try:
            ast.parse(source)
        except SyntaxError as error:
            return error if error.lineno else None  # a null byte has no line to show
        except (ValueError, RecursionError, MemoryError):
            return None
    return None


def _python_blocks(answer: str) -> Iterator[tuple[str, SyntaxError | None]]:
    """The source of every ```python block in ``answer``, and the error in it."""
    fences = list(_FENCE.finditer(answer))
    done = 0
    for at, fence in enumerate(fences):
        if fence.start() < done or _tag(fence) != "python":
            continue
        start, later = fence.end() + 1, fences[at + 1 :]
        # It ends at a fence that is as long and not indented deeper: a docstring has its own.
        closing = (
            other.start()
            for other in later
            if len(other[1]) <= len(fence[1]) and len(other[2]) >= len(fence[2])
        )
        done = next(closing, len(answer))
        source = textwrap.dedent(answer[start:done])
        error = _syntax_error(source)
        if error is not None and "triple-quoted" in error.msg:
            # A string is still open, so that fence was part of it. The block is fine if it
            # parses up to a later one.
            for other in later:
                whole = textwrap.dedent(answer[start : other.start()])
                if _syntax_error(whole) is None:
                    source, error, done = whole, None, other.start()
                    break
        yield source, error


def first_syntax_error(answer: str, goal: str = "") -> SyntaxError | None:
    """The error in the first Python file of ``answer`` that does not parse, else None."""
    asked = " ".join(goal.split())
    for source, error in _python_blocks(answer):
        if (
            error is not None
            and _FILE_LINE.search(source)
            and not (error.text or "").startswith(("%", "!"))  # a notebook cell
            and " ".join(source.split()) not in asked  # the user's own code, quoted
        ):
            return error
    return None


def _left_out(first: str, second: str) -> str | None:
    """What the first answer has and the second one lacks."""
    had, has = (Counter(map(_tag, _FENCE.finditer(answer))) for answer in (first, second))
    if lost := had - has:
        return f"a {max(lost)} block".replace("  ", " ")
    before, after = ("\n".join(s for s, _ in _python_blocks(a)) for a in (first, second))
    names = set(_DEFINED.findall(before)) - set(_DEFINED.findall(after))
    if names:
        return ", ".join(sorted(names))
    # The faulty lines may go: a tenth of the code or, in a short file, 300 characters, but never
    # half of it. Code may also turn into text, like a README that moves to its own block.
    # shortcut: one function cut short in a long file goes unseen. Compare them one by one if
    # that turns out to happen.
    was = len(before)
    least = max(was / 2, min(0.9 * was, was - 300))
    if len(after) < least and len(second) < 0.9 * len(first):
        return "part of the code"
    return None


async def correct_once(
    goal: str,
    answer: str,
    ask: Callable[[list[CanonicalMessage], Callable[[str], Any] | None], Awaitable[str]],
    on_text: Callable[[str], Any] | None = None,
) -> tuple[str, str | None]:
    """The answer to use and, when a file in the first one did not parse, a note for its reader.

    ``ask`` makes the second call: it gets the messages to add to the conversation and what to
    stream to, and returns the whole new answer. The first answer is complete and paid for, so
    no failure of that call is an error of the run.
    """
    error = first_syntax_error(answer, goal)
    if error is None:
        return answer, None
    line = " ".join((error.text or "").split())[:120]
    what = f"{error.msg}, line {error.lineno}: {line}"
    # "above" and not "previous": a subscription CLI gets all messages as one text, without roles.
    correction = (
        f"{_PYTHON} cannot parse a ```python block in your answer above: {what}\n"
        "Send the complete answer again, corrected. Keep every file and every other code block, "
        "but a ```python block must contain ONLY Python — move any README or prose into its own "
        "separate block."
    )
    try:
        if on_text is not None and on_text(_MORE_MAY_FOLLOW):
            raise ProviderError("the caller asked to stop", retryable=False)
        # No text, but the caller can still ask to stop.
        show = None if on_text is None else lambda _delta: on_text("")
        second = await ask([text("assistant", answer), text("user", correction)], show)
    except Exception as failure:  # noqa: BLE001 - see the docstring
        why = str(failure) or type(failure).__name__
    else:
        if first_syntax_error(second, goal) is not None:
            why = "the second answer does not parse either"
        elif lacks := _left_out(answer, second):
            why = f"the second answer left out {lacks}"
        else:
            return second, (
                f"{_PYTHON} could not parse a file in the first answer ({what}), so the model was "
                "asked again. This is the second answer."
            )
    return answer, f"{_PYTHON} cannot parse a file in this answer ({what}). Not corrected: {why}."

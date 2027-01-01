"""On Windows, skip the eval tests that reach the scorer, and only those.

The scorer isolates code with POSIX process groups and rlimits. Hand-written markers would
be about 80 lines that nothing keeps true; asking the scorer itself cannot go stale.
"""

from __future__ import annotations

import os

import pytest

from eval import harness


@pytest.fixture(autouse=True)
def _skip_where_the_scorer_cannot_run(monkeypatch: pytest.MonkeyPatch) -> None:
    if os.name != "posix":
        monkeypatch.setattr(
            harness, "require_posix", lambda: pytest.skip("the eval scorer needs POSIX")
        )

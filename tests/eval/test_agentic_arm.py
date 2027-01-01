from __future__ import annotations

import pytest
from eval.harness import AgenticArmResult, run_agentic_single, score_agentic

from volante.providers.base import ProviderError
from volante.providers.fake import FakeProvider
from volante.registry import Registry
from volante.types import (
    CanonicalRequest,
    CanonicalResponse,
    ModelInfo,
    TextBlock,
    ToolUseBlock,
    Usage,
)


def _model(mid: str) -> ModelInfo:
    return ModelInfo(
        id=mid,
        provider="fake",
        strengths={"coding"},
        context_window=100_000,
        max_output_tokens=4096,
        supports_tools=True,
        cost_per_1k_in=0.001,
        cost_per_1k_out=0.002,
    )


def _resp(content, stop, usage=(3, 2)) -> CanonicalResponse:
    return CanonicalResponse(
        content=content,
        usage=Usage(prompt_tokens=usage[0], completion_tokens=usage[1]),
        model="m1",
        stop_reason=stop,
        latency_ms=1,
    )


# Runner referensi minimal untuk score_agentic. Memakai call_solution, TIDAK
# `from solution import`: the runner holds the nonce, so the solution must never be
# importable by it. The model's files live in repo/ and the runner runs from _grade/,
# which is the whole forgery defence — a fixture that imported directly was relying on
# the two being the same directory, and that is exactly the arrangement that let a
# model-named `json.py` forge a passing line.
_REF = (
    "import json, sys\n"
    "def main():\n"
    "    total = 2\n"
    "    p = 0\n"
    "    for a, b in [('Hi There', 'hi-there'), ('A_B', 'a-b')]:\n"
    "        try:\n"
    "            if call_solution('slugify', a) == b: p += 1\n"
    "        except Exception: pass\n"
    "    print(_TAG + json.dumps({'passed': p, 'total': total}))\n"
    "if __name__ == '__main__':\n"
    "    main(); sys.exit(0)\n"
)

_GOOD = (
    "import re\n"
    "def slugify(t):\n"
    "    t = t.lower().replace('_', '-').replace(' ', '-')\n"
    "    t = re.sub(r'[^a-z0-9-]', '', t)\n"
    "    t = re.sub(r'-+', '-', t).strip('-')\n"
    "    return t\n"
)
_BROKEN = "def slugify(t):\n    return t\n"


@pytest.mark.asyncio
async def test_run_agentic_single_captures_workspace() -> None:
    # Tool menulis solution.py + test_x.py + README.md ke workspace (cwd sandbox).
    code = (
        "open('solution.py','w').write(" + repr(_GOOD) + ")\n"
        "open('test_x.py','w').write('def test_ok():\\n    assert True\\n')\n"
        "open('README.md','w').write('# readme\\n')\n"
    )
    provider = FakeProvider(
        responses=[
            _resp([ToolUseBlock(id="u1", name="run_python", input={"code": code})], "tool_use"),
            _resp([TextBlock(text="done")], "end_turn"),
        ]
    )
    res = await run_agentic_single("goal", provider, "m1", Registry([_model("m1")]))
    assert isinstance(res, AgenticArmResult)
    assert "def slugify" in res.solution_code
    assert res.has_tests is True
    assert res.has_readme is True
    assert res.duration_ms >= 0
    assert res.usage_total["m1"].completion_tokens == 4  # 2 turn x 2
    # Without these, a 0.0 cannot be told from an answer that the harness read wrongly.
    assert res.final_text == "done"
    assert [(call["tool"], call["input"]) for call in res.calls] == [("run_python", {"code": code})]
    assert res.calls[0]["result"].startswith("exit=0")


@pytest.mark.asyncio
async def test_run_agentic_single_does_not_read_through_a_planted_symlink(
    tmp_path,
) -> None:
    # Sisi-BACA dari escape yang ditambal di 0.3.2. Workspace itu bind-mount sandbox,
    # jadi kode model memilikinya: ia bisa menaruh `solution.py` sebagai symlink dan
    # proses host yang tepercaya membacanya ke dalam hasil yang dinilai & dilaporkan.
    secret = tmp_path / "host_only.py"
    secret.write_text("HOST_ONLY_SECRET = 1\ndef test_planted():\n    assert True\n")
    code = (
        "import os\n"
        f"os.symlink({str(secret)!r}, 'solution.py')\n"
        f"os.symlink({str(secret)!r}, 'test_planted.py')\n"
    )
    provider = FakeProvider(
        responses=[
            _resp([ToolUseBlock(id="u1", name="run_python", input={"code": code})], "tool_use"),
            _resp([TextBlock(text="no code fence here")], "end_turn"),
        ]
    )

    res = await run_agentic_single("goal", provider, "m1", Registry([_model("m1")]))

    assert "HOST_ONLY_SECRET" not in res.solution_code
    assert res.has_tests is False, "a planted link was counted as the model's own tests"


@pytest.mark.asyncio
async def test_run_agentic_single_bounds_an_oversized_solution() -> None:
    # `read_text()` on a model-controlled path has no ceiling; the arm only ever
    # needs enough source to score.
    code = "open('solution.py','w').write('#' + 'a' * 3_000_000)\n"
    provider = FakeProvider(
        responses=[
            _resp([ToolUseBlock(id="u1", name="run_python", input={"code": code})], "tool_use"),
            _resp([TextBlock(text="done")], "end_turn"),
        ]
    )

    res = await run_agentic_single("goal", provider, "m1", Registry([_model("m1")]))

    assert 0 < len(res.solution_code) <= 1_000_000


class _FailProvider:
    name = "m1"

    async def complete(self, req: CanonicalRequest) -> CanonicalResponse:
        raise ProviderError("infra down", retryable=False)

    async def stream(self, req: CanonicalRequest, on_text) -> CanonicalResponse:
        raise ProviderError("infra down", retryable=False)


@pytest.mark.asyncio
async def test_run_agentic_single_surfaces_provider_failure() -> None:
    # Regresi H1: kegagalan terminal arm agentic TIDAK boleh diam-diam jadi 0.0
    # tak-terbedakan. res.error harus terisi supaya report bisa memisahkan
    # "arm gagal jalan" dari "solusi buruk sungguhan".
    res = await run_agentic_single("goal", _FailProvider(), "m1", Registry([_model("m1")]))
    assert isinstance(res, AgenticArmResult)
    assert res.error is not None
    assert "ProviderError" in res.error
    assert "infra down" in res.error
    assert res.solution_code == ""  # tak ada file ditulis sebelum gagal


@pytest.mark.asyncio
async def test_run_agentic_single_success_has_no_error() -> None:
    provider = FakeProvider(
        responses=[
            _resp(
                [
                    ToolUseBlock(
                        id="u1",
                        name="run_python",
                        input={"code": "print('verified')"},
                    )
                ],
                "tool_use",
            ),
            _resp([TextBlock(text="done")], "end_turn"),
        ]
    )
    res = await run_agentic_single("goal", provider, "m1", Registry([_model("m1")]))
    assert res.error is None


@pytest.mark.asyncio
async def test_run_agentic_single_scores_a_tool_free_answer_instead_of_failing_it() -> None:
    provider = FakeProvider(responses=[_resp([TextBlock(text="claimed success")], "end_turn")])

    res = await run_agentic_single(
        "goal",
        provider,
        "m1",
        Registry([_model("m1")]),
    )

    # This arm OFFERS tools; it does not require them. A model that answers in one
    # turn has done the arm's job in the cheapest way, so the answer is scored and the
    # empty tool list is recorded — failing it measured our contract, not the model.
    assert res.error is None
    assert res.tools_used == ()


def test_score_agentic_good_vs_broken() -> None:
    good = AgenticArmResult(_GOOD, True, True, {}, 0.0, 0)
    broken = AgenticArmResult(_BROKEN, True, True, {}, 0.0, 0)
    sg = score_agentic(good, _REF)
    sb = score_agentic(broken, _REF)
    assert sg["code"] == 1.0
    assert sg["composite"] == 1.0
    assert sb["code"] < 1.0
    assert sb["composite"] == sb["code"]  # tests and a README add no points

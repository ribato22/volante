from __future__ import annotations

import os
from pathlib import Path

import pytest

from volante.tools.docker_sandbox import DockerSandbox
from volante.tools.run_python import RunPythonTool
from volante.tools.sandbox import Sandbox

posix_only = pytest.mark.skipif(
    os.name == "nt", reason="the subprocess sandbox needs process groups and rlimits"
)


def _tool(tmp_path: Path, **kw) -> RunPythonTool:
    return RunPythonTool(Sandbox(tmp_path), **kw)


def test_spec_shape(tmp_path: Path) -> None:
    t = _tool(tmp_path)
    assert t.name == "run_python"
    assert t.spec.name == "run_python"
    assert t.spec.input_schema["required"] == ["code"]


@posix_only
async def test_runs_and_reports_stdout(tmp_path: Path) -> None:
    out = await _tool(tmp_path).run({"code": "print('hi')"})
    assert "exit=0" in out
    assert "hi" in out


async def test_missing_code_returns_error_string_not_exception(tmp_path: Path) -> None:
    out = await _tool(tmp_path).run({})
    assert "error" in out.lower()


@posix_only
async def test_large_output_is_capped(tmp_path: Path) -> None:
    out = await _tool(tmp_path, max_result_chars=200).run({"code": "print('A' * 5000)"})
    assert len(out) <= 200
    assert "[output truncated]" in out


@posix_only
async def test_reports_sandbox_output_limit(tmp_path: Path) -> None:
    tool = RunPythonTool(
        Sandbox(tmp_path, timeout_s=5.0, max_output_bytes=256),
        max_result_chars=1_000,
    )
    out = await tool.run(
        {
            "code": (
                "import sys\nwhile True:\n    sys.stdout.write('x' * 65536)\n    sys.stdout.flush()"
            )
        }
    )

    assert "exit=output_limit" in out
    assert "sandbox output truncated" in out


def test_the_model_hears_what_the_docker_sandbox_lacks(tmp_path) -> None:
    """Nobody said so. A model spent six of its eight turns looking for pytest."""
    isolated = RunPythonTool(DockerSandbox(tmp_path)).spec.description
    on_this_machine = RunPythonTool(Sandbox(tmp_path)).spec.description

    assert "no pytest, no network" in isolated
    assert "pytest" not in on_this_machine


def test_an_image_of_the_caller_is_not_called_empty(tmp_path) -> None:
    """Somebody who brings an image with pytest in it wants the model to use pytest."""
    own_image = RunPythonTool(DockerSandbox(tmp_path, image="my/python-with-pytest"))

    assert "pytest" not in own_image.spec.description

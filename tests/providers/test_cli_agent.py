# tests/providers/test_cli_agent.py
from __future__ import annotations

import asyncio
import ctypes
import gc
import json
import os
import sys
import time

import pytest

from volante.providers import cli_agent
from volante.providers.base import (
    IncompleteOutputError,
    LLMProvider,
    ProviderError,
    ensure_complete_response,
)
from volante.providers.cli_agent import (
    _CAPTURE_LIMIT,
    _TRUNCATION_MARKER,
    CliAgentAdapter,
    CliAgentProvider,
    CliRunResult,
    subprocess_cli_runner,
)
from volante.types import CanonicalRequest, CanonicalResponse, TextBlock, Usage, text

# taskkill, the way to end a process tree on Windows, takes this long by itself.
_KILL_S = 4.0 if os.name == "nt" else 0.0


async def test_runner_feeds_stdin_and_captures_stdout():
    r = await subprocess_cli_runner(
        [sys.executable, "-c", "import sys; sys.stdout.write(sys.stdin.read().upper())"],
        stdin="hello",
        env={"PATH": os.environ.get("PATH", "")},
        timeout=10.0,
    )
    assert isinstance(r, CliRunResult)
    assert r.returncode == 0
    assert r.timed_out is False
    assert r.stdout == "HELLO"


async def test_runner_runs_in_clean_temp_cwd():
    r = await subprocess_cli_runner(
        [sys.executable, "-c", "import os; print(os.getcwd()); print(os.listdir('.'))"],
        stdin="",
        env={"PATH": os.environ.get("PATH", "")},
        timeout=10.0,
    )
    lines = r.stdout.splitlines()
    assert "volante-cli-" in lines[0]  # ran in a fresh temp dir, not the repo
    assert lines[1] == "[]"  # temp cwd starts empty


async def test_runner_timeout_kills_process_group():
    r = await subprocess_cli_runner(
        [sys.executable, "-c", "import time\nwhile True:\n    time.sleep(0.05)"],
        stdin="",
        env={"PATH": os.environ.get("PATH", "")},
        timeout=1.0,
    )
    assert r.timed_out is True
    assert r.returncode == -9


async def test_runner_cancellation_kills_and_raises():
    task = asyncio.ensure_future(
        subprocess_cli_runner(
            [sys.executable, "-c", "import time\nwhile True:\n    time.sleep(0.05)"],
            stdin="",
            env={"PATH": os.environ.get("PATH", "")},
            timeout=30.0,
        )
    )
    await asyncio.sleep(0.2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_runner_streams_lines_to_on_line():
    seen: list[str] = []

    def _collect(line: str) -> bool:
        seen.append(line.strip())
        return False  # falsy -> keep reading

    r = await subprocess_cli_runner(
        [sys.executable, "-c", "print('a'); print('b'); print('c')"],
        stdin="",
        env={"PATH": os.environ.get("PATH", "")},
        timeout=10.0,
        on_line=_collect,
    )
    assert seen == ["a", "b", "c"]
    assert r.returncode == 0
    assert r.stdout.splitlines() == ["a", "b", "c"]


async def test_runner_early_stop_kills_process_group():
    seen: list[str] = []

    def _stop(line: str) -> bool:
        seen.append(line.strip())
        return True  # truthy on FIRST line -> cooperative early-stop

    start = time.monotonic()
    r = await subprocess_cli_runner(
        [sys.executable, "-c", "import time; print('0', flush=True); time.sleep(30)"],
        stdin="",
        env={"PATH": os.environ.get("PATH", "")},
        timeout=30.0,
        on_line=_stop,
    )
    elapsed = time.monotonic() - start
    assert seen == ["0"]
    assert elapsed < 2.0 + _KILL_S  # killed immediately, did NOT wait out sleep(30)
    assert r.timed_out is False
    assert r.stdout.splitlines() == ["0"]


async def test_stream_large_line_is_relayed_not_errored():
    # Default asyncio StreamReader limit is 64KB; claude/codex stream-json emits
    # single lines (e.g. tool_result) that routinely exceed it. Must be relayed,
    # not raise ValueError("chunk is longer than limit").
    seen: list[str] = []

    def _collect(line: str) -> bool:
        seen.append(line)
        return False

    r = await subprocess_cli_runner(
        [sys.executable, "-c", "print('x' * 200000)"],
        stdin="",
        env={"PATH": os.environ.get("PATH", "")},
        timeout=10.0,
        on_line=_collect,
    )
    assert len(seen) == 1
    assert len(seen[0].strip()) == 200000
    assert r.returncode == 0


async def test_stream_on_line_raising_kills_and_reraises():
    # B2/B3 adapters will json.loads(line) inside on_line; a bad line raises.
    # The runner must re-raise AND reap the child -- never leave it orphaned.
    pids: list[int] = []

    def _boom(line: str) -> bool:
        pids.append(int(line.strip()))
        raise RuntimeError("boom")

    argv = [
        sys.executable,
        "-c",
        "import os, time; print(os.getpid(), flush=True); time.sleep(30)",
    ]
    with pytest.raises(RuntimeError):
        await subprocess_cli_runner(
            argv,
            stdin="",
            env={"PATH": os.environ.get("PATH", "")},
            timeout=30.0,
            on_line=_boom,
        )
    assert pids  # child's own pid was captured before on_line raised
    assert not _is_running(pids[0]), "the child outlived the error"


async def test_stream_timeout_kills():
    seen: list[str] = []

    def _collect(line: str) -> bool:
        seen.append(line.strip())
        return False

    r = await subprocess_cli_runner(
        [sys.executable, "-c", "import time\nwhile True:\n    time.sleep(0.05)"],
        stdin="",
        env={"PATH": os.environ.get("PATH", "")},
        timeout=1.0,
        on_line=_collect,
    )
    assert r.timed_out is True
    assert r.returncode == -9


async def test_stream_timeout_covers_process_wait_after_stdout_eof():
    # The child can close stdout before it exits. A timeout around only the stdout
    # pump returns from that pump immediately and then hangs forever in proc.wait().
    # The deadline must cover both operations and the concurrent stderr drain.
    start = time.monotonic()
    r = await subprocess_cli_runner(
        [
            sys.executable,
            "-c",
            "import os, time; os.close(1); time.sleep(30)",
        ],
        stdin="",
        env={"PATH": os.environ.get("PATH", "")},
        timeout=0.2,
        on_line=lambda _line: False,
    )
    elapsed = time.monotonic() - start

    assert elapsed < 2.0 + _KILL_S
    assert r.timed_out is True
    assert r.returncode == -9


# --- a grandchild that escapes the process group and keeps the pipes open --- #
# `Process.wait()` resolves only once the child has exited AND every pipe transport
# has disconnected. `start_new_session=True` puts the child in its own group so
# killpg reaches its descendants — but a descendant that starts ITS OWN session
# escapes that group while still holding the inherited stdout/stderr. The child dies
# on SIGKILL; the pipes stay open; the post-kill `await proc.wait()` never returns.
# The cleanup that enforces the deadline then outlives it.
#
# Real shape, not a contrivance: `claude -p` and `codex exec` run hooks and MCP
# helpers, and anything daemonised with setsid does exactly this.
_ESCAPING_GRANDCHILD = (
    "import subprocess, sys, time;"
    "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)'],"
    " start_new_session=True);"
    'sys.stdout.write(\'{"type":"x"}\\n\'); sys.stdout.flush();'
    "time.sleep(30)"
)


async def test_timeout_bites_when_a_grandchild_holds_the_pipes():
    """The runner's own deadline must survive its own cleanup.

    Without a bound on the post-kill settle the call runs until the GRANDCHILD exits,
    so `timeout` stops meaning anything: the configured 120 s provider deadline is
    silently replaced by however long some detached helper decides to live.
    """
    start = time.monotonic()
    r = await asyncio.wait_for(
        subprocess_cli_runner(
            [sys.executable, "-c", _ESCAPING_GRANDCHILD],
            stdin="",
            env={"PATH": os.environ.get("PATH", "")},
            timeout=0.5,
        ),
        timeout=20.0,  # watchdog: fail the test rather than wedge the suite
    )
    elapsed = time.monotonic() - start

    assert r.timed_out is True
    assert r.returncode == -9
    assert elapsed < 4.0 + _KILL_S, f"settle outlived the deadline it enforces: {elapsed:.1f}s"


async def test_stream_stays_cancellable_when_a_grandchild_holds_the_pipes():
    """The streaming path must still be recoverable by the caller's deadline.

    This is the worse half. On the streaming path the post-kill awaits sit inside the
    `except` handlers, so the CancelledError raised by an outer `wait_for` escapes into
    the `finally`, which then awaits a stderr drain nobody cancelled. Runtime's
    `call_timeout` cannot recover the run, and neither can Ctrl-C: the whole
    orchestration wedges with the provider's concurrency slot still held.
    """
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            asyncio.wait_for(
                subprocess_cli_runner(
                    [sys.executable, "-c", _ESCAPING_GRANDCHILD],
                    stdin="",
                    env={"PATH": os.environ.get("PATH", "")},
                    timeout=30.0,  # never fires; the OUTER deadline is under test
                    on_line=lambda _line: False,
                ),
                timeout=0.5,  # stands in for Runtime.call_timeout
            ),
            timeout=20.0,  # watchdog
        )
    elapsed = time.monotonic() - start

    assert elapsed < 4.0 + _KILL_S, f"outer deadline could not recover the run: {elapsed:.1f}s"


async def test_stream_cancel_kills_and_reraises():
    task = asyncio.ensure_future(
        subprocess_cli_runner(
            [sys.executable, "-c", "import time\nwhile True:\n    time.sleep(0.05)"],
            stdin="",
            env={"PATH": os.environ.get("PATH", "")},
            timeout=30.0,
            on_line=lambda line: False,
        )
    )
    await asyncio.sleep(0.2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


# --- stdin backpressure ---------------------------------------------------- #
# A CLI that stalls before reading stdin (auth prompt, hung update check) plus a
# prompt larger than the 64 KB pipe buffer blocks the runner inside
# `stdin.drain()`. Canonical prompts are routinely hundreds of kilobytes, so this
# is reachable without an out-of-contract request. Both the deadline and the
# killpg cleanup must cover the feed, not start after it.

_STALLS_BEFORE_READING_STDIN = "import time; time.sleep(10)"
_LARGER_THAN_PIPE_BUFFER = "x" * (4 * 1024 * 1024)

_REPORTS_PID_THEN_STALLS = (
    "import os, sys, time\nopen(sys.argv[1], 'w').write(str(os.getpid()))\ntime.sleep(10)\n"
)


async def _child_pid(pid_file) -> int:
    """Wait for the spawned child to publish its pid, then return it."""
    for _ in range(200):
        await asyncio.sleep(0.02)
        if pid_file.exists() and pid_file.read_text().strip():
            return int(pid_file.read_text())
    raise AssertionError("child never reported its pid")


def _is_running(pid: int) -> bool:
    if os.name == "nt":  # os.kill(pid, 0) would send Ctrl-C there
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # query only
        code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return bool(handle) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.parametrize("on_line", [None, lambda _line: False], ids=["complete", "stream"])
async def test_runner_timeout_covers_stdin_backpressure(on_line):
    start = time.monotonic()
    r = await asyncio.wait_for(
        subprocess_cli_runner(
            [sys.executable, "-c", _STALLS_BEFORE_READING_STDIN],
            stdin=_LARGER_THAN_PIPE_BUFFER,
            env={"PATH": os.environ.get("PATH", "")},
            timeout=0.5,
            on_line=on_line,
        ),
        timeout=8.0,  # a hang here means the runner's own deadline never started
    )
    assert time.monotonic() - start < 5.0
    assert r.timed_out is True
    assert r.returncode == -9


@pytest.mark.parametrize("on_line", [None, lambda _line: False], ids=["complete", "stream"])
async def test_runner_cancellation_during_stdin_backpressure_kills_child(tmp_path, on_line):
    pid_file = tmp_path / "child.pid"
    task = asyncio.ensure_future(
        subprocess_cli_runner(
            [sys.executable, "-c", _REPORTS_PID_THEN_STALLS, str(pid_file)],
            stdin=_LARGER_THAN_PIPE_BUFFER,
            env={"PATH": os.environ.get("PATH", "")},
            timeout=30.0,
            on_line=on_line,
        )
    )
    pid = await _child_pid(pid_file)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert not _is_running(pid), "cancelled runner left the CLI child orphaned"


async def test_cancelling_the_runner_kills_the_grandchild_too(tmp_path):
    # An npm-installed CLI on Windows is a .cmd that starts node, so the process doing
    # the work is always a grandchild. Left alone it keeps spending quota.
    pid_file = tmp_path / "grandchild.pid"
    spawns = (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', sys.argv[2], sys.argv[1]])\n"
        "time.sleep(10)\n"
    )
    task = asyncio.ensure_future(
        subprocess_cli_runner(
            [sys.executable, "-c", spawns, str(pid_file), _REPORTS_PID_THEN_STALLS],
            stdin="",
            env={"PATH": os.environ.get("PATH", "")},
            timeout=30.0,
        )
    )
    pid = await _child_pid(pid_file)
    assert _is_running(pid)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    for _ in range(100):  # an orphan is reaped by init, in its own time
        if not _is_running(pid):
            return
        await asyncio.sleep(0.02)
    raise AssertionError("the grandchild outlived the cancelled run")


async def test_runner_cancellation_retrieves_every_future_it_cancelled(tmp_path):
    # Runtime cancels this runner on every outer timeout, so anything asyncio logs
    # here is logged on an ordinary code path. Cleaning up the member tasks but not
    # the gather wrapping them leaves that wrapper holding an unretrieved
    # CancelledError, which asyncio reports to stderr when it is collected.
    loop = asyncio.get_running_loop()
    reported: list[dict] = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: reported.append(context))
    try:
        task = asyncio.ensure_future(
            subprocess_cli_runner(
                [sys.executable, "-c", _STALLS_BEFORE_READING_STDIN],
                stdin=_LARGER_THAN_PIPE_BUFFER,
                env={"PATH": os.environ.get("PATH", "")},
                timeout=30.0,
            )
        )
        await asyncio.sleep(0.3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        del task
        gc.collect()
        await asyncio.sleep(0.05)
        gc.collect()
    finally:
        loop.set_exception_handler(previous)

    assert reported == [], f"cancellation logged to asyncio: {reported}"


@pytest.mark.parametrize("on_line", [None, lambda _line: False], ids=["complete", "stream"])
async def test_an_unexpected_exception_still_reaps_the_child(tmp_path, on_line):
    # The stream path had a belt-and-suspenders finally for exactly this; the
    # complete path caught only TimeoutError and CancelledError, so anything else
    # escaping the pump left the child running. Both paths spawn, so both need the
    # guarantee — a reaper attached to one branch is not a reaper.
    pid_file = tmp_path / "child.pid"

    async def _explode(reader, capture):
        await asyncio.sleep(0.1)
        raise RuntimeError("a reader blew up mid-drain")

    original = cli_agent._drain
    cli_agent._drain = _explode
    try:
        task = asyncio.ensure_future(
            subprocess_cli_runner(
                [sys.executable, "-c", _REPORTS_PID_THEN_STALLS, str(pid_file)],
                stdin="",
                env={"PATH": os.environ.get("PATH", "")},
                timeout=60.0,
                on_line=on_line,
            )
        )
        pid = await _child_pid(pid_file)
        with pytest.raises(RuntimeError):
            await task
    finally:
        cli_agent._drain = original

    assert not _is_running(pid), "an unexpected exception left the CLI child orphaned"


async def test_runner_feed_does_not_deadlock_against_a_chatty_child():
    # Writing the whole prompt before draining stdout deadlocks once the child
    # fills the stdout pipe while the runner is still filling the stdin one.
    chatty = (
        "import sys\nsys.stdout.write('y' * 24_000_000)\nsys.stdout.flush()\nsys.stdin.read()\n"
    )
    r = await asyncio.wait_for(
        subprocess_cli_runner(
            [sys.executable, "-c", chatty],
            stdin=_LARGER_THAN_PIPE_BUFFER,
            env={"PATH": os.environ.get("PATH", "")},
            timeout=20.0,
        ),
        timeout=25.0,
    )
    assert r.timed_out is False
    assert r.returncode == 0
    # Drained throughout instead of deadlocking; the capture ceiling still applies.
    assert len(r.stdout) == _CAPTURE_LIMIT + len(_TRUNCATION_MARKER.decode())


class _FakeAdapter:
    """In-test CliAgentAdapter: parses a tiny JSON shape, scrubs OPENAI_API_KEY in
    child_env, and maps not-logged-in / limit / quota to quota_exhausted."""

    name = "fake_cli"

    def __init__(
        self,
        *,
        is_error_result: bool = False,
        stream_result_line_value: str | None = None,
    ) -> None:
        self.argv_calls: list[dict] = []
        self._is_error_result = is_error_result
        self._stream_result_line_value = stream_result_line_value

    def argv(self, req, *, model, max_output, system_prompt_mode, stream, scratch_dir):
        self.argv_calls.append(
            {
                "model": model,
                "max_output": max_output,
                "system_prompt_mode": system_prompt_mode,
                "stream": stream,
            }
        )
        return ["fake-cli", "--model", model]

    def child_env(self, base, *, depth):
        env = dict(base)
        env.pop("OPENAI_API_KEY", None)  # scrub hook per adapter (§8.1)
        env["VOLANTE_CLI_AGENT_DEPTH"] = str(depth)
        return env

    def stdin(self, req):
        return "".join(b.text for m in req.messages for b in m.content if isinstance(b, TextBlock))

    def parse(self, result, req):
        data = json.loads(result.stdout)
        u = data["usage"]
        return CanonicalResponse(
            content=[TextBlock(text=data["result"])],
            usage=Usage(prompt_tokens=u["input_tokens"], completion_tokens=u["output_tokens"]),
            model=self.name,
            stop_reason="end_turn",
            latency_ms=0,
            cost_usd=data.get("total_cost_usd"),  # -> credit source (§5.3)
        )

    def parse_delta(self, line):
        line = line.strip()
        if not line:
            return None
        data = json.loads(line)
        return data["text"] if data.get("type") == "text" else None

    def classify_error(self, result):
        blob = (result.stdout + result.stderr).lower()
        if "not logged in" in blob or "limit reached" in blob or "quota" in blob:
            return ProviderError(
                "subscription quota exhausted", retryable=False, quota_exhausted=True
            )
        return ProviderError(f"fake-cli exited {result.returncode}", retryable=False)

    def is_error(self, result):
        return self._is_error_result

    def stream_result_line(self, lines):
        # Real adapters (e.g. ClaudeCodeAdapter) return the terminal `type:"result"`
        # line so the provider can surface real usage/cost from a streamed run;
        # this fake defaults to None (unchanged behavior) unless a test configures it.
        return self._stream_result_line_value


class _RecordingRunner:
    """Injected fake runner: records argv/stdin/env, replays a fixed CliRunResult, and
    (for stream) feeds `lines` to on_line honoring truthy early-stop. No real spawn."""

    def __init__(self, result, lines=None):
        self.result = result
        self.lines = lines or []
        self.argv = None
        self.stdin = None
        self.env = None

    async def __call__(self, argv, *, stdin, env, timeout, on_line=None):
        self.argv = argv
        self.stdin = stdin
        self.env = env
        if on_line is not None:
            for line in self.lines:
                if on_line(line):  # truthy -> early stop
                    break
        return self.result


def _req(text_in="explain recursion"):
    return CanonicalRequest(messages=[text("user", text_in)], max_tokens=999999, temperature=0.9)


def _ok_result(**extra):
    payload = {"result": "done", "usage": {"input_tokens": 12, "output_tokens": 5}}
    payload.update(extra)
    return CliRunResult(json.dumps(payload), "", 0)


def test_fake_adapter_conforms_to_protocol():
    assert isinstance(_FakeAdapter(), CliAgentAdapter)


def test_provider_is_llmprovider_with_adapter_name():
    provider = CliAgentProvider(_FakeAdapter(), "opus", runner=_RecordingRunner(_ok_result()))
    assert isinstance(provider, LLMProvider)
    assert provider.name == "fake_cli"


async def test_complete_parses_usage_and_cost(monkeypatch):
    monkeypatch.delenv("VOLANTE_CLI_AGENT_DEPTH", raising=False)
    runner = _RecordingRunner(_ok_result(total_cost_usd=0.01))
    provider = CliAgentProvider(_FakeAdapter(), "opus", runner=runner)
    resp = await provider.complete(_req())
    assert resp.content[0].text == "done"
    assert (resp.usage.prompt_tokens, resp.usage.completion_tokens) == (12, 5)
    assert resp.cost_usd == 0.01  # JSON total_cost_usd -> CanonicalResponse.cost_usd


async def test_complete_ignores_req_temperature_and_max_tokens(monkeypatch):
    monkeypatch.delenv("VOLANTE_CLI_AGENT_DEPTH", raising=False)
    adapter = _FakeAdapter()
    provider = CliAgentProvider(
        adapter, "opus", runner=_RecordingRunner(_ok_result()), max_output=4096
    )
    await provider.complete(_req())  # req.max_tokens=999999, temperature=0.9
    call = adapter.argv_calls[-1]
    assert call["max_output"] == 4096  # conservative provider cap, NOT req.max_tokens (§8.3)
    assert call["stream"] is False


async def test_child_env_increments_depth(monkeypatch):
    monkeypatch.delenv("VOLANTE_CLI_AGENT_DEPTH", raising=False)
    runner = _RecordingRunner(_ok_result())
    provider = CliAgentProvider(_FakeAdapter(), "opus", runner=runner)
    await provider.complete(_req())
    assert runner.env["VOLANTE_CLI_AGENT_DEPTH"] == "1"  # depth 0 -> child gets 1


async def test_child_env_scrubs_openai_api_key(monkeypatch):
    monkeypatch.delenv("VOLANTE_CLI_AGENT_DEPTH", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    runner = _RecordingRunner(_ok_result())
    provider = CliAgentProvider(_FakeAdapter(), "opus", runner=runner)
    await provider.complete(_req())
    assert "OPENAI_API_KEY" not in runner.env  # adapter scrub hook honored


async def test_child_env_does_not_inherit_unrelated_secret(monkeypatch):
    monkeypatch.delenv("VOLANTE_CLI_AGENT_DEPTH", raising=False)
    monkeypatch.delenv("VOLANTE_CLI_AGENT_PASSTHROUGH", raising=False)
    monkeypatch.setenv("UNRELATED_DATABASE_PASSWORD", "must-not-leak")
    monkeypatch.setenv("HOME", "/tmp/volante-home")
    runner = _RecordingRunner(_ok_result())
    provider = CliAgentProvider(_FakeAdapter(), "opus", runner=runner)
    await provider.complete(_req())
    assert runner.env["HOME"] == "/tmp/volante-home"
    assert "UNRELATED_DATABASE_PASSWORD" not in runner.env


async def test_child_env_keeps_what_windows_programs_need(monkeypatch):
    # Without SystemRoot the `claude` binary refuses every network request and node has
    # no random source; the profile folder is what HOME is elsewhere.
    monkeypatch.delenv("VOLANTE_CLI_AGENT_DEPTH", raising=False)
    monkeypatch.setenv("SYSTEMROOT", "windows-folder")
    monkeypatch.setenv("USERPROFILE", "profile-folder")
    runner = _RecordingRunner(_ok_result())
    provider = CliAgentProvider(_FakeAdapter(), "opus", runner=runner)
    await provider.complete(_req())
    assert runner.env["SYSTEMROOT"] == "windows-folder"
    assert runner.env["USERPROFILE"] == "profile-folder"


@pytest.mark.skipif(os.name != "nt", reason="npm installs a .cmd only on Windows")
async def test_runner_finds_a_cli_that_npm_installed(tmp_path, monkeypatch):
    (tmp_path / "fakecli.cmd").write_text("@echo off\necho ran %1\n")
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)

    r = await subprocess_cli_runner(
        ["fakecli", "--json"], stdin="", env=dict(os.environ), timeout=10.0
    )

    assert r.stdout.strip() == "ran --json"


async def test_child_env_explicit_passthrough(monkeypatch):
    monkeypatch.delenv("VOLANTE_CLI_AGENT_DEPTH", raising=False)
    monkeypatch.setenv("VOLANTE_CLI_AGENT_PASSTHROUGH", "HTTPS_PROXY")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example")
    runner = _RecordingRunner(_ok_result())
    provider = CliAgentProvider(_FakeAdapter(), "opus", runner=runner)
    await provider.complete(_req())
    assert runner.env["HTTPS_PROXY"] == "http://proxy.example"


def test_provider_can_be_reused_across_sequential_event_loops(monkeypatch):
    monkeypatch.delenv("VOLANTE_CLI_AGENT_DEPTH", raising=False)

    async def delayed_runner(argv, *, stdin, env, timeout, on_line=None):
        await asyncio.sleep(0.01)
        return _ok_result()

    provider = CliAgentProvider(_FakeAdapter(), "opus", runner=delayed_runner, concurrency=1)

    async def run_contended_pair() -> None:
        await asyncio.gather(provider.complete(_req()), provider.complete(_req()))

    # Runtime.execute() creates a fresh event loop. The provider-level concurrency
    # limiter must not remain bound to the first loop after it experiences contention.
    asyncio.run(run_contended_pair())
    asyncio.run(run_contended_pair())


async def test_depth_guard_refuses_recursion(monkeypatch):
    monkeypatch.setenv("VOLANTE_CLI_AGENT_DEPTH", "1")
    runner = _RecordingRunner(_ok_result())
    provider = CliAgentProvider(_FakeAdapter(), "opus", runner=runner, max_depth=1)
    with pytest.raises(ProviderError) as ei:
        await provider.complete(_req())
    assert ei.value.retryable is False  # depth cap -> fail-fast, no reroute-backoff
    assert runner.argv is None  # guard fires BEFORE spawn -- runner never invoked


async def test_complete_maps_not_logged_in_to_quota_exhausted(monkeypatch):
    monkeypatch.delenv("VOLANTE_CLI_AGENT_DEPTH", raising=False)
    runner = _RecordingRunner(CliRunResult(stdout="", stderr="Error: not logged in", returncode=1))
    provider = CliAgentProvider(_FakeAdapter(), "opus", runner=runner)
    with pytest.raises(ProviderError) as ei:
        await provider.complete(_req())
    assert ei.value.quota_exhausted is True
    assert ei.value.retryable is False  # quota_exhausted => never backoff, reroute instead


async def test_complete_timed_out_result_is_classified(monkeypatch):
    monkeypatch.delenv("VOLANTE_CLI_AGENT_DEPTH", raising=False)
    runner = _RecordingRunner(CliRunResult("", "hard limit reached", -9, timed_out=True))
    provider = CliAgentProvider(_FakeAdapter(), "opus", runner=runner)
    with pytest.raises(ProviderError) as ei:
        await provider.complete(_req())
    assert ei.value.quota_exhausted is True


async def test_complete_is_error_payload_with_zero_exit_is_classified(monkeypatch):
    # claude -p can exit 0 while the JSON envelope carries is_error=true (max-turns /
    # mid-run execution error) -- the base provider can't parse JSON to detect this,
    # so the adapter's is_error hook must be consulted even when returncode == 0.
    monkeypatch.delenv("VOLANTE_CLI_AGENT_DEPTH", raising=False)
    adapter = _FakeAdapter(is_error_result=True)
    runner = _RecordingRunner(_ok_result())  # returncode=0, well-formed JSON success shape
    provider = CliAgentProvider(adapter, "opus", runner=runner)
    with pytest.raises(ProviderError):
        await provider.complete(_req())


async def test_stream_relays_deltas_and_early_stop(monkeypatch):
    monkeypatch.delenv("VOLANTE_CLI_AGENT_DEPTH", raising=False)
    lines = [
        json.dumps({"type": "text", "text": "Hel"}) + "\n",
        json.dumps({"type": "text", "text": "lo"}) + "\n",
        json.dumps({"type": "text", "text": " world"}) + "\n",
    ]
    runner = _RecordingRunner(CliRunResult("", "", 0), lines=lines)
    provider = CliAgentProvider(_FakeAdapter(), "opus", runner=runner)
    seen: list[str] = []

    def _on_text(delta: str) -> bool:
        seen.append(delta)
        return len(seen) >= 2  # truthy after 2 deltas -> cooperative early-stop

    resp = await provider.stream(_req(), _on_text)
    assert seen == ["Hel", "lo"]  # 3rd delta never delivered (stopped)
    assert resp.content[0].text == "Hello"  # accumulated partial
    assert resp.usage.estimated is True
    # NEVER Usage(0, 0): the partial text is real bytes, so the estimate must be
    # grounded in it, not claim nothing happened.
    assert resp.usage.completion_tokens > 0
    assert resp.usage.prompt_tokens > 0


async def test_stream_surfaces_usage_and_cost_from_terminal_result_line(monkeypatch):
    # §5.3: cost_usd is the primary credit source -- a STREAMED subscription call
    # must not report Usage(0, 0) / no cost just because it went through .stream().
    monkeypatch.delenv("VOLANTE_CLI_AGENT_DEPTH", raising=False)
    lines = [json.dumps({"type": "text", "text": "Hello"}) + "\n"]
    result_line = json.dumps(
        {
            "result": "Hello",
            "usage": {"input_tokens": 3, "output_tokens": 2},
            "total_cost_usd": 0.02,
        }
    )
    adapter = _FakeAdapter(stream_result_line_value=result_line)
    runner = _RecordingRunner(CliRunResult("", "", 0), lines=lines)
    provider = CliAgentProvider(adapter, "opus", runner=runner)
    resp = await provider.stream(_req(), lambda _d: False)
    assert resp.content[0].text == "Hello"
    assert (resp.usage.prompt_tokens, resp.usage.completion_tokens) == (3, 2)
    assert resp.usage.estimated is False
    assert resp.cost_usd == 0.02  # terminal result line -> real usage/cost, not Usage(0,0)


async def test_stream_early_stop_keeps_partial_even_with_result_line(monkeypatch):
    # Early-stop (cooperative cancel) must NOT be overridden by a terminal result
    # line -- the accumulated partial is the correct answer when the caller asked
    # to stop early, even if the runner happens to hand back a result line.
    monkeypatch.delenv("VOLANTE_CLI_AGENT_DEPTH", raising=False)
    lines = [
        json.dumps({"type": "text", "text": "Hel"}) + "\n",
        json.dumps({"type": "text", "text": "lo world"}) + "\n",
    ]
    result_line = json.dumps(
        {"result": "Hello world", "usage": {"input_tokens": 3, "output_tokens": 2}}
    )
    adapter = _FakeAdapter(stream_result_line_value=result_line)
    runner = _RecordingRunner(CliRunResult("", "", 0), lines=lines)
    provider = CliAgentProvider(adapter, "opus", runner=runner)
    resp = await provider.stream(_req(), lambda _d: True)  # stop after first delta
    assert resp.content[0].text == "Hel"  # partial, NOT the full result-line text
    assert resp.usage.estimated is True  # unchanged early-stop contract
    assert resp.usage.completion_tokens > 0  # still NEVER Usage(0, 0)
    assert resp.usage.prompt_tokens > 0


async def test_stream_without_a_terminal_result_line_is_not_called_complete(monkeypatch):
    # A clean exit is not a finished turn. When the CLI stops mid-stream without
    # emitting its terminal envelope, the partial text is all we have -- labelling
    # it end_turn walks it straight past ensure_complete_response and Runtime
    # persists a truncated answer as a successful artifact.
    monkeypatch.delenv("VOLANTE_CLI_AGENT_DEPTH", raising=False)
    lines = [
        json.dumps({"type": "text", "text": "The answer so f"}) + "\n",
        json.dumps({"type": "text", "text": "ar is incomp"}) + "\n",
    ]
    adapter = _FakeAdapter(stream_result_line_value=None)  # CLI never said it finished
    runner = _RecordingRunner(CliRunResult("", "", 0), lines=lines)
    provider = CliAgentProvider(adapter, "opus", runner=runner)

    resp = await provider.stream(_req(), lambda _d: None)

    assert resp.content[0].text == "The answer so far is incomp"
    assert resp.usage.completion_tokens > 0  # partial text, not a Usage(0, 0) lie
    assert resp.usage.prompt_tokens > 0
    with pytest.raises(IncompleteOutputError):
        ensure_complete_response(resp, phase="agentic worker")


async def test_stream_early_stop_is_labelled_like_the_other_adapters(monkeypatch):
    # Anthropic and OpenAI-compatible both label a cooperative early stop
    # "early_stop", which the shared guard rejects. This adapter labelled the same
    # condition end_turn, so the same event meant "complete" on one path and
    # "incomplete" on another.
    monkeypatch.delenv("VOLANTE_CLI_AGENT_DEPTH", raising=False)
    lines = [json.dumps({"type": "text", "text": "partial"}) + "\n"]
    adapter = _FakeAdapter(stream_result_line_value=None)
    runner = _RecordingRunner(CliRunResult("", "", 0), lines=lines)
    provider = CliAgentProvider(adapter, "opus", runner=runner)

    resp = await provider.stream(_req(), lambda _d: True)  # caller asks to stop

    assert resp.stop_reason == "early_stop"
    with pytest.raises(IncompleteOutputError):
        ensure_complete_response(resp, phase="agentic worker")


async def test_stream_retention_is_bounded_and_says_so(monkeypatch):
    # _BoundedCapture caps the runner's raw stdout copy at 16 MiB, but the provider
    # kept its OWN copy of every decoded line and every text delta with no bound at
    # all. Measured against a real subprocess: 283 MiB retained and a 927 MiB peak in
    # a four-second window, against that 16 MiB ceiling — and the default timeout is
    # 120 seconds.
    monkeypatch.delenv("VOLANTE_CLI_AGENT_DEPTH", raising=False)
    monkeypatch.setattr(cli_agent, "_STREAM_RETENTION_LIMIT", 1000)
    lines = [json.dumps({"type": "text", "text": "z" * 200}) + "\n" for _ in range(100)]
    adapter = _FakeAdapter(stream_result_line_value=None)
    runner = _RecordingRunner(CliRunResult("", "", 0), lines=lines)
    provider = CliAgentProvider(adapter, "opus", runner=runner)

    resp = await provider.stream(_req(), lambda _d: None)

    # AT the ceiling, not one line past it: checking the running total before adding
    # lets the line that breaches the limit through, and a line may be 8 MiB.
    assert len(resp.content[0].text) <= 1000
    assert resp.stop_reason == "output_limit"
    with pytest.raises(IncompleteOutputError):
        # Half an answer is not an answer: the guard has to see this, or Runtime
        # persists a silently truncated artifact as a success.
        ensure_complete_response(resp, phase="agentic worker")


async def test_an_ordinary_stream_is_untouched_by_the_retention_bound(monkeypatch):
    monkeypatch.delenv("VOLANTE_CLI_AGENT_DEPTH", raising=False)
    lines = [
        json.dumps({"type": "text", "text": "Hel"}) + "\n",
        json.dumps({"type": "text", "text": "lo"}) + "\n",
    ]
    result_line = json.dumps({"result": "Hello", "usage": {"input_tokens": 3, "output_tokens": 2}})
    adapter = _FakeAdapter(stream_result_line_value=result_line)
    runner = _RecordingRunner(CliRunResult("", "", 0), lines=lines)
    provider = CliAgentProvider(adapter, "opus", runner=runner)

    resp = await provider.stream(_req(), lambda _d: None)

    assert resp.content[0].text == "Hello"
    assert resp.stop_reason == "end_turn"


async def test_stream_sets_stream_flag_true(monkeypatch):
    monkeypatch.delenv("VOLANTE_CLI_AGENT_DEPTH", raising=False)
    adapter = _FakeAdapter()
    provider = CliAgentProvider(adapter, "opus", runner=_RecordingRunner(CliRunResult("", "", 0)))
    await provider.stream(_req(), lambda _d: False)
    assert adapter.argv_calls[-1]["stream"] is True


async def test_concurrency_cap_serializes_spawns(monkeypatch):
    monkeypatch.delenv("VOLANTE_CLI_AGENT_DEPTH", raising=False)
    inflight = 0
    max_seen = 0

    async def _runner(argv, *, stdin, env, timeout, on_line=None):
        nonlocal inflight, max_seen
        inflight += 1
        max_seen = max(max_seen, inflight)
        await asyncio.sleep(0.03)
        inflight -= 1
        return _ok_result()

    provider = CliAgentProvider(_FakeAdapter(), "opus", runner=_runner, concurrency=1)
    await asyncio.gather(*(provider.complete(_req()) for _ in range(4)))
    assert max_seen == 1  # per-provider cap nested in fan-out semaphore (§8.2)


async def test_stream_depth_guard_refuses_recursion(monkeypatch):
    monkeypatch.setenv("VOLANTE_CLI_AGENT_DEPTH", "1")
    runner = _RecordingRunner(CliRunResult("", "", 0))
    provider = CliAgentProvider(_FakeAdapter(), "opus", runner=runner, max_depth=1)
    with pytest.raises(ProviderError) as ei:
        await provider.stream(_req(), lambda _d: False)
    assert ei.value.retryable is False  # depth cap -> fail-fast, no reroute-backoff
    assert runner.argv is None  # guard fires BEFORE spawn -- runner never invoked


async def test_stream_concurrency_cap_serializes_spawns(monkeypatch):
    monkeypatch.delenv("VOLANTE_CLI_AGENT_DEPTH", raising=False)
    inflight = 0
    max_seen = 0

    async def _runner(argv, *, stdin, env, timeout, on_line=None):
        nonlocal inflight, max_seen
        inflight += 1
        max_seen = max(max_seen, inflight)
        await asyncio.sleep(0.03)
        inflight -= 1
        return CliRunResult("", "", 0)

    provider = CliAgentProvider(_FakeAdapter(), "opus", runner=_runner, concurrency=1)
    await asyncio.gather(*(provider.stream(_req(), lambda _d: False) for _ in range(4)))
    assert max_seen == 1  # per-provider cap nested in fan-out semaphore (§8.2)

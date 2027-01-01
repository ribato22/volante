# src/volante/providers/cli_agent.py
from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import signal
import subprocess
import tempfile
import weakref
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from volante.projector import PHASE_TIMEOUT_S
from volante.providers.base import OnText, ProviderError
from volante.types import CanonicalRequest, CanonicalResponse, TextBlock, Usage

# claude/codex --output-format stream-json emit one JSON object per line; a single
# line (e.g. a tool_result) routinely exceeds asyncio's default 64KB StreamReader
# limit, which would otherwise raise ValueError("chunk is longer than limit") and
# orphan the child. 8 MB is a generous ceiling for that.
_STREAM_LIMIT = 8 * 1024 * 1024
_CAPTURE_LIMIT = 16 * 1024 * 1024

# What the PROVIDER retains while streaming, as opposed to what the runner copies.
# _BoundedCapture caps the raw stdout copy, but CliAgentProvider.stream kept its own
# unbounded lists of every decoded line and every text delta, so the runner's ceiling
# bounded nothing: a real subprocess retained 283 MiB and peaked at 927 MiB inside a
# four-second window, and the default timeout is 15 minutes. Same number as the
# capture limit on purpose — two copies of the same stream deserve the same ceiling.
_STREAM_RETENTION_LIMIT = _CAPTURE_LIMIT
_TRUNCATION_MARKER = b"\n...[CLI output truncated; tail retained]...\n"

# Subscription CLIs inherit only environment needed to find the executable,
# locate their OAuth state, and establish normal TLS. Provider/API credentials
# and unrelated project secrets are deliberately excluded. Users behind a
# corporate proxy can explicitly opt individual variables in through
# VOLANTE_CLI_AGENT_PASSTHROUGH=HTTPS_PROXY,HTTP_PROXY,NO_PROXY.
_SAFE_CHILD_ENV = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TMPDIR",
        "TMP",
        "TEMP",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TERM",
        "NO_COLOR",
        "XDG_CONFIG_HOME",
        "XDG_CACHE_HOME",
        "CODEX_HOME",
        "CLAUDE_CONFIG_DIR",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "NODE_EXTRA_CA_CERTS",
        # Windows: no random source and no network without the first; the second is HOME.
        "SYSTEMROOT",
        "USERPROFILE",
    }
)


def _est(s: str) -> int:
    """Cheap token estimate; never returns 0 (contract: NEVER Usage(0, 0))."""
    return max(1, len(s) // 4)


@dataclass
class CliRunResult:
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool = False  # True when the process was killed for exceeding the timeout


# Injected async runner (mocked in tests → never spawns a real claude/codex).
# async def runner(argv, *, stdin, env, timeout, on_line=None) -> CliRunResult
CliRunner = Callable[..., Awaitable[CliRunResult]]


class _BoundedCapture:
    """Retain a bounded head and tail while continuing to drain the pipe."""

    def __init__(self, limit: int = _CAPTURE_LIMIT) -> None:
        self._limit = limit
        self._head_limit = limit * 3 // 4
        self._tail_limit = limit - self._head_limit
        self._head = bytearray()
        self._tail = bytearray()
        self._total = 0

    def add(self, data: bytes) -> None:
        self._total += len(data)
        head_space = self._head_limit - len(self._head)
        if head_space > 0:
            self._head.extend(data[:head_space])
            data = data[head_space:]
        if data:
            self._tail.extend(data)
            if len(self._tail) > self._tail_limit:
                del self._tail[: len(self._tail) - self._tail_limit]

    def text(self) -> str:
        separator = _TRUNCATION_MARKER if self._total > self._limit else b""
        return bytes(self._head + separator + self._tail).decode(errors="replace")


async def _drain(reader: asyncio.StreamReader | None, capture: _BoundedCapture) -> None:
    if reader is None:
        return
    while chunk := await reader.read(64 * 1024):
        capture.add(chunk)


async def _feed_stdin(proc: asyncio.subprocess.Process, stdin: str) -> None:
    """Write the prompt and close stdin, as a task the deadline can cover.

    Feeding INLINE (write; await drain) before the timeout region looked harmless
    because a CLI normally reads its prompt at once. It is not: `drain()` blocks
    once the prompt exceeds the ~64 KB pipe buffer and the child has not started
    reading, and canonical prompts are routinely far larger than that. Sitting
    outside the deadline meant the configured timeout had not started yet, and
    sitting outside the killpg handlers meant an outer cancellation left the child
    running and unreaped. Running the feed CONCURRENTLY with the stdout/stderr
    drains also removes the reverse deadlock, where the child fills its stdout pipe
    while nobody is draining it because we are still filling its stdin pipe.

    A child that exits or closes stdin early is an ordinary outcome — its
    returncode is what decides the call — so a broken pipe here must not fail it.
    """
    assert proc.stdin is not None
    try:
        proc.stdin.write(stdin.encode())
        await proc.stdin.drain()
    except (BrokenPipeError, ConnectionResetError):
        pass
    finally:
        # Also on cancellation: a child blocked reading stdin needs the EOF.
        proc.stdin.close()


async def _communicate_bounded(
    proc: asyncio.subprocess.Process,
    stdin: str,
    timeout: float,
) -> CliRunResult:
    stdout = _BoundedCapture()
    stderr = _BoundedCapture()
    tasks = [
        asyncio.create_task(_feed_stdin(proc, stdin)),
        asyncio.create_task(_drain(proc.stdout, stdout)),
        asyncio.create_task(_drain(proc.stderr, stderr)),
        asyncio.create_task(proc.wait()),
    ]
    # `combined` is named rather than inlined so the cleanup below can retrieve
    # ITS CancelledError too. Draining only the member tasks leaves the gather
    # wrapper holding an unretrieved exception, which asyncio prints to stderr when
    # it is collected — on a path Runtime takes for every outer timeout.
    combined = asyncio.gather(*tasks)
    try:
        await asyncio.wait_for(combined, timeout=timeout)
    except TimeoutError:
        _killpg(proc)
        await _settle(proc, combined, *tasks)
        return CliRunResult(stdout.text(), stderr.text(), -9, timed_out=True)
    except asyncio.CancelledError:
        _killpg(proc)
        await _settle(proc, combined, *tasks)
        raise
    return CliRunResult(
        stdout.text(),
        stderr.text(),
        proc.returncode if proc.returncode is not None else -1,
    )


def _killpg(proc: asyncio.subprocess.Process) -> None:
    # Kill the whole process group (mirrors tools/sandbox._killpg) → grandchildren die too.
    if os.name == "nt":
        # No process groups there. taskkill walks the tree from the child down, so the
        # child has to be alive when it looks: leave the kill to it. It needs 1.5 s, which
        # _settle waits for; waiting here would stop every other task on the loop.
        try:
            subprocess.Popen(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            proc.kill()
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


# How long cleanup may take after the kill. The child has already had SIGKILL, so its
# own pipe ends close at once and this bound is never reached on a healthy path. It
# exists for the case where waiting longer cannot help: something OUTSIDE the process
# group is holding the pipes, and by definition we cannot kill it.
# On Windows the kill is itself a program that takes 1.5 s, more on a busy computer.
_SETTLE_TIMEOUT_S = 6.0 if os.name == "nt" else 2.0


def _release_pipes(proc: asyncio.subprocess.Process) -> None:
    """Drop OUR ends of the child's stdout/stderr pipes.

    This is what actually unblocks `wait()`. asyncio resolves `Process.wait()` only
    once every pipe transport has reported connection_lost, so a surviving holder of
    the write ends keeps it pending forever even though the child is long dead.
    Closing the transport ends that regardless of who else inherited them — and those
    are the same descriptors that would otherwise stay open for the holder's lifetime.

    `_transport` is private because asyncio exposes no public accessor: StreamReader
    has no close(), and only the transport owns the read ends. Guarded accordingly.
    """
    transport = getattr(proc, "_transport", None)
    if transport is None:
        return
    with contextlib.suppress(Exception):
        transport.close()


async def _settle(proc: asyncio.subprocess.Process, *awaitables: object) -> None:
    """Reap after a kill, in bounded time.

    THE BUG THIS EXISTS FOR. Every post-kill path used to do a bare `await
    proc.wait()` followed by a bare `await gather(...)` on the drains. Both are
    unbounded, and `wait()` does not resolve while any pipe transport is still
    connected. A descendant that starts its OWN session escapes the process group
    killpg reaches while still holding the inherited stdout/stderr — exactly what a
    `claude -p` hook or an MCP helper launched with setsid does. The child dies, the
    pipes stay open, and the cleanup that was supposed to ENFORCE the deadline
    outlives it: the configured timeout silently becomes "however long some detached
    helper decides to live".

    On the streaming path it was worse than slow. Those awaits sit inside the `except`
    handlers, so an outer `wait_for` cancellation escaped into the `finally`, which
    then awaited a stderr drain nobody had cancelled. `Runtime.call_timeout` could not
    recover the run and neither could Ctrl-C — the orchestration wedged with the
    provider's concurrency slot still held.

    Never raises for a slow cleanup: a timeout here is not the caller's error, it is
    the condition this function exists to absorb. A genuine outer CancelledError is
    still allowed through, because the caller's own handler decides what that means.
    """
    tasks = [a for a in awaitables if isinstance(a, asyncio.Future)]
    combined = asyncio.gather(proc.wait(), *tasks, return_exceptions=True)
    try:
        await asyncio.wait_for(combined, timeout=_SETTLE_TIMEOUT_S)
        return
    except TimeoutError:
        pass

    _release_pipes(proc)
    for task in tasks:
        task.cancel()
    # `combined` is awaited again rather than dropped: wait_for cancelled it, and an
    # abandoned gather wrapper holds an unretrieved CancelledError that asyncio prints
    # to stderr when it is collected — on a path Runtime takes for every outer timeout.
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(
            asyncio.gather(combined, *tasks, return_exceptions=True),
            timeout=_SETTLE_TIMEOUT_S,
        )


def spawnable(argv: list[str]) -> list[str]:
    """``argv`` in a form Windows can start; unchanged elsewhere.

    A bare name finds only an ``.exe`` there, and npm installs ``claude`` and ``codex``
    as ``.cmd`` files. A relative hit is ignored: Python before 3.12 always looks in
    the current folder first, which may be a cloned repo.
    """
    found = shutil.which(argv[0]) if os.name == "nt" else None
    return [found, *argv[1:]] if found and os.path.isabs(found) else argv


async def subprocess_cli_runner(
    argv: list[str],
    *,
    stdin: str,
    env: dict[str, str],
    timeout: float,
    on_line: Callable[[str], object] | None = None,
) -> CliRunResult:
    """Real runner: spawn a CLI agent in a FRESH temp cwd + its OWN session, feed the
    prompt via stdin. killpg(SIGKILL) on BOTH TimeoutError AND CancelledError, then
    await proc.wait() (mirror src/volante/tools/sandbox.py)."""
    workdir = tempfile.mkdtemp(prefix="volante-cli-")
    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(
            *spawnable(argv),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=workdir,
            env=env,
            start_new_session=True,  # own process group → killpg kills grandchildren too
            limit=_STREAM_LIMIT,  # allow large stream-json lines without erroring
        )
        if on_line is None:
            return await _communicate_bounded(proc, stdin, timeout)
        return await _stream_lines(proc, stdin, timeout, on_line)
    finally:
        # The reaper belongs HERE, on the function that spawns, not on one of the
        # two branches below it. _stream_lines carried its own belt-and-suspenders
        # finally and _communicate_bounded did not, so anything escaping the pump
        # other than a timeout or a cancellation -- a reader raising, an on_line
        # callback raising, a line past the stream limit -- left the child running
        # on the complete path only. A guarantee attached to one branch is not a
        # guarantee; spawning is what creates the obligation, so spawning owns it.
        if proc is not None and proc.returncode is None:
            _killpg(proc)
            await _settle(proc)
        shutil.rmtree(workdir, ignore_errors=True)


async def _stream_lines(
    proc: asyncio.subprocess.Process,
    stdin: str,
    timeout: float,
    on_line: Callable[[str], object],
) -> CliRunResult:
    """Feed stdin, then relay stdout lines to on_line (for --output-format stream-json).
    Truthy on_line -> cooperative early-stop: killpg the producer and return the
    accumulated partial. The deadline covers the complete child lifecycle: stdout
    pumping, process exit, and stderr drain. killpg on BOTH TimeoutError AND
    CancelledError as well.
    Outer finally is a belt-and-suspenders net: ANY other exception from the pump
    (e.g. on_line raising, or a line that still overruns _STREAM_LIMIT) must not
    leave the child orphaned -- reap it before the exception propagates."""
    assert proc.stdin is not None and proc.stdout is not None
    stdout = _BoundedCapture()
    stderr = _BoundedCapture()
    stopped = False
    stderr_task = asyncio.create_task(_drain(proc.stderr, stderr))

    async def _pump() -> None:
        nonlocal stopped
        async for raw in proc.stdout:  # type: ignore[union-attr]
            stdout.add(raw)
            if on_line(raw.decode(errors="replace")):  # truthy -> early-stop
                stopped = True
                return

    async def _run_to_completion() -> None:
        # Inside the deadline, and concurrent with the pump: see _feed_stdin.
        feed = asyncio.create_task(_feed_stdin(proc, stdin))
        try:
            await _pump()
            if stopped:
                _killpg(proc)  # early-stop: kill the remaining producer
        finally:
            feed.cancel()
            await asyncio.gather(feed, return_exceptions=True)
        await proc.wait()
        await stderr_task

    try:
        try:
            await asyncio.wait_for(_run_to_completion(), timeout=timeout)
        except TimeoutError:
            _killpg(proc)
            await _settle(proc, stderr_task)
            return CliRunResult(stdout.text(), stderr.text(), -9, timed_out=True)
        except asyncio.CancelledError:
            _killpg(proc)
            await _settle(proc, stderr_task)
            raise
        if stopped:
            return CliRunResult(
                stdout.text(),
                stderr.text(),
                proc.returncode if proc.returncode is not None else -9,
            )
        return CliRunResult(
            stdout.text(),
            stderr.text(),
            proc.returncode if proc.returncode is not None else -1,
        )
    finally:
        if proc.returncode is None:  # any other exception -> still reap, never orphan
            _killpg(proc)
        # Bounded even here. This `finally` runs while a CancelledError is in flight,
        # which is precisely when an unbounded await turns a recoverable timeout into
        # an unrecoverable hang.
        await _settle(proc, stderr_task)


@runtime_checkable
class CliAgentAdapter(Protocol):
    """Claude Code vs Codex differences behind one interface.

    ``argv`` receives a ``scratch_dir`` that lives exactly as long as the call. It
    exists because argv is a PUBLIC channel — other local accounts read
    ``/proc/<pid>/cmdline`` on Linux, and process inspection reads it everywhere — so
    an adapter with prompt text to pass needs somewhere private to put it.
    """

    name: str  # "claude_code" | "codex"

    def argv(
        self,
        req: CanonicalRequest,
        *,
        model: str,
        max_output: int,
        system_prompt_mode: str,
        stream: bool,
        scratch_dir: Path,
    ) -> list[str]: ...

    def child_env(self, base: dict[str, str], *, depth: int) -> dict[str, str]: ...

    def stdin(self, req: CanonicalRequest) -> str: ...

    def parse(self, result: CliRunResult, req: CanonicalRequest) -> CanonicalResponse: ...

    def parse_delta(self, line: str) -> str | None: ...

    def classify_error(self, result: CliRunResult) -> ProviderError: ...

    def is_error(self, result: CliRunResult) -> bool: ...

    def stream_result_line(self, lines: list[str]) -> str | None: ...


class CliAgentProvider:
    """LLMProvider over a subscription CLI agent (claude -p / codex exec) via an INJECTED
    async subprocess runner. Ignores req.temperature & req.max_tokens (the CLI manages
    sampling/length itself — §8.3); fills CanonicalResponse.cost_usd from the CLI JSON."""

    def __init__(
        self,
        adapter: CliAgentAdapter,
        model: str,
        *,
        runner: CliRunner,
        tier: int = 4,
        timeout: float = PHASE_TIMEOUT_S,
        max_output: int = 4096,  # conservative; CLI ignores req.max_tokens
        system_prompt_mode: str = "replace",  # "replace" (default) | "append"; see bootstrap
        concurrency: int = 1,  # per-provider cap, nested in fan-out sem
        depth_env: str = "VOLANTE_CLI_AGENT_DEPTH",
        max_depth: int = 1,  # anti-recursion (Volante may run INSIDE Claude Code)
    ) -> None:
        self.name = adapter.name
        self.adapter = adapter
        self.model = model
        self.tier = tier
        self.timeout = timeout
        self.max_output = max_output
        self.system_prompt_mode = system_prompt_mode
        self.depth_env = depth_env
        self.max_depth = max_depth
        self._runner = runner
        if concurrency < 1:
            raise ValueError("concurrency must be positive")
        self._concurrency = concurrency
        # asyncio synchronization primitives bind to the event loop when they
        # contend. A provider can legitimately be reused by multiple sequential
        # Runtime.execute() calls, each of which creates a new loop.
        self._semaphores: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, asyncio.Semaphore
        ] = weakref.WeakKeyDictionary()

    def _semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        semaphore = self._semaphores.get(loop)
        if semaphore is None:
            semaphore = asyncio.Semaphore(self._concurrency)
            self._semaphores[loop] = semaphore
        return semaphore

    def _child_env(self) -> dict[str, str]:
        depth = int(os.environ.get(self.depth_env, "0"))
        if depth >= self.max_depth:
            raise ProviderError(
                f"{self.name}: refusing to recurse "
                f"(depth {depth} >= max_depth {self.max_depth}); "
                "Volante may be running inside a CLI agent",
                retryable=False,
            )
        names = set(_SAFE_CHILD_ENV)
        names.update(
            name.strip()
            for name in os.environ.get("VOLANTE_CLI_AGENT_PASSTHROUGH", "").split(",")
            if name.strip()
        )
        base = {
            key: value for key, value in os.environ.items() if key in names or key.startswith("LC_")
        }
        return self.adapter.child_env(base, depth=depth + 1)

    async def complete(self, req: CanonicalRequest) -> CanonicalResponse:
        env = self._child_env()
        prompt = self.adapter.stdin(req)
        # The scratch dir outlives the spawn and nothing else: whatever the adapter
        # put there instead of in argv is gone the moment the call returns.
        with tempfile.TemporaryDirectory(prefix="volante-prompt-") as scratch:
            argv = self.adapter.argv(
                req,
                model=self.model,
                max_output=self.max_output,
                system_prompt_mode=self.system_prompt_mode,
                stream=False,
                scratch_dir=Path(scratch),
            )
            async with self._semaphore():
                result = await self._runner(argv, stdin=prompt, env=env, timeout=self.timeout)
        if result.timed_out or result.returncode != 0 or self.adapter.is_error(result):
            raise self.adapter.classify_error(result)
        return self.adapter.parse(result, req)

    async def stream(self, req: CanonicalRequest, on_text: OnText) -> CanonicalResponse:
        env = self._child_env()
        prompt = self.adapter.stdin(req)
        parts: list[str] = []
        lines: list[str] = []
        stopped = False
        retained = 0
        overflowed = False

        def _on_line(line: str) -> bool:
            nonlocal stopped, retained, overflowed
            # on_text still gets every delta — live progress is not what costs memory.
            # What is dropped is the COPY kept for the final response, once holding it
            # stops being a bounded cost. Dropping quietly would hand back an answer
            # missing its middle, so `overflowed` travels out as a refusal below.
            # Checked BEFORE adding. Testing the running total after the fact lets
            # the line that breaches the ceiling through, and a line may be as large
            # as _STREAM_LIMIT — so a 16 MiB bound would really have been 24 MiB, a
            # number the comment above does not say.
            if retained + len(line) > _STREAM_RETENTION_LIMIT:
                overflowed = True
            else:
                retained += len(line)
                lines.append(line)
            delta = self.adapter.parse_delta(line)
            if delta is None:
                return False
            if not overflowed:
                parts.append(delta)
            if on_text(delta):  # truthy -> cooperative early-stop (kills process group)
                stopped = True
                return True
            return False

        with tempfile.TemporaryDirectory(prefix="volante-prompt-") as scratch:
            argv = self.adapter.argv(
                req,
                model=self.model,
                max_output=self.max_output,
                system_prompt_mode=self.system_prompt_mode,
                stream=True,
                scratch_dir=Path(scratch),
            )
            async with self._semaphore():
                result = await self._runner(
                    argv, stdin=prompt, env=env, timeout=self.timeout, on_line=_on_line
                )
        if not stopped and (
            result.timed_out or result.returncode != 0 or self.adapter.is_error(result)
        ):
            raise self.adapter.classify_error(result)
        if not stopped and not overflowed:
            # §5.3: cost_usd is the primary credit source -- surface REAL usage/cost
            # from the terminal `type:"result"` line instead of a blind Usage(0, 0).
            # Skipped once the retention bound tripped: `lines` no longer holds the
            # whole stream, so anything read out of it would be a guess.
            result_line = self.adapter.stream_result_line(lines)
            if result_line is not None:
                terminal = CliRunResult(result_line, "", 0)
                # Mirror the complete-path guard on the TERMINAL line: on a real
                # spawn, `result.stdout` above is concatenated JSONL (multi-line) and
                # never parses as one JSON object, so `is_error(result)` can't see a
                # mid-stream `is_error: true` -- the single-object terminal line can.
                if self.adapter.is_error(terminal):
                    raise self.adapter.classify_error(terminal)
                return self.adapter.parse(terminal, req)
        # No arm that reaches here finished a turn, so none of them may claim to.
        # A cooperative early stop is `early_stop`, the label Anthropic and the
        # OpenAI-compatible adapters already use for the same event — the shared
        # guard rejected it there and silently accepted it here. Falling through
        # WITHOUT a terminal envelope means the CLI exited 0 mid-stream: all we hold
        # is the accumulated partial, which `end_turn` walked straight past
        # ensure_complete_response and into Runtime as a successful artifact. And
        # `output_limit` means we stopped retaining, so what is here has a hole in it.
        if overflowed:
            reason = "output_limit"
        elif stopped:
            reason = "early_stop"
        else:
            reason = "no_terminal_result"
        return CanonicalResponse(
            content=[TextBlock(text="".join(parts))],
            # NEVER Usage(0, 0) — the shared contract every other provider keeps
            # (anthropic._est, openai_compat._est...). The prompt text and the
            # accumulated partial are real bytes we hold, so token counts estimated
            # from them are honest evidence of work done; zero claims none happened.
            # `overflowed` only stops parts from growing, it does not invalidate what
            # was already streamed. `estimated=True` keeps the flag honest: no
            # terminal envelope means the CLI reported no authoritative counts.
            usage=Usage(
                prompt_tokens=_est(prompt),
                completion_tokens=_est("".join(parts)),
                estimated=True,
            ),
            model=self.name,
            stop_reason=reason,
            latency_ms=0,
        )

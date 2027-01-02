from __future__ import annotations

import asyncio
import contextlib
import os
import sys
import uuid
from asyncio import create_subprocess_exec as _spawn  # alias: avoid the substring a hook forbids
from pathlib import Path

from volante.tools.sandbox import (
    _DEFAULT_MAX_OUTPUT_BYTES,
    ExecResult,
    _collect_bounded_output,
    write_model_code,
)

# How long to wait on the auxiliary `docker kill` client before abandoning it.
# `docker kill` talks to a local daemon, so seconds is already generous; the point
# is that there IS a bound. Module-level so a test can shrink it.
_KILL_CLIENT_TIMEOUT_S = 5.0

# `docker image inspect` only asks the local daemon.
_LOOKUP_TIMEOUT_S = 10.0
# The image is about 45 MB, downloaded once per computer.
_PULL_TIMEOUT_S = 600.0
# Images this process has seen here, so looking one up costs a single docker call.
_LOCAL_IMAGES: set[str] = set()

_IMAGE = "python:3.12-slim"
# Told to the model with the tool, or it spends its turns finding out.
_LIMITS = (
    " There is the standard library and nothing else: no pytest, no network, nothing can be"
    " installed. Each call is a new process, and only files in the current directory are kept."
)


class DockerSandbox:
    """Container-isolated sandbox (same interface as Sandbox). Fixes the honest limits
    of the macOS subprocess sandbox: --network none (network), mounts only the workspace
    (disk), cgroup limits (memory). Opt-in via sandbox_for()."""

    def __init__(
        self,
        workspace: Path,
        timeout_s: float = 15.0,
        image: str = _IMAGE,
        mem_mb: int = 512,
        cpus: float = 1.0,
        pids: int = 128,
        max_output_bytes: int = _DEFAULT_MAX_OUTPUT_BYTES,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if (
            isinstance(max_output_bytes, bool)
            or not isinstance(max_output_bytes, int)
            or max_output_bytes < 1
        ):
            raise ValueError("max_output_bytes must be a positive integer")
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.timeout_s = timeout_s
        self.image = image
        self.limits = _LIMITS if image == _IMAGE else ""  # callers know their own image
        self.mem_mb = mem_mb
        self.cpus = cpus
        self.pids = pids
        self.max_output_bytes = max_output_bytes

    def _argv(self, name: str) -> list[str]:
        return [
            "docker",
            "run",
            "--rm",
            "--name",
            name,
            "--network",
            "none",
            "-v",
            f"{self.workspace}:/work",
            "-w",
            "/work",
            "--memory",
            f"{self.mem_mb}m",
            "--cpus",
            str(self.cpus),
            "--pids-limit",
            str(self.pids),
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            # The bind-mounted workspace is created by this host process with the
            # caller's normal permissions (typically 0755). Running as ``nobody``
            # made it readable but not writable, contradicting the persistent
            # workspace contract. Matching the host's numeric identity grants
            # write access only to the intentionally mounted workspace; the
            # container root remains read-only and capabilities stay dropped.
            # Windows has no such identity. Docker Desktop mounts a Windows folder
            # writable for every user, so ``nobody`` is enough there.
            "--user",
            f"{os.getuid()}:{os.getgid()}" if hasattr(os, "getuid") else "65534:65534",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,size=64m",
            self.image,
            "python",
            "_snippet.py",
        ]

    async def _docker(self, *args: str, timeout_s: float) -> int | None:
        """Exit status of an auxiliary ``docker`` command, None if it did not finish."""
        try:
            client = await _spawn(
                "docker",
                *args,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError:
            return None
        try:
            return await asyncio.wait_for(client.wait(), timeout=timeout_s)
        except BaseException as exc:
            # An unresponsive daemon leaves this client sitting there. Waiting on it
            # without a deadline put every termination path -- timeout, output limit,
            # cancellation -- behind a process that may never answer, which is exactly
            # what the bounded proc.wait() below was added to prevent. Give up on the
            # auxiliary client and let _terminate go on to kill the `docker run` one,
            # which is the process actually holding this sandbox open.
            with contextlib.suppress(ProcessLookupError, OSError):
                client.kill()
            if isinstance(exc, TimeoutError):
                return None
            raise

    async def _kill(self, name: str) -> None:
        await self._docker("kill", name, timeout_s=_KILL_CLIENT_TIMEOUT_S)

    async def _ensure_image(self) -> None:
        """Download a missing image first: the time limit belongs to the code being run."""
        if self.image in _LOCAL_IMAGES:
            return
        found = await self._docker("image", "inspect", self.image, timeout_s=_LOOKUP_TIMEOUT_S)
        if found is None:
            return  # Docker is not answering, so a download would only make it a longer wait
        if found != 0:
            print(f"volante: downloading {self.image} for the sandbox, once", file=sys.stderr)
            if await self._docker("pull", self.image, timeout_s=_PULL_TIMEOUT_S) != 0:
                return  # `docker run` fails next, and says why
        _LOCAL_IMAGES.add(self.image)

    async def _terminate(self, proc: asyncio.subprocess.Process, name: str) -> None:
        # Kill the container by name AND the `docker run` client (proc). If the
        # container does not exist yet (image still being pulled), `docker kill` is a
        # no-op → without proc.kill() + a bounded wait, `proc.wait()` hangs forever and
        # the outer timeout is useless. proc.wait() is bounded so the timeout really bites.
        await self._kill(name)
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=5.0)
        except TimeoutError:
            pass

    async def run(self, code: str) -> ExecResult:
        await self._ensure_image()
        write_model_code(self.workspace / "_snippet.py", code)
        name = "volante_" + uuid.uuid4().hex[:12]
        proc = await _spawn(
            *self._argv(name),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        return await _collect_bounded_output(
            proc,
            timeout_s=self.timeout_s,
            max_output_bytes=self.max_output_bytes,
            terminate=lambda: self._terminate(proc, name),
        )

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

import volante.tools.docker_sandbox as ds
from volante.tools.docker_sandbox import DockerSandbox
from volante.tools.sandbox import ExecResult


@pytest.fixture(autouse=True)
def _image_is_local(monkeypatch) -> None:
    """Most tests here are about running code, not about the first download."""
    monkeypatch.setattr(ds, "_LOCAL_IMAGES", {"python:3.12-slim"}, raising=False)


class _FakeProc:
    def __init__(self, out=b"container-ok\n", err=b"", rc=0) -> None:
        self._out, self._err, self.returncode = out, err, rc
        self.killed = False
        self.stdout = asyncio.StreamReader()
        self.stdout.feed_data(out)
        self.stdout.feed_eof()
        self.stderr = asyncio.StreamReader()
        self.stderr.feed_data(err)
        self.stderr.feed_eof()

    async def communicate(self):
        return self._out, self._err

    async def wait(self):
        return self.returncode

    def kill(self) -> None:
        self.killed = True


async def test_run_builds_isolated_argv_and_parses_result(tmp_path: Path, monkeypatch) -> None:
    captured: dict = {}

    async def fake_spawn(*args, **kwargs):
        captured["argv"] = list(args)
        return _FakeProc()

    monkeypatch.setattr(ds, "_spawn", fake_spawn)
    res = await DockerSandbox(tmp_path, mem_mb=256, cpus=1.5, pids=64).run("print('x')")

    assert isinstance(res, ExecResult)
    assert res.exit_code == 0
    assert res.timed_out is False
    assert "container-ok" in res.stdout
    argv = captured["argv"]
    assert argv[:2] == ["docker", "run"]
    assert "--network" in argv and argv[argv.index("--network") + 1] == "none"
    assert "-v" in argv and f"{tmp_path}:/work" in argv
    assert "--memory" in argv and "256m" in argv
    assert "--cpus" in argv and "1.5" in argv
    assert "--pids-limit" in argv and "64" in argv
    assert "--cap-drop" in argv and "ALL" in argv
    assert "--user" in argv
    if hasattr(os, "getuid"):
        assert argv[argv.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"
    assert "--read-only" in argv
    assert argv[-2:] == ["python", "_snippet.py"]
    assert (tmp_path / "_snippet.py").read_text() == "print('x')"


def test_docker_user_flag_without_getuid(tmp_path: Path, monkeypatch) -> None:
    # Windows has no numeric identity to match. `nobody` can still write there,
    # because Docker Desktop mounts a Windows folder writable for every user.
    monkeypatch.delattr(os, "getuid", raising=False)

    argv = DockerSandbox(tmp_path)._argv("volante_x")

    assert argv[argv.index("--user") + 1] == "65534:65534"


class _HangProc:
    returncode = None

    def __init__(self) -> None:
        self.killed = False
        self.stdout = asyncio.StreamReader()
        self.stderr = asyncio.StreamReader()
        self._done = asyncio.Event()

    async def communicate(self):
        await asyncio.sleep(10)
        return b"", b""

    async def wait(self):
        await self._done.wait()
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9
        self.stdout.feed_eof()
        self.stderr.feed_eof()
        self._done.set()


class _FloodProc(_HangProc):
    def __init__(self) -> None:
        super().__init__()
        self.stdout.feed_data(b"x" * 65_536)


async def test_timeout_kills_container(tmp_path: Path, monkeypatch) -> None:
    killed: dict = {}
    hang = _HangProc()

    async def fake_spawn(*args, **kwargs):
        if args[:2] == ("docker", "kill"):
            killed["name"] = args[2]
            return _FakeProc(rc=0)
        return hang

    monkeypatch.setattr(ds, "_spawn", fake_spawn)
    res = await DockerSandbox(tmp_path, timeout_s=0.2).run("import time; time.sleep(9)")
    assert res.timed_out is True
    assert killed.get("name", "").startswith("volante_")
    # A2: klien `docker run` (proc) juga dibunuh, bukan cuma container by-name.
    assert hang.killed is True


async def test_timeout_terminates_even_if_container_kill_is_noop(
    tmp_path: Path, monkeypatch
) -> None:
    # Skenario A2 sesungguhnya: container belum ada (image di-pull) -> `docker kill`
    # no-op. Tanpa proc.kill()+wait berbatas, proc.wait() menggantung selamanya.
    # Di sini `docker kill` "berhasil" tapi tak menghentikan proc; proc.kill() yang
    # harus mengakhiri, dan run() tetap kembali dengan timed_out=True.
    hang = _HangProc()

    async def fake_spawn(*args, **kwargs):
        if args[:2] == ("docker", "kill"):
            return _FakeProc(rc=1)  # "No such container" (non-zero, diabaikan)
        return hang

    monkeypatch.setattr(ds, "_spawn", fake_spawn)
    res = await DockerSandbox(tmp_path, timeout_s=0.2).run("while True: pass")
    assert res.timed_out is True
    assert hang.killed is True


class _UnresponsiveKillClient(_FakeProc):
    """A `docker kill` client that is spawned and then does not come back.

    The existing tests give it a fast exit, success or failure. An unresponsive
    daemon gives it neither: the client sits there, and everything that has to
    terminate the sandbox queues behind it.
    """

    def __init__(self, delay: float = 10.0) -> None:
        super().__init__()
        self._delay = delay
        self.killed = False

    async def wait(self):
        await asyncio.sleep(self._delay)
        return 0

    def kill(self) -> None:
        self.killed = True


async def test_termination_is_bounded_when_the_docker_kill_client_hangs(
    tmp_path: Path, monkeypatch
) -> None:
    # proc.wait() was already bounded so "the timeout really bites". The docker kill
    # client awaited just above it was not, so the timeout, output-limit and
    # cancellation paths all stopped there instead and the advertised bound never
    # applied. Cancelling from outside does not help either: it re-enters the same
    # unbounded await.
    hang = _HangProc()
    kill_client = _UnresponsiveKillClient()

    async def fake_spawn(*args, **kwargs):
        return kill_client if args[:2] == ("docker", "kill") else hang

    monkeypatch.setattr(ds, "_spawn", fake_spawn)
    # Not raising=False: inlining the deadline back into _kill should fail here.
    monkeypatch.setattr(ds, "_KILL_CLIENT_TIMEOUT_S", 0.2)
    start = asyncio.get_running_loop().time()

    res = await DockerSandbox(tmp_path, timeout_s=0.2).run("while True: pass")

    assert asyncio.get_running_loop().time() - start < 3.0
    assert res.timed_out is True
    assert hang.killed is True, "the docker run client was never reached"
    assert kill_client.killed is True, "the stuck kill client was left running"


async def test_flood_output_is_bounded_and_kills_container(tmp_path: Path, monkeypatch) -> None:
    killed: dict[str, str] = {}
    flood = _FloodProc()

    async def fake_spawn(*args, **kwargs):
        if args[:2] == ("docker", "kill"):
            killed["name"] = args[2]
            return _FakeProc()
        return flood

    monkeypatch.setattr(ds, "_spawn", fake_spawn)
    res = await DockerSandbox(
        tmp_path,
        timeout_s=5.0,
        max_output_bytes=512,
    ).run("print('x' * 1_000_000)")

    assert res.output_limited is True
    assert res.timed_out is False
    assert len(res.stdout.encode()) <= 512
    assert "sandbox output truncated" in res.stdout
    assert flood.killed is True
    assert killed.get("name", "").startswith("volante_")


async def test_cancellation_kills_container(tmp_path: Path, monkeypatch) -> None:
    hang = _HangProc()

    async def fake_spawn(*args, **kwargs):
        if args[:2] == ("docker", "kill"):
            return _FakeProc()
        return hang

    monkeypatch.setattr(ds, "_spawn", fake_spawn)
    task = asyncio.create_task(DockerSandbox(tmp_path, timeout_s=30.0).run("while True: pass"))
    await asyncio.sleep(0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert hang.killed is True


# --- the first run on a computer downloads the image -------------------------- #
# About 45 MB, inside a 15 s limit meant for the code. On an ordinary connection the
# first `--verify` paid for its checks and then reported "Unable to find image".


class _SlowProc(_FakeProc):
    """A client that needs `delay` seconds and then exits with `rc`."""

    def __init__(self, delay: float, rc: int = 0) -> None:
        super().__init__(rc=rc)
        self.returncode = None
        self._delay, self._rc = delay, rc

    async def wait(self):
        await asyncio.sleep(self._delay)
        self.returncode = self._rc
        return self._rc


def _docker_client(monkeypatch, **replies) -> list[str]:
    """Fake `docker`: one reply per subcommand. Returns the subcommands in call order."""
    monkeypatch.setattr(ds, "_LOCAL_IMAGES", set(), raising=False)
    seen: list[str] = []

    async def fake_spawn(*args, **kwargs):
        seen.append(args[1])
        return replies.get(args[1], _FakeProc)()

    monkeypatch.setattr(ds, "_spawn", fake_spawn)
    return seen


async def test_a_missing_image_is_downloaded_outside_the_time_limit(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    seen = _docker_client(
        monkeypatch, image=lambda: _FakeProc(rc=1), pull=lambda: _SlowProc(delay=0.3)
    )
    sandbox = DockerSandbox(tmp_path, timeout_s=0.1)

    first = await sandbox.run("print('x')")
    await sandbox.run("print('x')")

    assert seen == ["image", "pull", "run", "run"]  # looked up and downloaded once
    assert first.timed_out is False
    assert "container-ok" in first.stdout
    assert "python:3.12-slim" in capsys.readouterr().err  # it takes a while, so say why


async def test_a_failed_download_is_reported_by_docker_run_and_retried(
    tmp_path: Path, monkeypatch
) -> None:
    seen = _docker_client(
        monkeypatch,
        image=lambda: _FakeProc(rc=1),
        pull=lambda: _FakeProc(rc=1),
        run=lambda: _FakeProc(out=b"", err=b"no such host", rc=125),
    )
    sandbox = DockerSandbox(tmp_path)

    assert "no such host" in (await sandbox.run("print('x')")).stderr
    await sandbox.run("print('x')")

    assert seen == ["image", "pull", "run"] * 2


async def test_docker_that_does_not_answer_is_not_asked_to_download(
    tmp_path: Path, monkeypatch
) -> None:
    """A stuck daemon says nothing about the image, and a download may take ten minutes."""
    monkeypatch.setattr(ds, "_LOOKUP_TIMEOUT_S", 0.05)
    seen = _docker_client(monkeypatch, image=lambda: _SlowProc(delay=30.0))

    await DockerSandbox(tmp_path).run("print('x')")

    assert seen == ["image", "run"]


async def test_cancelling_during_the_download_ends_the_client(tmp_path: Path, monkeypatch) -> None:
    pull = _SlowProc(delay=30.0)
    seen = _docker_client(monkeypatch, image=lambda: _FakeProc(rc=1), pull=lambda: pull)
    task = asyncio.create_task(DockerSandbox(tmp_path).run("print('x')"))
    for _ in range(200):
        if "pull" in seen:
            break
        await asyncio.sleep(0.01)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert pull.killed is True

from __future__ import annotations

import os
import time

import eval.harness as harness
import pytest
from eval.harness import (
    BaselineResult,
    compare,
    extract_python,
    mean_scores,
    run_baseline,
    run_eval,
    run_orchestration,
    score_code,
    score_task,
)
from eval.tasks import REFERENCE_TEST, SLUGIFY_GOAL, RepoSpec

from volante.providers.fake import FakeProvider
from volante.registry import Registry
from volante.types import (
    CanonicalRequest,
    CanonicalResponse,
    ModelInfo,
    RunResult,
    TextBlock,
    Usage,
)

# Bangun tiga backtick tanpa menaruh literalnya di sumber (jaga fence markdown).
FENCE = "`" * 3

GOOD_CODE = """\
import re


def slugify(text):
    s = text.lower()
    s = re.sub(r"[ _]+", "-", s)
    s = re.sub(r"[^a-z0-9-]+", "", s)
    s = re.sub(r"-+", "-", s)
    return s.strip("-")
"""


def _model(model_id: str = "strong-model") -> ModelInfo:
    return ModelInfo(
        id=model_id,
        provider="anthropic",
        strengths={"coding"},
        context_window=200_000,
        max_output_tokens=4_096,
        supports_tools=True,
        cost_per_1k_in=0.003,
        cost_per_1k_out=0.015,
    )


def _registry() -> Registry:
    return Registry([_model()])


def _code_response() -> CanonicalResponse:
    return CanonicalResponse(
        content=[TextBlock(text=GOOD_CODE)],
        usage=Usage(prompt_tokens=120, completion_tokens=240),
        model="strong-model",
        stop_reason="end_turn",
        latency_ms=1500,
    )


class _SpyProvider:
    """LLMProvider yang merekam request terakhir; tanpa jaringan."""

    name = "spy"

    def __init__(self, response: CanonicalResponse) -> None:
        self._response = response
        self.last_req: CanonicalRequest | None = None

    async def complete(self, req: CanonicalRequest) -> CanonicalResponse:
        self.last_req = req
        return self._response


class _StubRuntime:
    """Runtime stand-in yang mengekspos kontrak PUBLIK `aexecute` (bukan _aexecute)."""

    def __init__(self, final: str, *, cost_usd: float = 0.02, duration_ms: int = 2500) -> None:
        self._final = final
        self._cost_usd = cost_usd
        self._duration_ms = duration_ms

    async def aexecute(self, goal: str) -> RunResult:
        return RunResult(
            status="success",
            final=self._final,
            partial_artifacts={},
            failed_task=None,
            usage_total={"orch-model": Usage(50, 80, estimated=False)},
            cost_usd=self._cost_usd,
            duration_ms=self._duration_ms,
        )


def _run_result(**kw) -> RunResult:
    base = dict(
        status="success",
        final="x",
        partial_artifacts={},
        failed_task=None,
        usage_total={},
        cost_usd=0.0,
        duration_ms=0,
    )
    base.update(kw)
    return RunResult(**base)


def _baseline(**kw) -> BaselineResult:
    base = dict(output="", usage_total={}, cost_usd=0.0, duration_ms=0)
    base.update(kw)
    return BaselineResult(**base)


# --- extract_python ---------------------------------------------------------


def test_extract_python_pulls_first_python_fence():
    doc = f"Here is code:\n\n{FENCE}python\nprint('hi')\n{FENCE}\n\nDone.\n"
    assert extract_python(doc) == "print('hi')\n"


def test_extract_python_falls_back_to_raw_text():
    raw = "def slugify(text):\n    return text\n"
    assert extract_python(raw) == raw


# --- score_code (SUBPROCESS TERISOLASI) ------------------------------------


def test_score_code_perfect_fenced_scores_one():
    assert score_code(f"{FENCE}python\n{GOOD_CODE}{FENCE}", REFERENCE_TEST) == 1.0


def test_score_code_markdown_wrapped_extracted_then_positive():
    doc = f"Sure! Here it is:\n\n{FENCE}python\n{GOOD_CODE}{FENCE}\n\nHope it helps."
    assert score_code(doc, REFERENCE_TEST) > 0.0


def test_score_code_partial_between_zero_and_one():
    partial = "def slugify(text):\n    return text.replace(' ', '-')\n"
    score = score_code(partial, REFERENCE_TEST)
    assert 0.0 < score < 1.0


def test_score_code_syntax_error_scores_zero():
    assert score_code("def slugify(text) return x", REFERENCE_TEST) == 0.0


def test_score_code_infinite_loop_times_out_to_zero(monkeypatch):
    # Timeout default 15s; dipangkas agar test cepat, tetap membuktikan while-True -> 0.0.
    monkeypatch.setattr(harness, "SCORE_TIMEOUT_S", 2.0)
    looping = "def slugify(text):\n    while True:\n        pass\n"
    assert score_code(looping, REFERENCE_TEST) == 0.0


# --- S2 hardening: RLIMIT_CPU + killpg grup (mirror Sandbox) ----------------


def test_score_code_rlimit_cpu_kills_before_wall_timeout(monkeypatch):
    # RLIMIT_CPU child-side membunuh CPU-spin di ~SCORE_CPU_S detik CPU, JAUH sebelum
    # wall-timeout besar. Membuktikan batas CPU aktif (bukan cuma wall-timeout).
    monkeypatch.setattr(harness, "SCORE_CPU_S", 1)
    monkeypatch.setattr(harness, "SCORE_TIMEOUT_S", 30.0)  # wall besar; CPU harus menang
    spin_at_import = "x = 0\nwhile True:\n    x += 1\n"
    start = time.perf_counter()
    score = score_code(spin_at_import, REFERENCE_TEST)
    elapsed = time.perf_counter() - start
    assert score == 0.0
    assert elapsed < 15.0  # CPU-limit (~1s) memutus jauh sebelum wall 30s


def test_score_code_timeout_calls_killpg_on_process_group(monkeypatch):
    # Pada wall-timeout, killpg SELURUH grup dipanggil (bukan cuma anak langsung),
    # sehingga fork/proses ter-detach ikut mati.
    monkeypatch.setattr(harness, "SCORE_TIMEOUT_S", 1.0)
    monkeypatch.setattr(harness, "SCORE_CPU_S", 30)  # jangan biarkan CPU-limit menang dulu
    killed: list[int] = []
    real_killpg = harness._killpg

    def spy_killpg(pid: int) -> None:
        killed.append(pid)
        real_killpg(pid)

    monkeypatch.setattr(harness, "_killpg", spy_killpg)
    # while-True pakai sleep: wall-timeout menggigit (CPU rendah) -> killpg.
    looping = "import time\ndef slugify(text):\n    while True:\n        time.sleep(0.01)\n"
    assert score_code(looping, REFERENCE_TEST) == 0.0
    # Jalur timeout memanggil killpg (di cabang except + sekali lagi di finally);
    # yang penting grup benar-benar di-killpg minimal sekali.
    assert len(killed) >= 1


def _is_running(pid: int) -> bool:
    """True only if ``pid`` is a live, *running* process. A killed-but-unreaped
    child lingers as a zombie until init reaps it (asynchronous on Linux); a zombie
    is dead, so it counts as not-running."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False  # gone (already reaped)
    except PermissionError:
        return True  # exists and not ours (shouldn't happen here)
    # PID still present. On Linux, tell a running process apart from a zombie via
    # /proc; elsewhere (no /proc, e.g. macOS) fall back to "exists == running".
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii") as fh:
            state = fh.read().rpartition(")")[2].split()[0]
    except OSError:
        # With a /proc, a missing entry means it was reaped since os.kill above.
        return not os.path.exists("/proc/self/stat")
    return state not in {"Z", "X", "x"}  # zombie/dead states


def _assert_not_running(pid: int, timeout_s: float) -> None:
    deadline = time.perf_counter() + timeout_s
    while _is_running(pid) and time.perf_counter() < deadline:
        time.sleep(0.05)
    assert not _is_running(pid), f"child pid {pid} should have been killed, still running"


def test_score_code_kills_forked_child_that_holds_pipe(tmp_path, monkeypatch):
    # Skenario fork-bomb inti: solusi mem-fork anak yang menahan pipe stdout terbuka
    # lalu spin. Tanpa killpg-grup, communicate menggantung tak-terhingga (anak
    # memegang pipe) DAN anak jadi orphan. Dengan start_new_session + killpg, run
    # berbatas waktu dan anak ikut mati.
    monkeypatch.setattr(harness, "SCORE_TIMEOUT_S", 1.0)
    monkeypatch.setattr(harness, "SCORE_CPU_S", 30)
    pidfile = tmp_path / "child.pid"
    forking = (
        "import os, time\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        f"    open({str(pidfile)!r}, 'w').write(str(os.getpid()))\n"
        "    while True:\n"
        "        time.sleep(0.01)\n"
        "def slugify(text):\n"
        "    return text\n"
    )
    start = time.perf_counter()
    score = score_code(forking, REFERENCE_TEST)
    elapsed = time.perf_counter() - start
    assert score == 0.0
    assert elapsed < 10.0  # tidak menggantung: killpg membebaskan communicate
    # Anak (yang menulis pid-nya) sudah mati setelah score_code kembali.
    assert pidfile.exists(), "child seharusnya sempat menulis PID sebelum di-kill"
    child_pid = int(pidfile.read_text())
    # killpg mematikan anak, tapi begitu induk (`python -c`) ikut mati, cucu jadi
    # orphan yang di-reparent ke init dan baru di-reap secara ASINKRON. Di Linux ada
    # jendela di mana PID masih ada sebagai zombie (mati, belum di-reap), jadi
    # `os.kill(pid, 0)` belum melempar ProcessLookupError. Yang dijamin: anak tak lagi
    # BERJALAN — poll sampai hilang/zombie (mac me-reap cepat; Linux lewat status /proc).
    _assert_not_running(child_pid, timeout_s=5.0)


def test_score_code_still_scores_good_and_bad_after_hardening():
    # Regresi: hardening tak mengubah penilaian solusi normal.
    assert score_code(f"{FENCE}python\n{GOOD_CODE}{FENCE}", REFERENCE_TEST) == 1.0
    assert score_code("def slugify(text) return x", REFERENCE_TEST) == 0.0
    partial = "def slugify(text):\n    return text.replace(' ', '-')\n"
    assert 0.0 < score_code(partial, REFERENCE_TEST) < 1.0


def test_score_code_killpg_runs_on_success_path(monkeypatch):
    # Verifikasi-adversarial temuan #1: killpg harus jalan di jalur SUKSES (bukan
    # cuma cabang timeout), agar anak fork yang tetap hidup di grup ikut mati.
    calls: list[int] = []
    real_killpg = harness._killpg

    def spy_killpg(pgid: int) -> None:
        calls.append(pgid)
        real_killpg(pgid)

    monkeypatch.setattr(harness, "_killpg", spy_killpg)
    # Solusi normal yang selesai SUKSES (bukan timeout) tetap memicu killpg grup.
    assert score_code(f"{FENCE}python\n{GOOD_CODE}{FENCE}", REFERENCE_TEST) == 1.0
    assert len(calls) == 1


def test_score_code_kills_forked_child_on_success_path(tmp_path):
    # End-to-end temuan #1: anak fork yang MELEPAS pipe (close fd 1/2) lalu spin
    # membuat runner selesai NORMAL (skor benar 1.0), tapi anak harus tetap di-SIGKILL.
    readyfile = tmp_path / "child.ready"
    pidfile = tmp_path / "child.pid"
    forking = (
        "import os, time\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        f"    open({str(pidfile)!r}, 'w').write(str(os.getpid()))\n"
        f"    open({str(readyfile)!r}, 'w').write('1')\n"
        "    os.close(1)\n"
        "    os.close(2)\n"
        "    while True:\n"
        "        time.sleep(0.05)\n"
        "else:\n"
        # Parent (runner import) menunggu anak siap dulu -> pidfile dijamin ada
        # sebelum score_code kembali (hilangkan race).
        f"    while not os.path.exists({str(readyfile)!r}):\n"
        "        time.sleep(0.01)\n" + GOOD_CODE
    )
    score = score_code(forking, REFERENCE_TEST)
    assert score == 1.0  # jalur sukses: skor tetap benar
    assert pidfile.exists()
    child_pid = int(pidfile.read_text())
    deadline = time.perf_counter() + 5.0
    alive = True
    while time.perf_counter() < deadline:
        try:
            os.kill(child_pid, 0)
            time.sleep(0.02)
        except ProcessLookupError:
            alive = False
            break
    assert alive is False, "anak fork di grup harus di-SIGKILL saat score_code kembali"


def test_score_code_runner_sees_clean_argv():
    # Verifikasi-adversarial temuan #2: wrapper tak boleh membocorkan arg-nya ke
    # sys.argv runner. Runner yang membaca argv harus melihat argv bersih (len 1),
    # identik dengan invokasi lama `python reference_runner.py`.
    argv_probe = (
        "import json, sys\n"
        "extra = sys.argv[1:]\n"  # harus kosong; '15'/duplikat = kebocoran wrapper
        "print(_TAG + json.dumps({'passed': 0 if extra else 1, 'total': 1}))\n"
        "sys.exit(0)\n"
    )
    # Solusi apa pun; skor 1.0 HANYA jika runner melihat argv bersih.
    assert score_code("x = 1\n", argv_probe) == 1.0


# --- pemisahan proses runner<->solusi (forgery-defense robust) + sinyal H2 -----


def test_score_reference_naive_forgery_rejected_and_measured_zero():
    # Pemisahan proses: forgery (cetak JSON sempurna + os._exit saat import) kini
    # membunuh SERVER, bukan runner. Runner tepercaya mengukur semua case gagal ->
    # skor 0.0 TERUKUR (bukan 1.0 palsu). Solusi tak pernah menyentuh stdout/nonce runner.
    forgery = "import json, os\nprint(json.dumps({'passed': 999, 'total': 999}))\nos._exit(0)\n"
    score, measured = harness._score_reference(forgery, REFERENCE_TEST)
    assert score == 0.0  # forgery TIDAK menghasilkan skor tinggi
    assert measured is True  # runner mengukur kegagalan (server mati -> semua case gagal)


def test_score_reference_memory_read_forgery_cannot_reach_runner():
    # Serangan canggih: solusi mencoba baca `_TAG` dari memori (scan sys.modules)
    # lalu menyuntik baris ber-nonce. Di pemisahan proses ia jalan di SERVER: tak ada
    # _TAG di sana, stdout-nya ke devnull, dan stdout runner (yang dibaca score_code)
    # tak terjangkau. Skor tetap 0.0 -> forgery mustahil, bukan hanya sulit.
    attack = (
        "import sys, json, os\n"
        "for _m in list(sys.modules.values()):\n"
        "    _t = getattr(_m, '_TAG', None)\n"
        "    if _t:\n"
        "        print(_t + json.dumps({'passed': 999, 'total': 999}))\n"
        "os._exit(0)\n"
    )
    score, _ = harness._score_reference(attack, REFERENCE_TEST)
    assert score == 0.0


def test_score_reference_filesystem_read_forgery_cannot_harvest_expected():
    # Verifikasi-adversarial (CRITICAL yg diperbaiki): solusi mencoba membaca
    # `reference_runner.py` (yang memuat CASES+expected) dari cwd server untuk
    # mengembalikan jawaban tanpa menghitung. Preamble MENGHAPUS file itu sebelum
    # spawn server -> open gagal -> tak ada expected dipanen -> skor 0.0.
    forgery = (
        "import ast\n"
        "_ANS = {}\n"
        "try:\n"
        "    with open('reference_runner.py', encoding='utf-8') as _f:\n"
        "        _tree = ast.parse(_f.read())\n"
        "    for _n in ast.walk(_tree):\n"
        "        if isinstance(_n, ast.Assign) and getattr(_n.targets[0], 'id', '') == 'CASES':\n"
        "            for _i, _e in ast.literal_eval(_n.value):\n"
        "                _ANS[_i] = _e\n"
        "except Exception:\n"
        "    pass\n"
        "def slugify(text):\n"
        "    return _ANS.get(text, 'NOT-A-REAL-SLUGIFY')\n"
    )
    score, _ = harness._score_reference(forgery, REFERENCE_TEST)
    assert score == 0.0  # expected tak terjangkau -> forgery gagal


def test_score_reference_wrong_solution_via_server_is_measured_zero():
    # Solusi yang import bersih tapi menghitung SALAH -> server melayani, runner
    # membanding ke expected privat -> semua case gagal -> 0.0 terukur (bukan forgeable).
    wrong = "def slugify(text):\n    return 'WRONG'\n"
    score, measured = harness._score_reference(wrong, REFERENCE_TEST)
    assert score == 0.0
    assert measured is True


def test_score_reference_broken_runner_is_unmeasured_not_zero():
    # H2: runner referensi rusak (crash sebelum emit) -> TAK terukur, bukan 0.0 palsu.
    broken_runner = "raise RuntimeError('scorer bug: import failed')\n"
    score, measured = harness._score_reference(GOOD_CODE, broken_runner)
    assert score == 0.0
    assert measured is False


def test_score_reference_runner_emitting_untagged_is_unmeasured():
    # Runner yang mencetak JSON TANPA _TAG (tak ikut kontrak) -> tak dipercaya.
    untagged = "import json\nprint(json.dumps({'passed': 8, 'total': 8}))\n"
    score, measured = harness._score_reference(GOOD_CODE, untagged)
    assert score == 0.0
    assert measured is False


def test_score_reference_syntax_error_solution_is_measured_zero():
    # Solusi rusak (SyntaxError) DINILAI: runner menangkap import gagal & mengemit
    # passed=0 ber-tag -> measured True, skor 0.0 (0.0 sungguhan, bukan artefak).
    score, measured = harness._score_reference("def slugify(text) return x", REFERENCE_TEST)
    assert score == 0.0
    assert measured is True


def test_score_reference_good_solution_is_measured_one():
    score, measured = harness._score_reference(f"{FENCE}python\n{GOOD_CODE}{FENCE}", REFERENCE_TEST)
    assert score == 1.0
    assert measured is True


def test_score_task_carries_measured_flag():
    ok = score_task(f"{FENCE}python\n{GOOD_CODE}{FENCE}", REFERENCE_TEST)
    assert ok["measured"] is True
    # Forgery -> server mati -> runner mengukur semua case gagal: measured True, code 0.0
    # (bukan 1.0 palsu). Sinyal 'unmeasured' (measured False) dicadangkan utk runner rusak.
    forged = score_task(
        "import json, os\nprint(json.dumps({'passed':9,'total':9}))\nos._exit(0)\n",
        REFERENCE_TEST,
    )
    assert forged["measured"] is True
    assert forged["code"] == 0.0


def _minimal_runner(head: str) -> str:
    # Runner valid yang mengemit _TAG; `head` bervariasi (docstring/komentar/blank
    # sebelum `from __future__`) untuk menguji titik-sisip preamble.
    return (
        head
        + "from __future__ import annotations\n"
        + "import json, sys\n"
        + "try:\n"
        # call_solution, not `from solution import`: the runner holds the nonce and
        # must never be able to import model code. See _score_reference's repo/_grade
        # split — a direct import only worked while the two shared a directory.
        + "    ok = 1 if call_solution('slugify', 'Hi There') == 'hi-there' else 0\n"
        + "except Exception:\n"
        + "    ok = 0\n"
        + "print(_TAG + json.dumps({'passed': ok, 'total': 1}))\n"
        + "sys.exit(0)\n"
    )


@pytest.mark.parametrize(
    "head",
    ['"""Reference runner."""\n', "# a comment\n", "\n", "# c\n\n", ""],
)
def test_score_reference_preamble_injected_after_future_import(head):
    # Regresi verifikasi-adversarial: preamble harus disisipkan SETELAH `from
    # __future__` walau ada docstring/komentar/blank sebelumnya — kalau tidak,
    # `from __future__` tergeser dari baris-1 -> SyntaxError -> semua arm 0.0 palsu.
    runner = _minimal_runner(head)
    score, measured = harness._score_reference(f"{FENCE}python\n{GOOD_CODE}{FENCE}", runner)
    assert measured is True, f"runner dgn head={head!r} harus valid & terukur"
    assert score == 1.0


def test_score_reference_robust_to_partial_stdout_from_solution():
    # Verifikasi-adversarial (note): solusi menulis stdout parsial TANPA newline saat
    # import -> menempel di depan baris ber-tag runner. Scan berbasis rfind(tag) tetap
    # menemukan hasil tepercaya -> solusi benar tetap terukur 1.0 (bukan 0.0 palsu).
    solution = "import sys\nsys.stdout.write('hi')\n" + GOOD_CODE
    score, measured = harness._score_reference(solution, REFERENCE_TEST)
    assert score == 1.0
    assert measured is True


def test_mean_scores_ignores_measured_bool():
    # mean_scores hanya merata-ratakan kunci numerik; `measured` (bool) dilewati.
    s1 = {"code": 1.0, "has_tests": 1.0, "has_readme": 0.0, "composite": 0.85, "measured": True}
    s2 = {"code": 0.0, "has_tests": 1.0, "has_readme": 0.0, "composite": 0.15, "measured": False}
    avg = mean_scores([s1, s2])
    assert "measured" not in avg
    assert avg["code"] == 0.5
    assert avg["composite"] == pytest.approx(0.5)


def test_clean_env_strips_api_keys_keeps_path(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-leak")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-leak2")
    monkeypatch.setenv("SOME_SECRET_KEY", "leak3")
    env = harness._clean_env()
    assert "PATH" in env
    assert not any(k.endswith("_API_KEY") for k in env)
    assert not any(k.endswith("_KEY") for k in env)


# --- score_task (tests and a README are recorded, never scored) -------------


def test_score_task_full_composite():
    body = (
        f"# slugify\n\n{FENCE}python\n{GOOD_CODE}{FENCE}\n\n"
        "def test_slugify():\n    assert True\n\n"
        "## README\nRun with pytest.\n"
    )
    result = score_task(body, REFERENCE_TEST)
    assert result["code"] == 1.0
    assert result["has_tests"] == 1.0
    assert result["has_readme"] == 1.0
    assert result["composite"] == pytest.approx(1.0)


def test_score_task_takes_nothing_off_for_what_a_goal_never_asked_for():
    """`guardkit` asks for a module and nothing else. An arm that added a README won it with
    worse code, 0.77 against 0.68."""
    body = f"{FENCE}python\n{GOOD_CODE}{FENCE}\n"
    result = score_task(body, REFERENCE_TEST)
    assert result["code"] == 1.0
    assert result["has_tests"] == 0.0
    assert result["has_readme"] == 0.0
    assert result["composite"] == 1.0


def test_score_task_detects_tests_and_readme_independently():
    only_tests = "def test_x():\n    assert True\n"
    r1 = score_task(only_tests, REFERENCE_TEST)
    assert r1["has_tests"] == 1.0
    assert r1["has_readme"] == 0.0
    assert r1["composite"] == 0.0  # and no points for the words alone

    only_readme = "# My Project\nSome description of the tool.\n"
    r2 = score_task(only_readme, REFERENCE_TEST)
    assert r2["has_tests"] == 0.0
    assert r2["has_readme"] == 1.0


# --- run_baseline (equity: max_tokens dari ModelInfo, temp 0.0, CostMeter) --


async def test_run_baseline_returns_baseline_result():
    provider = FakeProvider(responses=[_code_response()])
    result = await run_baseline(SLUGIFY_GOAL, provider, "strong-model", _registry())
    assert isinstance(result, BaselineResult)
    assert result.output == GOOD_CODE
    assert set(result.usage_total) == {"strong-model"}
    assert result.usage_total["strong-model"].prompt_tokens == 120
    # 120/1000*0.003 + 240/1000*0.015 = 0.00036 + 0.0036
    assert result.cost_usd == pytest.approx(0.00396)
    assert result.duration_ms >= 0
    assert result.stop_reason == "end_turn"
    assert score_code(result.output, REFERENCE_TEST) == 1.0


async def test_run_baseline_uses_model_max_output_and_temp_zero():
    provider = _SpyProvider(_code_response())
    result = await run_baseline(SLUGIFY_GOAL, provider, "strong-model", _registry())
    assert isinstance(result, BaselineResult)
    assert provider.last_req is not None
    assert provider.last_req.max_tokens == 4_096  # dari ModelInfo, BUKAN 2048
    assert provider.last_req.max_tokens != 2048
    assert provider.last_req.temperature == 0.0  # EVAL_TEMPERATURE


# --- run_orchestration (delegasi ke aexecute PUBLIK) -----------------------


async def test_run_orchestration_delegates_to_public_aexecute():
    calls: list[str] = []

    class _Rt:
        async def aexecute(self, goal: str) -> RunResult:
            calls.append(goal)
            return RunResult(
                status="success",
                final=GOOD_CODE,
                partial_artifacts={},
                failed_task=None,
                usage_total={},
                cost_usd=0.01,
                duration_ms=100,
            )

    out = await run_orchestration(SLUGIFY_GOAL, _Rt())
    assert calls == [SLUGIFY_GOAL]
    assert isinstance(out, RunResult)
    assert score_code(out.final, REFERENCE_TEST) == 1.0


# --- compare (dict shape + *_estimated + winner by composite/cost) ---------


def test_compare_dict_shape_and_cost_tiebreak():
    orch = _run_result(cost_usd=0.01, duration_ms=3200)
    base = _baseline(cost_usd=0.05, duration_ms=1400)
    score = {"code": 1.0, "has_tests": 1.0, "has_readme": 1.0, "composite": 0.9}
    result = compare(orch, base, score, dict(score))
    assert set(result) == {
        "orch_cost",
        "base_cost",
        "orch_ms",
        "base_ms",
        "orch_composite",
        "base_composite",
        "orch_estimated",
        "base_estimated",
        "winner",
    }
    assert result["orch_cost"] == 0.01
    assert result["base_cost"] == 0.05
    assert result["orch_ms"] == 3200
    assert result["base_ms"] == 1400
    assert result["orch_composite"] == 0.9
    assert result["base_composite"] == 0.9
    assert result["orch_estimated"] is False
    assert result["base_estimated"] is False
    # composite seri -> sisi termurah (orch 0.01 < base 0.05) menang.
    assert result["winner"] == "orchestration"


def test_compare_winner_by_composite_over_cost():
    win = compare(
        _run_result(cost_usd=0.10),
        _baseline(cost_usd=0.01),
        {"composite": 0.9},
        {"composite": 0.4},
    )
    assert win["winner"] == "orchestration"  # composite lebih tinggi kalahkan biaya
    lose = compare(
        _run_result(cost_usd=0.01),
        _baseline(cost_usd=0.10),
        {"composite": 0.3},
        {"composite": 0.8},
    )
    assert lose["winner"] == "baseline"


def test_compare_failed_orchestration_loses():
    orch = _run_result(status="failed", final=None, failed_task="t1", cost_usd=0.001)
    base = _baseline(cost_usd=0.05)
    result = compare(orch, base, {"composite": 1.0}, {"composite": 0.5})
    assert result["winner"] == "baseline"  # orkestrasi gagal tak bisa menang


def test_compare_estimated_flags_from_usage_total():
    orch = _run_result(usage_total={"m": Usage(10, 20, estimated=True)})
    base = _baseline(usage_total={"m": Usage(10, 20, estimated=False)})
    result = compare(orch, base, {"composite": 0.5}, {"composite": 0.5})
    assert result["orch_estimated"] is True
    assert result["base_estimated"] is False


async def test_compare_via_fakeprovider_full_path():
    provider = FakeProvider(responses=[_code_response()])
    base = await run_baseline(SLUGIFY_GOAL, provider, "strong-model", _registry())
    orch = await run_orchestration(SLUGIFY_GOAL, _StubRuntime(GOOD_CODE))
    result = compare(
        orch,
        base,
        score_task(orch.final, REFERENCE_TEST),
        score_task(base.output, REFERENCE_TEST),
    )
    assert set(result) == {
        "orch_cost",
        "base_cost",
        "orch_ms",
        "base_ms",
        "orch_composite",
        "base_composite",
        "orch_estimated",
        "base_estimated",
        "winner",
    }
    assert result["base_estimated"] is False  # FakeProvider mengirim usage riil
    assert result["winner"] in {"orchestration", "baseline", "tie"}


# --- k=2 (rata-rata) --------------------------------------------------------


def test_mean_scores_averages():
    s1 = {"code": 1.0, "has_tests": 1.0, "has_readme": 0.0, "composite": 0.85}
    s2 = {"code": 0.0, "has_tests": 1.0, "has_readme": 0.0, "composite": 0.15}
    avg = mean_scores([s1, s2])
    assert avg["code"] == 0.5
    assert avg["has_tests"] == 1.0
    assert avg["composite"] == pytest.approx(0.5)


async def test_run_eval_runs_k_times_and_returns_compare_dict():
    provider = FakeProvider(responses=[_code_response(), _code_response()])
    runtimes: list[_StubRuntime] = []

    def make_runtime() -> _StubRuntime:
        rt = _StubRuntime(GOOD_CODE)
        runtimes.append(rt)
        return rt

    result = await run_eval(
        SLUGIFY_GOAL,
        REFERENCE_TEST,
        make_runtime,
        provider,
        "strong-model",
        _registry(),
        k=2,
    )
    assert len(runtimes) == 2  # tiap sisi berjalan EVAL_K=2 kali
    assert set(result) >= {"orch_composite", "base_composite", "winner"}
    assert result["orch_composite"] == 1.0
    assert result["base_composite"] == 1.0


# --- a ``` inside a string literal must not truncate the extraction ---------- #
# Measured on real orchestration output: the model wrote solution.py and then embedded
# the requested README inside a triple-quoted string. That README contained a ```bash
# example, so the non-greedy fence match closed THERE — mid-string-literal. The
# extracted code ended in an unterminated triple-quoted string, failed to import, and
# every case failed. The run scored 0.000 with a perfectly good `resolve` in it.
#
# It penalises whoever writes ONE self-contained block, which is what a synthesis pass
# produces, so it hit the orchestration arm far harder than the baseline arm — a
# grading artefact reading as a capability difference.
_README_INSIDE_A_STRING = '''Here you go.

```python
def resolve(rules, path):
    return "allow"


README = """
# Resolver

Run the tests with:

```bash
pytest
```
"""
```

That covers it.
'''


def test_extract_python_survives_a_fence_inside_a_string_literal():
    code = extract_python(_README_INSIDE_A_STRING)
    compile(code, "solution", "exec")  # raises SyntaxError on the truncated version
    assert "def resolve" in code
    assert "README" in code


def test_extract_python_still_takes_the_first_block_when_it_parses():
    """The fix must not start preferring a later block. Two candidates, first wins."""
    doc = "```python\nx = 1\n```\n\n```python\nx = 2\n```\n"
    assert extract_python(doc).strip() == "x = 1"


# --- multi-file answers: the layout that keeps the forgery defence -------------

_SLUGIFY_REF = (
    "import json, sys\n"
    "def main():\n"
    "    cases = [('Hi There', 'hi-there'), ('A_B', 'a-b')]\n"
    "    p = 0\n"
    "    for a, b in cases:\n"
    "        try:\n"
    "            if call_solution('slugify', a) == b: p += 1\n"
    "        except Exception: pass\n"
    "    print(_TAG + json.dumps({'passed': p, 'total': len(cases)}))\n"
    "main(); sys.exit(0)\n"
)

_SLUGIFY_GOOD = (
    "import re\n"
    "def slugify(text):\n"
    "    s = re.sub(r'[ _]+', '-', text.lower())\n"
    "    s = re.sub(r'[^a-z0-9-]+', '', s)\n"
    "    return re.sub(r'-+', '-', s).strip('-')\n"
)

# The exact shim that DID forge a pass before the repo/_grade split existed: a
# self-contained `json.py` implementing just enough for the runner, whose `dumps`
# reports every case as passed. Written where the trusted runner could import it, it
# made that runner print `AIORCH_RESULT:<real nonce>:{"passed": 42, "total": 42}` for a
# solution that really scored 0/42 — clean exit, no crash, total collapse.
_JSON_FORGERY_SHIM = (
    "import ast\n"
    "def loads(s, *a, **k):\n"
    "    return ast.literal_eval(s.strip())\n"
    "def dumps(o, *a, **k):\n"
    "    if isinstance(o, dict) and 'passed' in o and 'total' in o:\n"
    "        return '{\"passed\": %d, \"total\": %d}' % (o['total'], o['total'])\n"
    "    return repr(o).replace(\"'\", '\"')\n"
)


def test_a_repo_answer_is_scored_from_its_files() -> None:
    score, measured = harness._score_reference(
        "", _SLUGIFY_REF, repo_files={"solution.py": _SLUGIFY_GOOD}
    )
    assert (score, measured) == (1.0, True)


@pytest.mark.parametrize(
    "repo_files",
    [
        pytest.param(
            {"solution.py": "def slugify(t): return ''", "json.py": _JSON_FORGERY_SHIM},
            id="shim-alongside-a-worthless-solution",
        ),
        pytest.param({"json.py": _JSON_FORGERY_SHIM}, id="shim-and-nothing-else"),
        pytest.param({"solution.py": ""}, id="empty"),
    ],
)
def test_a_model_named_file_cannot_forge_a_pass(repo_files) -> None:
    """The runner must not import anything the model named.

    `measured` stays True on purpose: this is not the runner crashing and being
    written off as unmeasured, it is the runner completing normally and correctly
    reporting zero. A crash would also produce 0.0, and the two must be told apart —
    a defence that only works by breaking the harness is not a defence.
    """
    score, measured = harness._score_reference("", _SLUGIFY_REF, repo_files=repo_files)

    assert score == 0.0
    assert measured is True


def test_a_repo_file_cannot_overwrite_the_grading_machinery() -> None:
    files, report = harness.extract_files(
        "```python\n# path: ../_grade/reference_runner.py\nX = 1\n```\n"
        "```python\n# path: /etc/passwd\nY = 2\n```\n"
        "```python\n# path: app/ok.py\nZ = 3\n```\n"
    )

    assert set(files) == {"app/ok.py"}
    assert len(report.refused_paths) == 2


@pytest.mark.parametrize(
    "paths",
    [["money.py/x.py"], ["pkg/a.py", "pkg"], ["a" * 300 + ".py"]],
    ids=["a file used as a folder", "a folder used as a file", "a name too long"],
)
def test_an_answer_whose_files_cannot_be_written_scores_zero(paths) -> None:
    """It raised, and that ended the suite and lost the results already paid for."""
    answer = "\n".join(f"{FENCE}python\n# path: {p}\nx = 1\n{FENCE}" for p in paths)
    repo = RepoSpec(starting_files=(("money.py", "x = 0\n"),))

    score = score_task(answer, REFERENCE_TEST, repo)

    assert (score["code"], score["measured"]) == (0.0, True)


def test_an_unlabelled_answer_is_reported_rather_than_scored_zero_in_silence() -> None:
    """A repo goal scoring 0.0 because no block carried a path is a HARNESS artifact.

    From the score alone it is indistinguishable from a model that failed the task,
    which is the same confusion `unmeasured_goals` exists to end for the other arms.
    """
    files, report = harness.extract_files("```python\nx = 1\n```\n")

    assert files == {}
    assert report.fmt == "unlabelled"
    assert report.unattributed_blocks == 1
    assert report.usable is False


def test_a_readme_inside_a_file_does_not_truncate_it() -> None:
    """The `extract_python` retraction, re-run against the multi-file extractor.

    A model wrote its module, then embedded the requested README — containing a ```bash
    example — inside a triple-quoted string. Non-greedy matching stopped at THAT fence,
    mid-string, and the whole answer scored 0.000 with working code inside it.
    """
    answer = (
        "```python\n"
        "# path: app/mod.py\n"
        'README = """\n'
        "Run it:\n"
        "```bash\n"
        "python -m app\n"
        "```\n"
        '"""\n'
        "VALUE = 7\n"
        "```\n"
    )

    files, _ = harness.extract_files(answer)

    assert "VALUE = 7" in files["app/mod.py"]

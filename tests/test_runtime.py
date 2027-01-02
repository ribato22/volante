from __future__ import annotations

import asyncio
import inspect

import pytest

from volante.agent import AgenticResult, TurnRecord
from volante.cost import CostMeter
from volante.projector import PHASE_MAX_OUTPUT_TOKENS, Projector
from volante.providers.base import ProviderError
from volante.providers.fake import FakeProvider
from volante.registry import Registry
from volante.router import Router
from volante.runtime import Runtime
from volante.types import (
    CanonicalRequest,
    CanonicalResponse,
    ModelInfo,
    Task,
    TextBlock,
    Usage,
    text,
)
from volante.worker import Worker


def _resp(txt: str, model: str, *, prompt: int = 1000, completion: int = 1000) -> CanonicalResponse:
    return CanonicalResponse(
        content=[TextBlock(text=txt)],
        usage=Usage(prompt_tokens=prompt, completion_tokens=completion),
        model=model,
        stop_reason="end_turn",
        latency_ms=1,
    )


def _model(model_id: str) -> ModelInfo:
    return ModelInfo(
        id=model_id,
        provider="fake",
        strengths={"coding"},
        context_window=100_000,
        max_output_tokens=4_096,
        supports_tools=False,
        cost_per_1k_in=0.001,
        cost_per_1k_out=0.002,
    )


def _registry(*ids: str) -> Registry:
    return Registry([_model(i) for i in ids])


def _plan_diamond() -> list[Task]:
    # T1, T2 tanpa dependensi (satu wave, konkuren); T3 bergantung pada keduanya.
    return [
        Task(id="T1", description="do one", type="research", mode="one_shot"),
        Task(id="T2", description="do two", type="analyze", mode="one_shot"),
        Task(
            id="T3",
            description="do three",
            type="write",
            mode="one_shot",
            depends_on=["T1", "T2"],
        ),
    ]


class _StubSupervisor:
    def __init__(self, plan: list[Task]) -> None:
        self._plan = plan
        self.calls = 0

    async def plan(self, goal: str, on_text=None) -> list[Task]:
        self.calls += 1
        if on_text is not None:
            on_text("[plan]")  # buktikan Runtime meneruskan callback ke plan
        return list(self._plan)


class _StubRouter:
    def __init__(self, mapping: dict[str, str]) -> None:
        self._mapping = mapping

    def route_ranked(self, task: Task) -> list[str]:
        return [self._mapping[task.id]]

    def route(self, task: Task) -> str:
        return self.route_ranked(task)[0]


class _StubProjector:
    """Menangkap Blackboard yang dibangun Runtime supaya test bisa memeriksa entry."""

    def __init__(self) -> None:
        self.last_bb: object | None = None

    def project(self, task: Task, model_id: str, bb: object) -> CanonicalRequest:
        self.last_bb = bb
        return CanonicalRequest(messages=[text("user", task.description)], max_tokens=64)


class _StubSynthesizer:
    def __init__(self) -> None:
        self.calls = 0

    async def synthesize(self, goal: str, bb: object, on_text=None) -> str:
        self.calls += 1
        if on_text is not None:
            on_text("[synth]")  # buktikan Runtime meneruskan callback ke sintesis
        keys = ",".join(sorted(bb.current_artifacts().keys()))
        return f"synth[{keys}]"


class _ConcurrencyProbe:
    """Provider tunggal yang dipetakan ke semua model_id; mencatat puncak konkurensi."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.current = 0
        self.max_concurrent = 0

    async def complete(self, req: CanonicalRequest) -> CanonicalResponse:
        self.current += 1
        self.max_concurrent = max(self.max_concurrent, self.current)
        try:
            await asyncio.sleep(0.02)  # jendela nyata agar sibling bisa tumpang-tindih
        finally:
            self.current -= 1
        return _resp("art", self.name)


def test_a_slow_model_that_thinks_at_length_can_finish_a_phase() -> None:
    """With 120 to 300 seconds and 8,192 tokens, orchestration failed on the clock: a current
    model can think for ten thousand tokens, and GLM-5.3-Flash writes about 50 a second."""
    defaults = inspect.signature(Runtime).parameters
    phases = ("call_timeout", "planning_timeout", "synthesis_timeout", "agentic_timeout")
    shortest = min(defaults[name].default for name in phases)

    assert PHASE_MAX_OUTPUT_TOKENS >= 30_000
    assert PHASE_MAX_OUTPUT_TOKENS / shortest <= 50, "tokens a second that the limits ask for"


def test_execute_happy_path_dag_populates_cost_fields() -> None:
    cm = CostMeter()
    plan = _plan_diamond()
    supervisor = _StubSupervisor(plan)
    router = _StubRouter({"T1": "m1", "T2": "m2", "T3": "m3"})
    projector = _StubProjector()
    worker = Worker(
        providers={
            "m1": FakeProvider(responses=[_resp("art-1", "m1")], name="m1"),
            "m2": FakeProvider(responses=[_resp("art-2", "m2")], name="m2"),
            "m3": FakeProvider(responses=[_resp("art-3", "m3")], name="m3"),
        },
        cost_meter=cm,
    )
    synthesizer = _StubSynthesizer()
    runtime = Runtime(
        supervisor,
        router,
        projector,
        worker,
        synthesizer,
        _registry("m1", "m2", "m3"),
        cm,
    )

    result = runtime.execute("build the thing")

    assert result.status == "success"
    assert result.failed_task is None
    assert result.final == "synth[T1,T2,T3]"
    assert result.partial_artifacts == {"T1": "art-1", "T2": "art-2", "T3": "art-3"}
    assert supervisor.calls == 1  # non-re-entrant: plan() dipanggil SEKALI
    # PATCH v2.1 close-out fields di jalur SUKSES.
    assert set(result.usage_total) == {"m1", "m2", "m3"}
    assert result.usage_total == cm.totals()
    assert result.usage_total["m1"].prompt_tokens == 1000
    assert result.usage_total["m1"].completion_tokens == 1000
    # 3 model x (1000/1000*0.001 + 1000/1000*0.002) = 3 x 0.003 = 0.009
    assert result.cost_usd == pytest.approx(0.009)
    assert isinstance(result.duration_ms, int)
    assert result.duration_ms >= 0


def test_execute_routes_on_text_to_plan_and_synth_not_workers() -> None:
    # Streaming: aexecute(on_text) meneruskan callback ke supervisor.plan +
    # synthesizer.synthesize (fase sekuensial). Worker paralel TIDAK di-stream
    # (Runtime tak meneruskan on_text ke worker) -> hanya marker plan/synth muncul.
    cm = CostMeter()
    plan = _plan_diamond()
    supervisor = _StubSupervisor(plan)
    router = _StubRouter({"T1": "m1", "T2": "m2", "T3": "m3"})
    projector = _StubProjector()
    worker = Worker(
        providers={
            "m1": FakeProvider(responses=[_resp("art-1", "m1")], name="m1"),
            "m2": FakeProvider(responses=[_resp("art-2", "m2")], name="m2"),
            "m3": FakeProvider(responses=[_resp("art-3", "m3")], name="m3"),
        },
        cost_meter=cm,
    )
    synthesizer = _StubSynthesizer()
    runtime = Runtime(
        supervisor,
        router,
        projector,
        worker,
        synthesizer,
        _registry("m1", "m2", "m3"),
        cm,
    )
    chunks: list[str] = []

    result = runtime.execute("build", on_text=chunks.append)

    assert result.status == "success"
    # Hanya marker fase sekuensial; tak ada teks worker (art-1/2/3) yang ter-stream.
    assert chunks == ["[plan]", "[synth]"]
    assert not any("art-" in c for c in chunks)


def test_execute_streams_workers_labeled_by_task_id() -> None:
    # on_worker_text(task_id, delta): tiap worker one-shot stream teksnya ter-label
    # task_id -> output PARALEL terurai per-task (bukan bercampur). Urutan bisa
    # bervariasi (paralel) -> banding sebagai set.
    cm = CostMeter()
    plan = _plan_diamond()
    supervisor = _StubSupervisor(plan)
    router = _StubRouter({"T1": "m1", "T2": "m2", "T3": "m3"})
    worker = Worker(
        providers={
            "m1": FakeProvider(responses=[_resp("art-1", "m1")], name="m1"),
            "m2": FakeProvider(responses=[_resp("art-2", "m2")], name="m2"),
            "m3": FakeProvider(responses=[_resp("art-3", "m3")], name="m3"),
        },
        cost_meter=cm,
    )
    runtime = Runtime(
        supervisor,
        router,
        _StubProjector(),
        worker,
        _StubSynthesizer(),
        _registry("m1", "m2", "m3"),
        cm,
    )
    events: list[tuple[str, str]] = []

    result = runtime.execute("build", on_worker_text=lambda tid, d: events.append((tid, d)))

    assert result.status == "success"
    assert set(events) == {("T1", "art-1"), ("T2", "art-2"), ("T3", "art-3")}


def test_execute_without_on_text_streams_nothing() -> None:
    # Nol regresi: tanpa on_text, plan/synth pakai complete (stub tak memancarkan
    # marker). Perilaku default tak berubah.
    cm = CostMeter()
    supervisor = _StubSupervisor(_plan_diamond())
    router = _StubRouter({"T1": "m1", "T2": "m2", "T3": "m3"})
    worker = Worker(
        providers={
            "m1": FakeProvider(responses=[_resp("a", "m1")], name="m1"),
            "m2": FakeProvider(responses=[_resp("a", "m2")], name="m2"),
            "m3": FakeProvider(responses=[_resp("a", "m3")], name="m3"),
        },
        cost_meter=cm,
    )
    runtime = Runtime(
        supervisor,
        router,
        _StubProjector(),
        worker,
        _StubSynthesizer(),
        _registry("m1", "m2", "m3"),
        cm,
    )

    result = runtime.execute("build")  # tanpa on_text
    assert result.status == "success"


def test_execute_fan_out_caps_concurrency() -> None:
    cm = CostMeter()
    # 3 task independen dalam SATU wave; fan_out=2 harus membatasi in-flight ke 2.
    plan = [
        Task(id="A", description="a", type="code", mode="one_shot"),
        Task(id="B", description="b", type="code", mode="one_shot"),
        Task(id="C", description="c", type="code", mode="one_shot"),
    ]
    supervisor = _StubSupervisor(plan)
    router = _StubRouter({"A": "m1", "B": "m2", "C": "m3"})
    projector = _StubProjector()
    probe = _ConcurrencyProbe("probe")
    worker = Worker(providers={"m1": probe, "m2": probe, "m3": probe}, cost_meter=cm)
    synthesizer = _StubSynthesizer()
    runtime = Runtime(
        supervisor,
        router,
        projector,
        worker,
        synthesizer,
        _registry("m1", "m2", "m3"),
        cm,
        fan_out=2,
    )

    result = runtime.execute("build")

    assert result.status == "success"
    assert probe.max_concurrent == 2  # Semaphore(fan_out) menahan yang ke-3


class _RaisingProvider:
    def __init__(self, name: str, err: Exception) -> None:
        self.name = name
        self._err = err
        self.calls = 0

    async def complete(self, req: CanonicalRequest) -> CanonicalResponse:
        self.calls += 1
        raise self._err


class _HangingProvider:
    def __init__(self, name: str) -> None:
        self.name = name
        self.calls = 0

    async def complete(self, req: CanonicalRequest) -> CanonicalResponse:
        self.calls += 1
        await asyncio.Event().wait()  # menggantung sampai dibatalkan oleh wait_for
        raise AssertionError("unreachable")  # pragma: no cover


def _single_task_runtime(
    cm: CostMeter,
    provider: object,
    *,
    model_id: str,
    projector: _StubProjector,
    max_retries: int = 2,
    call_timeout: float = 120.0,
) -> tuple[Runtime, _StubSynthesizer]:
    plan = [Task(id="T1", description="only", type="code", mode="one_shot")]
    supervisor = _StubSupervisor(plan)
    router = _StubRouter({"T1": model_id})
    worker = Worker(providers={model_id: provider}, cost_meter=cm)
    synthesizer = _StubSynthesizer()
    runtime = Runtime(
        supervisor,
        router,
        projector,
        worker,
        synthesizer,
        Registry([]),  # totals kosong pada kegagalan tunggal -> cost_usd == 0.0
        cm,
        max_retries=max_retries,
        call_timeout=call_timeout,
    )
    return runtime, synthesizer


def test_non_retryable_error_fails_without_retry() -> None:
    cm = CostMeter()
    projector = _StubProjector()
    failing = _RaisingProvider("m_fail", ProviderError("bad request", retryable=False, status=400))
    runtime, synthesizer = _single_task_runtime(cm, failing, model_id="m_fail", projector=projector)

    result = runtime.execute("do it")

    assert result.status == "failed"
    assert result.failed_task == "T1"
    assert result.final is None
    # Non-retryable => TEPAT satu panggilan provider (bukan 3x retry).
    assert failing.calls == 1
    assert synthesizer.calls == 0
    # Close-out tetap terisi di jalur GAGAL.
    assert result.usage_total == {}
    assert result.cost_usd == 0.0
    assert isinstance(result.duration_ms, int)
    assert result.duration_ms >= 0


def test_retryable_error_retries_then_fails_and_records_str_err(monkeypatch) -> None:
    slept: list[float] = []

    async def _fast_sleep(delay: float) -> None:
        slept.append(delay)  # rekam backoff, tanpa tidur nyata (test cepat)

    monkeypatch.setattr("volante.runtime.asyncio.sleep", _fast_sleep)

    cm = CostMeter()
    projector = _StubProjector()
    err = ProviderError("rate limited", retryable=True, status=429)
    failing = _RaisingProvider("m_flaky", err)
    runtime, _ = _single_task_runtime(
        cm, failing, model_id="m_flaky", projector=projector, max_retries=2
    )

    result = runtime.execute("do it")

    assert result.status == "failed"
    assert result.failed_task == "T1"
    # attempt 0..max_retries inklusif => max_retries + 1 = 3 percobaan.
    assert failing.calls == 3
    # Backoff antar percobaan (bukan setelah percobaan terakhir), eksponensial.
    assert len(slept) == 2
    assert slept[0] < slept[1]
    # str(err) tersimpan di entry status gagal.
    entries = projector.last_bb.entries()
    status_entries = [e for e in entries if e.kind == "status"]
    assert len(status_entries) == 1  # tak ada status "success"
    assert "rate limited" in status_entries[0].payload


def test_a_worker_that_used_up_its_time_is_not_started_again() -> None:
    """Three times 15 minutes, and three bills, for a model that writes without end."""
    cm = CostMeter()
    projector = _StubProjector()
    hanging = _HangingProvider("m_slow")
    runtime, _ = _single_task_runtime(
        cm, hanging, model_id="m_slow", projector=projector, call_timeout=0.01
    )

    result = runtime.execute("do it")

    assert result.status == "failed"
    assert result.failed_task == "T1"
    assert hanging.calls == 1


def test_unexpected_exception_is_recorded_not_raised() -> None:
    # Regresi A1: eksepsi TAK-terduga (bukan ProviderError/TimeoutError) dari sebuah
    # task TIDAK boleh lolos ke asyncio.gather (crash + sibling orphan). Harus jadi
    # status gagal tercatat + RunResult(status="failed"), bukan exception mentah.
    cm = CostMeter()
    projector = _StubProjector()
    boom = _RaisingProvider("m_boom", ValueError("kaboom"))
    runtime, synthesizer = _single_task_runtime(cm, boom, model_id="m_boom", projector=projector)

    result = runtime.execute("do it")  # tidak melempar

    assert result.status == "failed"
    assert result.failed_task == "T1"
    assert synthesizer.calls == 0
    # ValueError non-retryable -> satu panggilan (bukan retry).
    assert boom.calls == 1
    status_entries = [e for e in projector.last_bb.entries() if e.kind == "status"]
    assert len(status_entries) == 1
    assert "ValueError" in status_entries[0].payload
    assert "kaboom" in status_entries[0].payload


def test_unexpected_exception_in_wave_stops_and_preserves_sibling() -> None:
    # A1 dalam konteks wave: T2 melempar KeyError tak-terduga, T1 (sibling) sukses.
    # Run harus fail-fast dengan sibling tersimpan, tanpa exception lolos.
    cm = CostMeter()
    plan = _plan_diamond()
    supervisor = _StubSupervisor(plan)
    router = _StubRouter({"T1": "m1", "T2": "m_boom", "T3": "m3"})
    projector = _StubProjector()
    boom = _RaisingProvider("m_boom", KeyError("missing"))
    worker = Worker(
        providers={
            "m1": FakeProvider(responses=[_resp("art-1", "m1")], name="m1"),
            "m_boom": boom,
            "m3": FakeProvider(responses=[_resp("art-3", "m3")], name="m3"),
        },
        cost_meter=cm,
    )
    synthesizer = _StubSynthesizer()
    runtime = Runtime(
        supervisor,
        router,
        projector,
        worker,
        synthesizer,
        _registry("m1", "m2", "m3"),
        cm,
    )

    result = runtime.execute("build")

    assert result.status == "failed"
    assert result.failed_task == "T2"
    assert result.partial_artifacts == {"T1": "art-1"}
    assert synthesizer.calls == 0


def test_fail_fast_keeps_partial_artifacts_and_stops() -> None:
    cm = CostMeter()
    plan = _plan_diamond()
    supervisor = _StubSupervisor(plan)
    # T2 dirutekan ke provider gagal (non-retryable); T1 sukses di wave yang sama.
    router = _StubRouter({"T1": "m1", "T2": "m_fail", "T3": "m3"})
    projector = _StubProjector()
    failing = _RaisingProvider("m_fail", ProviderError("nope", retryable=False, status=400))
    worker = Worker(
        providers={
            "m1": FakeProvider(responses=[_resp("art-1", "m1")], name="m1"),
            "m_fail": failing,
            "m3": FakeProvider(responses=[_resp("art-3", "m3")], name="m3"),
        },
        cost_meter=cm,
    )
    synthesizer = _StubSynthesizer()
    runtime = Runtime(
        supervisor,
        router,
        projector,
        worker,
        synthesizer,
        _registry("m1", "m2", "m3"),
        cm,
        max_retries=2,
    )

    result = runtime.execute("build the thing")

    assert result.status == "failed"
    assert result.failed_task == "T2"
    assert result.final is None
    # T1 (sibling sukses) tersimpan; T2 gagal tanpa artifact; T3 (dependen) tak jalan.
    assert result.partial_artifacts == {"T1": "art-1"}
    assert "T3" not in result.partial_artifacts
    assert failing.calls == 1  # non-retryable, tanpa retry
    assert synthesizer.calls == 0
    # Biaya T1 tetap ter-meter; close-out jalur gagal merefleksikannya.
    assert set(result.usage_total) == {"m1"}
    assert result.cost_usd == pytest.approx(0.003)


def test_execute_splits_billed_and_credit_by_billing() -> None:
    # m1 = card (cash), m2 = plan_included (credit). _finalize memisah dua-ledger.
    cm = CostMeter()
    plan = [
        Task(id="T1", description="a", type="code", mode="one_shot"),
        Task(id="T2", description="b", type="code", mode="one_shot"),
    ]
    supervisor = _StubSupervisor(plan)
    router = _StubRouter({"T1": "m1", "T2": "m2"})
    worker = Worker(
        providers={
            "m1": FakeProvider(responses=[_resp("art-1", "m1")], name="m1"),
            "m2": FakeProvider(responses=[_resp("art-2", "m2")], name="m2"),
        },
        cost_meter=cm,
    )
    registry = Registry(
        [
            ModelInfo(
                id="m1",
                provider="fake",
                strengths={"coding"},
                context_window=100_000,
                max_output_tokens=4_096,
                supports_tools=False,
                cost_per_1k_in=0.001,
                cost_per_1k_out=0.002,
                tier=2,
                billing="card",
            ),
            ModelInfo(
                id="m2",
                provider="fake",
                strengths={"coding"},
                context_window=100_000,
                max_output_tokens=4_096,
                supports_tools=False,
                cost_per_1k_in=0.001,
                cost_per_1k_out=0.002,
                tier=4,
                billing="plan_included",
            ),
        ]
    )
    runtime = Runtime(
        supervisor, router, _StubProjector(), worker, _StubSynthesizer(), registry, cm
    )

    result = runtime.execute("build")

    assert result.status == "success"
    # Tiap model: 1000/1000*0.001 + 1000/1000*0.002 = 0.003.
    # m1 card -> billed; m2 plan_included -> credit.
    assert result.billed_usd == pytest.approx(0.003)
    assert result.credit_usd == pytest.approx(0.003)
    # Invariant: cost_usd == billed_usd + credit_usd.
    assert result.cost_usd == pytest.approx(result.billed_usd + result.credit_usd)
    assert result.cost_usd == pytest.approx(0.006)


class _QuotaProvider:
    def __init__(self, name: str) -> None:
        self.name = name
        self.calls = 0

    async def complete(self, req: CanonicalRequest) -> CanonicalResponse:
        self.calls += 1
        raise ProviderError("quota gone", retryable=False, quota_exhausted=True)


class _RecordingProvider:
    def __init__(self, name: str) -> None:
        self.name = name
        self.seen_max_tokens: list[int] = []

    async def complete(self, req: CanonicalRequest) -> CanonicalResponse:
        self.seen_max_tokens.append(req.max_tokens)
        return _resp("art-B", self.name)


class _RankRouter:
    def __init__(self, ranked: dict[str, list[str]]) -> None:
        self._ranked = ranked

    def route_ranked(self, task: Task) -> list[str]:
        return list(self._ranked[task.id])

    def route(self, task: Task) -> str:
        return self.route_ranked(task)[0]


def _sized_model(mid: str, ctx: int, max_out: int, *, billing: str = "card") -> ModelInfo:
    return ModelInfo(
        id=mid,
        provider="fake",
        strengths={"coding"},
        context_window=ctx,
        max_output_tokens=max_out,
        supports_tools=False,
        cost_per_1k_in=0.001,
        cost_per_1k_out=0.002,
        billing=billing,
    )


def test_reroute_quota_exhausted_tries_next_candidate_no_sleep(monkeypatch) -> None:
    slept: list[float] = []

    async def _fast_sleep(delay: float) -> None:
        slept.append(delay)  # rekam backoff tanpa tidur nyata

    monkeypatch.setattr("volante.runtime.asyncio.sleep", _fast_sleep)

    cm = CostMeter()
    plan = [Task(id="T1", description="only", type="code", mode="one_shot")]
    supervisor = _StubSupervisor(plan)
    router = _RankRouter({"T1": ["mA", "mB"]})
    # Projector NYATA: buktikan re-proyeksi per kandidat (req.max_tokens = max_output B).
    registry = Registry([_sized_model("mA", 200_000, 8_192), _sized_model("mB", 8_192, 2_048)])
    projector = Projector(registry)
    quota_a = _QuotaProvider("mA")
    recording_b = _RecordingProvider("mB")
    worker = Worker(providers={"mA": quota_a, "mB": recording_b}, cost_meter=cm)
    runtime = Runtime(supervisor, router, projector, worker, _StubSynthesizer(), registry, cm)

    result = runtime.execute("build")

    assert result.status == "success"
    assert result.partial_artifacts == {"T1": "art-B"}
    # A dicoba tepat sekali (quota non-retryable), lalu reroute ke B.
    assert quota_a.calls == 1
    # RE-PROYEKSI: req untuk B memakai max_output B (2048), bukan A (8192).
    assert recording_b.seen_max_tokens == [2_048]
    # Reroute quota TANPA sleep (Codex hard-pause: backoff detik-an percuma).
    assert slept == []


def test_a_worker_that_used_up_its_time_goes_to_the_next_model() -> None:
    cm = CostMeter()
    hanging, other = _HangingProvider("mA"), _RecordingProvider("mB")
    runtime = Runtime(
        _StubSupervisor([Task(id="T1", description="only", type="code", mode="one_shot")]),
        _RankRouter({"T1": ["mA", "mB"]}),
        _StubProjector(),
        Worker(providers={"mA": hanging, "mB": other}, cost_meter=cm),
        _StubSynthesizer(),
        _registry("mA", "mB"),
        cm,
        call_timeout=0.01,
    )

    result = runtime.execute("build")

    assert result.partial_artifacts == {"T1": "art-B"}
    assert hanging.calls == 1


def test_non_quota_error_fails_without_walking_candidates() -> None:
    cm = CostMeter()
    plan = [Task(id="T1", description="only", type="code", mode="one_shot")]
    supervisor = _StubSupervisor(plan)
    router = _RankRouter({"T1": ["mA", "mB"]})
    projector = _StubProjector()
    fail_a = _RaisingProvider("mA", ProviderError("bad request", retryable=False, status=400))
    recording_b = _RecordingProvider("mB")
    worker = Worker(providers={"mA": fail_a, "mB": recording_b}, cost_meter=cm)
    runtime = Runtime(
        supervisor,
        router,
        projector,
        worker,
        _StubSynthesizer(),
        _registry("mA", "mB"),
        cm,
    )

    result = runtime.execute("build")

    assert result.status == "failed"
    assert result.failed_task == "T1"
    # residu-1: galat non-retryable non-quota MENGGAGALKAN task -> B TAK dijalari.
    assert fail_a.calls == 1
    assert recording_b.seen_max_tokens == []
    statuses = [e for e in projector.last_bb.entries() if e.kind == "status"]
    assert len(statuses) == 1  # satu status "failed", tanpa entry "reroute"
    assert "failed" in statuses[0].payload


class _CountingProvider:
    def __init__(self, name: str) -> None:
        self.name = name
        self.calls = 0

    async def complete(self, req: CanonicalRequest) -> CanonicalResponse:
        self.calls += 1
        return _resp(f"art-{self.name}", self.name)


def _billed_model(mid: str, billing: str) -> ModelInfo:
    return ModelInfo(
        id=mid,
        provider="fake",
        strengths={"coding"},
        context_window=100_000,
        max_output_tokens=4_096,
        supports_tools=False,
        cost_per_1k_in=0.001,
        cost_per_1k_out=0.002,
        billing=billing,
    )


def test_subscription_guard_reroutes_to_direct_when_cap_reached(monkeypatch) -> None:
    monkeypatch.setenv("VOLANTE_MAX_SUBSCRIPTION_CALLS", "1")
    cm = CostMeter()
    # T2 depends on T1 -> sekuensial (hitungan cap deterministik, bukan race wave).
    plan = [
        Task(id="T1", description="one", type="code", mode="one_shot"),
        Task(id="T2", description="two", type="code", mode="one_shot", depends_on=["T1"]),
    ]
    supervisor = _StubSupervisor(plan)
    router = _RankRouter({"T1": ["mSub", "mDirect"], "T2": ["mSub", "mDirect"]})
    projector = _StubProjector()
    sub = _CountingProvider("mSub")
    direct = _CountingProvider("mDirect")
    worker = Worker(providers={"mSub": sub, "mDirect": direct}, cost_meter=cm)
    registry = Registry([_billed_model("mSub", "plan_included"), _billed_model("mDirect", "card")])
    runtime = Runtime(supervisor, router, projector, worker, _StubSynthesizer(), registry, cm)

    result = runtime.execute("build")

    assert result.status == "success"
    # cap=1: T1 pakai langganan (hitungan -> 1); T2 melewati cap -> reroute ke direct.
    assert sub.calls == 1
    assert direct.calls == 1
    # Hitungan cap tersurat sebagai status blackboard (di-surface ringkasan CLI).
    statuses = [e.payload for e in projector.last_bb.entries() if e.kind == "status"]
    assert any("subscription cap 1 reached" in s for s in statuses)


class _BoomAgenticWorker:
    """AgenticWorker pengganti yang MELEMPAR bila capability routing gagal."""

    async def run(self, req, model_id, tools, on_text=None):
        raise AssertionError("AgenticWorker must not be called without a capable model")


def test_agentic_task_fails_when_no_tool_capable_model() -> None:
    # A tool-requiring task must never silently become one-shot: doing so can
    # hallucinate execution/file/network results and report a false success.
    cm = CostMeter()
    plan = [Task(id="T1", description="write a brief", type="code", mode="agentic")]
    supervisor = _StubSupervisor(plan)
    registry = _registry("m1")  # _model(): supports_tools=False
    router = Router(registry)
    projector = _StubProjector()
    worker = Worker(
        providers={"m1": FakeProvider(responses=[_resp("art-1", "m1")], name="m1")},
        cost_meter=cm,
    )
    synthesizer = _StubSynthesizer()
    runtime = Runtime(
        supervisor,
        router,
        projector,
        worker,
        synthesizer,
        registry,
        cm,
        agentic_worker=_BoomAgenticWorker(),
    )

    result = runtime.execute("goal")

    assert result.status == "failed"
    assert result.failed_task == "T1"
    assert result.partial_artifacts == {}
    assert result.error_code == "capability_unavailable"
    assert "requires tool support" in (result.error_message or "")


class _FakeAgentic:
    """Salinan minimal dari test_runtime_agentic.py: catat pemanggilan, hasil skrip."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    async def run(self, req, model_id, tools, on_text=None):
        self.seen.append(req.task_id)
        return AgenticResult(
            final_text=f"done:{req.task_id}",
            usage_total={model_id: Usage(prompt_tokens=10, completion_tokens=4)},
            turns=[TurnRecord(0, "final", f"done:{req.task_id}", Usage(3, 2), model_id)],
        )


def test_agentic_task_runs_agentic_when_tool_capable_model_present() -> None:
    # Regresi: quando ADA model tool-capable, agentic task tetap lewat _run_agentic
    # normal (TANPA degradasi) — Router.route_ranked(needs_tools=True) berhasil.
    cm = CostMeter()
    plan = [Task(id="T1", description="write a brief", type="code", mode="agentic")]
    supervisor = _StubSupervisor(plan)
    registry = Registry(
        [
            ModelInfo(
                id="m1",
                provider="fake",
                strengths={"coding"},
                context_window=100_000,
                max_output_tokens=4_096,
                supports_tools=True,
                cost_per_1k_in=0.001,
                cost_per_1k_out=0.002,
            )
        ]
    )
    router = Router(registry)
    projector = _StubProjector()
    worker = Worker(
        providers={"m1": FakeProvider(responses=[_resp("art-1", "m1")], name="m1")},
        cost_meter=cm,
    )
    synthesizer = _StubSynthesizer()
    agentic = _FakeAgentic()
    runtime = Runtime(
        supervisor,
        router,
        projector,
        worker,
        synthesizer,
        registry,
        cm,
        agentic_worker=agentic,
        sandbox_factory=lambda ws: ws,  # _FakeAgentic tak pakai sandbox
    )

    result = runtime.execute("goal")

    assert result.status == "success"
    assert agentic.seen == ["T1"]  # AgenticWorker DIPANGGIL (bukan degradasi)
    assert result.partial_artifacts == {"T1": "done:T1"}


def test_subscription_cap_counts_dispatch_even_when_call_fails(monkeypatch) -> None:
    # Kontrak (line 361): "Each subscription-billed worker CALL increments it" -> hitung
    # pada DISPATCH, bukan hanya sukses. Kalau tidak, dispatch yang gagal/quota_exhausted
    # tak pernah terhitung dan cap bisa dilewati oleh MORE real interactive calls than cap.
    monkeypatch.setenv("VOLANTE_MAX_SUBSCRIPTION_CALLS", "1")
    cm = CostMeter()
    plan = [
        Task(id="T1", description="one", type="code", mode="one_shot"),
        Task(id="T2", description="two", type="code", mode="one_shot", depends_on=["T1"]),
    ]
    supervisor = _StubSupervisor(plan)
    router = _RankRouter({"T1": ["mSub", "mDirect"], "T2": ["mSub", "mDirect"]})
    projector = _StubProjector()
    # T1's mSub dispatch FAILS (quota_exhausted) -> reroutes to mDirect. Under the old
    # success-only counting, this failed dispatch never increments the counter, so T2
    # would dispatch to mSub AGAIN (real call) -- undermining the cap's whole purpose.
    sub = _RaisingProvider(
        "mSub", ProviderError("quota gone", retryable=False, quota_exhausted=True)
    )
    direct = _CountingProvider("mDirect")
    worker = Worker(providers={"mSub": sub, "mDirect": direct}, cost_meter=cm)
    registry = Registry([_billed_model("mSub", "plan_included"), _billed_model("mDirect", "card")])
    runtime = Runtime(supervisor, router, projector, worker, _StubSynthesizer(), registry, cm)

    result = runtime.execute("build")

    assert result.status == "success"
    # T1 dispatches mSub exactly once (counts toward cap even though it FAILED);
    # T2's mSub must be SKIPPED entirely (cap already reached at dispatch-time) ->
    # sub.calls stays at 1, never called a second time for T2.
    assert sub.calls == 1
    # Both T1 (post-failure reroute) and T2 (capped-skip reroute) land on mDirect.
    assert direct.calls == 2
    statuses = [e.payload for e in projector.last_bb.entries() if e.kind == "status"]
    assert any("subscription cap 1 reached" in s for s in statuses)

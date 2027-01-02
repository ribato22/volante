from __future__ import annotations

import pytest

from volante.blackboard import Blackboard
from volante.cost import CostMeter
from volante.projector import PHASE_MAX_OUTPUT_TOKENS
from volante.providers.base import IncompleteOutputError, ProviderError
from volante.providers.fake import FakeProvider
from volante.synthesizer import Synthesizer
from volante.types import (
    CanonicalRequest,
    CanonicalResponse,
    Entry,
    Task,
    TextBlock,
    Usage,
)


def _resp(
    s: str,
    *,
    prompt: int = 1,
    completion: int = 1,
    estimated: bool = False,
    cost_usd: float | None = None,
    stop_reason: str = "end_turn",
) -> CanonicalResponse:
    return CanonicalResponse(
        content=[TextBlock(text=s)],
        usage=Usage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            estimated=estimated,
        ),
        model="m",
        stop_reason=stop_reason,
        latency_ms=1,
        cost_usd=cost_usd,
    )


def _bb_with_artifacts() -> Blackboard:
    plan = [
        Task(id="t1", description="research topic", type="research", mode="one_shot"),
        Task(id="t2", description="draft section", type="write", mode="one_shot"),
    ]
    bb = Blackboard(goal="Write a report", plan=plan)
    bb.append(
        Entry(
            run_id="r1",
            task_id="t1",
            attempt=0,
            kind="artifact",
            payload="FACT-ONE",
            model_id="m",
            usage=Usage(prompt_tokens=1, completion_tokens=1),
            timestamp=0.0,
        )
    )
    bb.append(
        Entry(
            run_id="r1",
            task_id="t2",
            attempt=0,
            kind="artifact",
            payload="DRAFT-TWO",
            model_id="m",
            usage=Usage(prompt_tokens=1, completion_tokens=1),
            timestamp=1.0,
        )
    )
    return bb


class _CapturingProvider:
    """Test double lokal yang merekam request terakhir (memenuhi LLMProvider Protocol)."""

    name = "capture"

    def __init__(self, resp: CanonicalResponse) -> None:
        self._resp = resp
        self.last_req: CanonicalRequest | None = None

    async def complete(self, req: CanonicalRequest) -> CanonicalResponse:
        self.last_req = req
        return self._resp


# --- Kontrak dasar dipertahankan ---


async def test_synthesize_returns_provider_text() -> None:
    meter = CostMeter()
    provider = FakeProvider(responses=[_resp("FINAL-REPORT")])
    synth = Synthesizer(provider=provider, model_id="synth-model", cost_meter=meter)
    bb = _bb_with_artifacts()

    out = await synth.synthesize("Write a report", bb)

    assert out == "FINAL-REPORT"


@pytest.mark.parametrize("stop_reason", ["max_tokens", "content_filter"])
async def test_synthesize_rejects_incomplete_output_after_metering(
    stop_reason: str,
) -> None:
    meter = CostMeter()
    provider = FakeProvider(
        responses=[
            _resp(
                "PARTIAL",
                prompt=5,
                completion=13,
                stop_reason=stop_reason,
            )
        ]
    )
    synth = Synthesizer(provider=provider, model_id="synth-model", cost_meter=meter)

    with pytest.raises(IncompleteOutputError) as exc_info:
        await synth.synthesize("Write a report", _bb_with_artifacts())

    assert exc_info.value.phase == "synthesis"
    assert exc_info.value.stop_reason == stop_reason
    assert meter.totals()["synth-model"] == Usage(5, 13)


async def test_synthesize_prompt_includes_goal_and_artifacts() -> None:
    meter = CostMeter()
    provider = _CapturingProvider(_resp("ok"))
    synth = Synthesizer(provider=provider, model_id="synth-model", cost_meter=meter)
    bb = _bb_with_artifacts()

    await synth.synthesize("Write a report", bb)

    assert provider.last_req is not None
    prompt = provider.last_req.messages[-1].content[0].text
    assert "Write a report" in prompt
    assert "FACT-ONE" in prompt
    assert "DRAFT-TWO" in prompt


async def test_the_instruction_does_not_sit_beside_the_artifacts_it_governs() -> None:
    # Artifacts are worker output, and a worker's text can come from a fetched page,
    # a read file or a tool result. Concatenating "combine these results" and that
    # content into ONE user turn gives an injected instruction the same standing as
    # the real one. Synthesis holds no tools, so the worst case is a corrupted final
    # answer rather than an action — worth separating anyway, since it costs nothing.
    provider = _CapturingProvider(_resp("ok"))
    synth = Synthesizer(provider=provider, model_id="synth-model", cost_meter=CostMeter())

    await synth.synthesize("Write a report", _bb_with_artifacts())

    assert provider.last_req is not None
    roles = [m.role for m in provider.last_req.messages]
    assert roles == ["system", "user"]
    system = provider.last_req.messages[0].content[0].text
    user = provider.last_req.messages[1].content[0].text
    assert "Combine them" in system
    assert "FACT-ONE" not in system, "artifact content leaked into the instruction turn"
    assert "FACT-ONE" in user


async def test_the_instruction_says_the_artifacts_are_data() -> None:
    # Naming the boundary is the only mitigation available at this layer: there is no
    # unforgeable delimiter, and a determined injection can still persuade a model.
    # Saying nothing at all leaves the model no reason to treat the two differently.
    provider = _CapturingProvider(_resp("ok"))
    synth = Synthesizer(provider=provider, model_id="synth-model", cost_meter=CostMeter())

    await synth.synthesize("Write a report", _bb_with_artifacts())

    assert provider.last_req is not None
    system = provider.last_req.messages[0].content[0].text.lower()
    assert "data" in system
    assert "instruction" in system


async def test_synthesize_handles_empty_artifacts() -> None:
    meter = CostMeter()
    provider = FakeProvider(responses=[_resp("EMPTY-FINAL")])
    synth = Synthesizer(provider=provider, model_id="synth-model", cost_meter=meter)
    bb = Blackboard(goal="Nothing done", plan=[])

    out = await synth.synthesize("Nothing done", bb)

    assert out == "EMPTY-FINAL"


# --- PATCH v2.1: injeksi CostMeter ---


async def test_synthesize_records_usage_keyed_by_model_id() -> None:
    meter = CostMeter()
    provider = FakeProvider(responses=[_resp("FINAL", prompt=9, completion=6)])
    synth = Synthesizer(provider=provider, model_id="synth-model", cost_meter=meter)
    bb = _bb_with_artifacts()

    await synth.synthesize("Write a report", bb)

    totals = meter.totals()
    assert set(totals) == {"synth-model"}
    assert totals["synth-model"].prompt_tokens == 9
    assert totals["synth-model"].completion_tokens == 6


async def test_synthesize_forwards_provider_authoritative_cost() -> None:
    meter = CostMeter()
    provider = FakeProvider(responses=[_resp("FINAL", cost_usd=0.456)])
    synth = Synthesizer(provider=provider, model_id="synth-model", cost_meter=meter)

    await synth.synthesize("Write a report", _bb_with_artifacts())

    assert meter._direct["synth-model"]["usd"] == 0.456


async def test_synthesize_streams_when_on_text_given() -> None:
    meter = CostMeter()
    provider = FakeProvider(responses=[_resp("FINAL-REPORT", completion=6)])
    synth = Synthesizer(provider=provider, model_id="synth-model", cost_meter=meter)
    bb = _bb_with_artifacts()
    chunks: list[str] = []

    out = await synth.synthesize("Write a report", bb, on_text=chunks.append)

    assert out == "FINAL-REPORT"
    assert "".join(chunks) == "FINAL-REPORT"  # teks sintesis ter-stream
    assert meter.totals()["synth-model"].completion_tokens == 6  # cost tetap tercatat


async def test_synthesize_propagates_estimated_flag() -> None:
    meter = CostMeter()
    provider = FakeProvider(responses=[_resp("FINAL", estimated=True)])
    synth = Synthesizer(provider=provider, model_id="synth-model", cost_meter=meter)
    bb = _bb_with_artifacts()

    assert meter.has_estimated() is False
    await synth.synthesize("Write a report", bb)
    assert meter.has_estimated() is True


async def test_synthesis_prompt_is_bounded_by_selected_model_context() -> None:
    meter = CostMeter()
    provider = _CapturingProvider(_resp("bounded"))
    synth = Synthesizer(provider=provider, model_id="synth-model", cost_meter=meter)
    synth.set_model_limits(context_window=200, max_output_tokens=40)
    bb = _bb_with_artifacts()
    bb.append(
        Entry(
            run_id="r1",
            task_id="t1",
            attempt=1,
            kind="artifact",
            payload="HEAD-" + ("X" * 20_000) + "-TAIL",
            model_id="m",
            usage=None,
            timestamp=2.0,
        )
    )

    await synth.synthesize("G" * 10_000, bb)

    assert provider.last_req is not None
    # The instruction now travels as a system message, but it is still context: the
    # budget covers what is SENT, not what sits in one particular turn.
    sent = sum(len(m.content[0].text) for m in provider.last_req.messages)
    # (200 - 40) * 0.85 * 4 = 544 conservative input characters.
    assert sent <= 544
    assert provider.last_req.max_tokens == 40
    assert provider.last_req.context_window == 200


async def test_synthesizer_call_gate_runs_immediately_before_provider() -> None:
    meter = CostMeter()
    provider = _CapturingProvider(_resp("ok"))
    synth = Synthesizer(provider=provider, model_id="synth-model", cost_meter=meter)
    calls: list[str] = []
    synth.set_call_gate(calls.append)

    await synth.synthesize("Write a report", _bb_with_artifacts())

    assert calls == ["synth-model"]


# --- the output budget has to fit the work, not just the summary ------------- #
# A ceiling is needed: with the real 128k output caps in the registry, half of a 1M
# window left the model's own limit as the only bound, and a NON-STREAMING synthesis
# could be asked for 128k tokens — crossing the client timeout after the tokens were
# generated and billed.
#
# 2048 was too low a ceiling twice over. It kept the final answer under ~2048 tokens
# however much work the workers did, and a model that thinks first spends it before
# writing a word.


def _bb_with(payloads: list[str]) -> Blackboard:
    plan = [
        Task(id=f"t{i}", description="d", type="code", mode="one_shot")
        for i, _ in enumerate(payloads)
    ]
    bb = Blackboard(goal="assemble it", plan=plan)
    for i, payload in enumerate(payloads):
        bb.append(
            Entry(
                run_id="r1",
                task_id=f"t{i}",
                attempt=0,
                kind="artifact",
                payload=payload,
                model_id="m",
                usage=None,
                timestamp=float(i),
            )
        )
    return bb


def _budget(bb: Blackboard, *, context_window=200_000, max_output_tokens=64_000) -> int:
    synth = Synthesizer(
        provider=_CapturingProvider(_resp("x")), model_id="m", cost_meter=CostMeter()
    )
    synth.set_model_limits(context_window=context_window, max_output_tokens=max_output_tokens)
    return synth._build_prompt("assemble it", bb)[2]


async def test_a_short_answer_still_leaves_room_to_think() -> None:
    # The artifacts are small, but thinking counts toward the same limit, and a model at
    # its highest effort spends many thousands of tokens on it before the first word.
    assert _budget(_bb_with(["a short finding", "another one"])) == PHASE_MAX_OUTPUT_TOKENS


async def test_artifacts_too_large_to_carry_raise_the_budget() -> None:
    # 60k characters of worker output cannot be reassembled inside ~8k characters,
    # so the ceiling was deciding the answer's shape before the model saw it.
    big = _bb_with(["x" * 20_000, "y" * 20_000, "z" * 20_000])

    assert _budget(big) > 2048


async def test_the_budget_is_still_bounded_well_below_the_model_ceiling() -> None:
    # The original guard's reason survives: a synthesis must not be able to ask for the
    # model's full 64k/128k output and blow the synthesis timeout after generating and
    # billing every token.
    enormous = _bb_with(["x" * 400_000])

    assert _budget(enormous) <= PHASE_MAX_OUTPUT_TOKENS < 64_000


async def test_a_small_model_output_cap_still_wins() -> None:
    # A model that cannot emit more than 1000 tokens is never asked for more,
    # however much there is to assemble.
    big = _bb_with(["x" * 60_000])

    assert _budget(big, context_window=32_000, max_output_tokens=1000) == 1000


async def test_file_layout_rule_is_sent_on_a_realistic_model() -> None:
    """The rule that stops a README being crammed into the python block.

    Measured: without it, a quarter of runs produced a module that does not parse
    because the model appended the README inside the same fence — once as raw prose,
    once inside a `\"\"\"` it never closed.
    """
    provider = _CapturingProvider(_resp("ok"))
    synth = Synthesizer(provider, "m", CostMeter())
    synth.set_model_limits(context_window=128_000, max_output_tokens=4_096)
    bb = Blackboard("goal", [])
    bb.append(
        Entry(
            run_id="r",
            task_id="t",
            attempt=0,
            kind="artifact",
            payload="def f(): pass",
            model_id="m",
            usage=None,
            timestamp=1.0,
        )
    )

    await synth.synthesize("write a module, tests and a README", bb)

    system = provider.last_req.messages[0].content[0].text
    assert "ONLY that file's contents" in system
    assert "never put prose" in system


async def test_file_layout_rule_is_dropped_when_it_would_crowd_out_the_evidence() -> None:
    """A few-hundred-character context cannot emit multi-file output anyway.

    Spending a quarter of that window on layout instructions would displace the
    artifacts the synthesis exists to combine, which is a worse trade than the
    failure the rule prevents.
    """
    provider = _CapturingProvider(_resp("ok"))
    synth = Synthesizer(provider, "m", CostMeter())
    synth.set_model_limits(context_window=200, max_output_tokens=40)
    bb = Blackboard("goal", [])
    bb.append(
        Entry(
            run_id="r",
            task_id="t",
            attempt=0,
            kind="artifact",
            payload="x",
            model_id="m",
            usage=None,
            timestamp=1.0,
        )
    )

    await synth.synthesize("goal", bb)

    system = provider.last_req.messages[0].content[0].text
    assert "ONLY that file's contents" not in system


class _SequenceProvider:
    """Returns queued answers in order, recording how many calls it took."""

    name = "seq"

    def __init__(self, answers: list[str | Exception]) -> None:
        self._answers = list(answers)
        self.calls = 0

    async def complete(self, req: CanonicalRequest) -> CanonicalResponse:
        self.calls += 1
        answer = self._answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return _resp(answer)


_BROKEN = '```python\ndef f():\n    return 1\n\nREADME = """\n# docs\n```\n'
_GOOD = "```python\ndef f():\n    return 1\n```\n\n```markdown\n# docs\n```\n"


async def _synthesize_with(answers: list[str | Exception]) -> tuple[str, int]:
    provider = _SequenceProvider(answers)
    synth = Synthesizer(provider, "m", CostMeter())
    synth.set_model_limits(context_window=128_000, max_output_tokens=4_096)
    return await synth.synthesize("goal", _bb_with_artifacts()), provider.calls


async def test_an_unparsable_python_block_is_retried_once() -> None:
    """A block the model TAGGED python must actually be Python.

    Measured with the layout rule already in place: 1 run in 8 still emitted a
    ```python block that does not parse, usually a README appended inside it. Nothing
    downstream recovers that, and it stays invisible until someone runs the file.
    """
    final, calls = await _synthesize_with([_BROKEN, _GOOD])

    assert calls == 2
    assert "```markdown" in final


async def test_a_valid_answer_costs_no_extra_call() -> None:
    """The check is free when the model was honest — no second call on the happy path."""
    final, calls = await _synthesize_with([_GOOD])

    assert calls == 1
    assert final == _GOOD


async def test_a_still_broken_retry_never_returns_something_worse() -> None:
    """One retry, not a loop, and the retry may only IMPROVE the answer.

    A persistently broken model costs exactly one extra call, and the caller gets the
    first answer rather than whatever the second attempt degraded into.
    """
    second = "```python\nstill broken(\n```\n"
    final, calls = await _synthesize_with([_BROKEN, second])

    assert calls == 2
    assert final == _BROKEN


async def test_a_correction_that_fails_does_not_cost_the_first_answer() -> None:
    """It ended the synthesis, and the answer that was already there was lost with it."""
    final, calls = await _synthesize_with([_BROKEN, ProviderError("overloaded", retryable=True)])

    assert (final, calls) == (_BROKEN, 2)


async def test_a_non_python_answer_is_never_syntax_checked() -> None:
    """Volante is not Python-specific; only a fence the model tagged is a claim."""
    prose = "Here is the plan:\n\n```text\nnot python at all (((\n```\n"
    final, calls = await _synthesize_with([prose])

    assert calls == 1
    assert final == prose

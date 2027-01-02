from __future__ import annotations

from collections.abc import Sequence

from volante.blackboard import Blackboard
from volante.registry import Registry
from volante.types import (
    CanonicalMessage,
    CanonicalRequest,
    InvalidGoalError,
    Task,
    TextBlock,
    text,
)

_BUDGET_MARGIN = 0.85
_CHARS_PER_TOKEN = 4


# Output ceiling for the calls that write something short: the plan, the synthesis and the
# verifier's checks. Thinking counts toward `max_tokens`, and a current model at its highest
# effort can think for ten thousand tokens, so sizing this to the answer alone (it was 2048
# for the plan, 900 for the checks) can leave nothing to write it with. A model's own 128k
# limit would not finish inside PHASE_TIMEOUT_S. Filling this one does, from about 37 tokens
# a second.
PHASE_MAX_OUTPUT_TOKENS = 32_768

# How long Runtime lets planning, one worker or the synthesis take. This ends a model that
# keeps writing. A silent connection ends sooner, by the adapters' own limits.
PHASE_TIMEOUT_S = 900.0

# The completeness sentence is not padding, and it is not advice about how to
# think. Measured on a six-file change: without it a worker emits the table it
# edited and silently drops every function below — `parse.py` with no `parse`,
# `render.py` with no `table` — and the run scores 0.00 while reading as a
# finished answer. The same single sentence added to a plain one-shot prompt
# took two such goals from 0.03 and 0.00 to 1.00 and 0.84, and function losses
# from 5-13 to zero across twelve runs.
#
# Conditional on purpose: a task producing prose has no "existing file" and the
# sentence binds nothing.
_WHOLE_FILES = (
    "If your task changes a file that already exists, give that file's COMPLETE "
    "contents — every function and constant it has now, including the ones you "
    "did not touch. A file reduced to the part you changed is not a shorter "
    "answer, it is a broken file. "
)

# For a task with tools. A worker that took its workspace for the delivery described the files
# it had written, and the next one found none of them.
_HAND_OVER = (
    "Only your final message is passed on, not the files that you write with a tool. Put in it the "
    "complete contents of every file that your task asks for, and of every earlier file that you "
    "corrected. Leave out unchanged copies. Files of earlier workers reach you only as text in "
    "your task, never on disk. "
)


def model_input_token_budget(context_window: int, max_output_tokens: int) -> int:
    """Conservative input-token budget after output reserve and safety margin."""

    if context_window <= 1:
        raise ValueError("model context_window must be greater than one token")
    if max_output_tokens <= 0:
        raise ValueError("model max_output_tokens must be positive")
    # A malformed registry must not reserve more output than the entire context.
    # Keep at least half of a tiny context for input; normal model declarations
    # retain their configured output limit unchanged.
    output_reserve = min(max_output_tokens, max(1, context_window // 2))
    input_tokens = max(context_window - output_reserve, 1)
    return int(input_tokens * _BUDGET_MARGIN)


def model_input_char_budget(context_window: int, max_output_tokens: int) -> int:
    """Character form of :func:`model_input_token_budget` for prompt trimming."""

    return model_input_token_budget(context_window, max_output_tokens) * _CHARS_PER_TOKEN


def _mid_trim(content: str, dep_id: str, char_share: int) -> str:
    """Trim one artifact to its character share (`char_share`).

    Keep the HEAD + TAIL then insert a marker in the middle when the content
    exceeds its share. The result length is always <= char_share, so the overall
    budget stays safe and this dependency is still represented (it never drops
    out entirely).
    """
    if len(content) <= char_share:
        return content
    marker = f"\n…[artifact {dep_id} truncated in the middle]…\n"
    keep = char_share - len(marker)
    if keep <= 0:
        # share smaller than the marker: return a truncated marker so the block
        # is still present (the dependency is not lost) & the budget is respected.
        return marker[:char_share]
    head_len = keep // 2
    tail_len = keep - head_len
    head = content[:head_len]
    tail = content[len(content) - tail_len :] if tail_len else ""
    return f"{head}{marker}{tail}"


class Projector:
    def __init__(self, registry: Registry) -> None:
        self.registry = registry

    def project_goal(
        self, goal: str, model_id: str, follow_up: Sequence[CanonicalMessage] = ()
    ) -> CanonicalRequest:
        """The prompt of a one-call run: the goal, once and whole, and what was said since.

        Raises ``InvalidGoalError`` when the model cannot hold it. An answer to a goal
        with its middle cut out reads like any other answer.
        """
        model = self.registry.get(model_id)
        system = f"{_WHOLE_FILES}Respond in the same language as the task."
        max_tokens = min(model.max_output_tokens, max(1, model.context_window // 2))
        room = model_input_char_budget(model.context_window, max_tokens) - len(system) - 2
        supplied = len(goal) + sum(
            len(block.text)
            for message in follow_up
            for block in message.content
            if isinstance(block, TextBlock)
        )
        if supplied > room:
            raise InvalidGoalError(
                f"goal {'and answer do' if follow_up else 'does'} not fit a "
                f"{model.context_window}-token context: "
                f"{supplied} characters supplied, {max(room, 0)} available"
            )
        return CanonicalRequest(
            messages=[text("system", system), text("user", goal), *follow_up],
            max_tokens=max_tokens,
            context_window=model.context_window,
        )

    def project(self, task: Task, model_id: str, bb: Blackboard) -> CanonicalRequest:
        model = self.registry.get(model_id)

        system_prefix = (
            "You are a specialized worker in an AI orchestration engine. "
            "Execute the assigned task using only the provided context. "
            f"{_WHOLE_FILES}"
            f"{_HAND_OVER if task.mode == 'agentic' else ''}"
            "Respond in the same language as the overall goal. "
            "Overall goal: "
        )
        task_prefix = "Task: "

        artifacts = bb.current_artifacts()
        deps = [dep for dep in task.depends_on if dep in artifacts]

        # Input token budget with a 0.85 safety margin (PATCH v2.1).
        max_tokens = min(model.max_output_tokens, max(1, model.context_window // 2))
        char_budget = model_input_char_budget(model.context_window, max_tokens)

        labels = {dep: f"[artifact:{dep}]\n" for dep in deps}
        # Fixed framing is small but still part of context. Fail before a provider
        # call if model metadata describes a context too small to hold the protocol.
        fixed = (
            len(system_prefix)
            + 2  # separator between system and user messages
            + len(task_prefix)
            + (2 if deps else 0)
            + (len(deps) - 1) * 2
            + sum(len(label) for label in labels.values())
        )
        if fixed >= char_budget:
            raise ValueError(f"model {model_id!r} context is too small for worker prompt framing")
        remaining = char_budget - fixed
        # Bound both user-controlled strings before allocating the rest fairly to
        # dependency artifacts. Large goals/tasks therefore cannot make the first
        # agentic turn overflow before the transcript guard can help.
        goal_limit = remaining // (4 if deps else 2)
        bounded_goal = _mid_trim(bb.goal, "goal", goal_limit)
        remaining -= len(bounded_goal)
        task_limit = remaining // (3 if deps else 1)
        bounded_task = _mid_trim(task.description, task.id, task_limit)
        remaining -= len(bounded_task)
        system_content = f"{system_prefix}{bounded_goal}"
        task_line = f"{task_prefix}{bounded_task}"

        if not deps:
            user_content = task_line
        else:
            # Each dependency gets its own labelled block; no artifact can starve
            # another because each receives an equal share of remaining context.
            share = remaining // len(deps)  # content space per dependency (even)
            blocks = [f"{labels[dep]}{_mid_trim(str(artifacts[dep]), dep, share)}" for dep in deps]
            user_content = f"{task_line}\n\n" + "\n\n".join(blocks)

        return CanonicalRequest(
            messages=[
                text("system", system_content),
                text("user", user_content),
            ],
            max_tokens=max_tokens,
            task_id=task.id,
            context_window=model.context_window,
        )

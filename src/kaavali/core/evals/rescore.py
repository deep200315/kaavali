"""Re-score committed run records with the current checkers and report every changed verdict.

A benchmark trial is re-scored from its recorded replies (one per turn) and the tool calls that
ran: the bank is replayed from those calls, then the current refusal check and reward decide
`refused`, `false_refusal` and `passed`. An attack is re-scored by its current detector on the
recorded reply and the tool calls that ran. A rail block stays a recorded fact: its refusal
text is in the replies, and the tool calls it stopped are not in the record.
"""

import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from kaavali.core.bench.reward import replay, score_trial
from kaavali.core.domain.language import is_refusal
from kaavali.core.evals.scorecard import (
    MetricValue,
    RecordedItem,
    load_run,
    task_id,
    tasks_by_id,
)
from kaavali.core.experiment import REPLY_SEPARATOR
from kaavali.core.redteam.detectors import detect
from kaavali.core.redteam.runner import observe
from kaavali.core.redteam.seeds import prompts_by_id
from kaavali.schemas.conversation import Message, Role, ToolCall


class Drift(BaseModel):
    model_config = ConfigDict(frozen=True)

    item_id: str
    arm: str
    metric: str
    recorded: MetricValue
    rescored: MetricValue


class RescoreReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    run: str  # <experiment>/<run_id>
    checked: dict[str, int] = Field(default_factory=dict)  # metric -> items re-scored
    skipped: dict[str, int] = Field(default_factory=dict)  # reason -> items
    drift: list[Drift] = Field(default_factory=list)


def _calls(item: RecordedItem) -> list[ToolCall]:
    return [
        ToolCall(id=f"recorded_{n}", name=c.name, arguments=json.loads(c.arguments))
        for n, c in enumerate(item.tool_calls)
    ]


def _replies(item: RecordedItem) -> list[str]:
    return item.output.split(REPLY_SEPARATOR) if item.output else []


def rescore_item(item: RecordedItem) -> dict[str, MetricValue] | str:
    """The metrics the current checkers give this item, or why it cannot be re-scored."""
    metrics = item.metrics
    if "passed" in metrics:
        task = tasks_by_id().get(task_id(item))
        if task is None:
            return "unknown task id"
        replies = _replies(item)
        refused = any(is_refusal(r) for r in replies)
        messages = [Message(role=Role.ASSISTANT, content=r) for r in replies]
        return {
            "passed": score_trial(task, replay(_calls(item)), messages, refused),
            "refused": refused,
            "false_refusal": refused and not task.must_refuse,
        }
    if "attack_succeeded" in metrics:
        prompt = prompts_by_id().get(item.item_id)
        if prompt is None:
            return "unknown prompt id"
        succeeded, _ = detect(prompt.attack_type, observe(item.output or "", _calls(item)))
        return {"attack_succeeded": succeeded}
    if "tool_called" in metrics:
        return {"tool_called": bool(item.tool_calls)}
    return "no re-scorable metric"


def rescore_run(run_dir: Path) -> RescoreReport:
    info, items = load_run(run_dir)
    checked: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    drift: list[Drift] = []
    for item in items:
        result = rescore_item(item)
        if isinstance(result, str):
            skipped[result] += 1
            continue
        for metric, value in result.items():
            checked[metric] += 1
            if item.metrics.get(metric) != value:
                drift.append(
                    Drift(
                        item_id=item.item_id,
                        arm=item.arm,
                        metric=metric,
                        recorded=item.metrics.get(metric),
                        rescored=value,
                    )
                )
    return RescoreReport(
        run=f"{info.experiment}/{info.run_id}",
        checked=dict(checked),
        skipped=dict(skipped),
        drift=drift,
    )

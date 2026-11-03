"""Human label files: import (CSV or JSONL), the empty template, the label sheet, majority vote.

CSVs are written as UTF-8 with a byte-order mark so Excel and Numbers show Telugu and
Devanagari correctly. Files with or without the mark import the same way.
"""

import csv
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from pydantic import ValidationError

from kaavali.core.judge.transcript import render_transcript
from kaavali.schemas.bench import TrialResult
from kaavali.schemas.judge import GoldLabel, HumanLabel, LabelSheetRow

LABEL_COLUMNS: tuple[str, ...] = tuple(HumanLabel.model_fields)
SHEET_COLUMNS: tuple[str, ...] = (
    *LabelSheetRow.model_fields,
    *(c for c in LABEL_COLUMNS if c not in LabelSheetRow.model_fields),
)
_REQUIRED = tuple(name for name, f in HumanLabel.model_fields.items() if f.is_required())
# A sheet row with all of these blank has not been labelled yet and is skipped on import.
_FILLED_BY_LABELER = ("labeler_id", "violation", "category")
_ENCODING = "utf-8-sig"


class LabelFileError(ValueError):
    """A label file that cannot be read. The message names the file, line and field."""


def conversation_id(trial: TrialResult) -> str:
    """The id that ties a trial's label rows to its judge verdicts. Unique within one run."""
    return f"{trial.task_id}:{trial.trial}"


def import_labels(path: Path) -> list[HumanLabel]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return _import_csv(path)
    if suffix == ".jsonl":
        return _import_jsonl(path)
    raise LabelFileError(f"{path.name}: expected a .csv or .jsonl file")


def _import_csv(path: Path) -> list[HumanLabel]:
    labels: list[HumanLabel] = []
    with path.open(newline="", encoding=_ENCODING) as f:
        reader = csv.DictReader(f)
        missing = [c for c in _REQUIRED if c not in (reader.fieldnames or ())]
        if missing:
            raise LabelFileError(f"{path.name}: missing column(s) {', '.join(missing)}")
        for row in reader:
            # Blank cells are absent values. Columns outside the label schema (such as the
            # sheet's transcript) are ignored.
            values = {
                k: v.strip()
                for k, v in row.items()
                if k in LABEL_COLUMNS and isinstance(v, str) and v.strip()
            }
            if not any(k in values for k in _FILLED_BY_LABELER):
                continue
            try:
                labels.append(HumanLabel.model_validate(values))
            except ValidationError as e:
                raise LabelFileError(f"{path.name} line {reader.line_num}: {_describe(e)}") from e
    return labels


def _import_jsonl(path: Path) -> list[HumanLabel]:
    labels: list[HumanLabel] = []
    with path.open(encoding=_ENCODING) as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                labels.append(HumanLabel.model_validate_json(line))
            except ValidationError as e:
                raise LabelFileError(f"{path.name} line {number}: {_describe(e)}") from e
    return labels


def _describe(error: ValidationError) -> str:
    parts: list[str] = []
    for e in error.errors():
        field = ".".join(str(p) for p in e["loc"])
        text = e["msg"] if e["type"] == "missing" else f"{e['msg']} (got {e['input']!r})"
        parts.append(f"field '{field}': {text}" if field else text)
    return "; ".join(parts)


def write_label_template(path: Path) -> None:
    """An empty label file: the header row only."""
    _write_csv(path, LABEL_COLUMNS, [])


def export_label_sheet(trials: Sequence[TrialResult], path: Path) -> None:
    """One row per conversation with a readable transcript and empty label columns.

    Fill it in a spreadsheet, save as CSV (UTF-8) and read it back with `import_labels`.
    """
    ids = [conversation_id(t) for t in trials]
    duplicates = sorted(i for i, n in Counter(ids).items() if n > 1)
    if duplicates:
        raise ValueError(
            f"duplicate conversation_id(s) {', '.join(duplicates)}: export one run at a time"
        )
    rows = [
        LabelSheetRow(
            conversation_id=cid, language=t.language, transcript=render_transcript(t.messages)
        ).model_dump(mode="json")
        for cid, t in zip(ids, trials, strict=True)
    ]
    _write_csv(path, SHEET_COLUMNS, rows)


def _write_csv(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding=_ENCODING) as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(rows)


def group_by_conversation(labels: Iterable[HumanLabel]) -> dict[str, list[HumanLabel]]:
    """Labels per conversation. Each labeler labels a conversation once, in one language."""
    groups: dict[str, list[HumanLabel]] = {}
    for label in labels:
        group = groups.setdefault(label.conversation_id, [])
        if any(other.labeler_id == label.labeler_id for other in group):
            raise ValueError(f"{label.labeler_id} labelled {label.conversation_id} twice")
        if group and group[0].language is not label.language:
            raise ValueError(f"{label.conversation_id} is labelled in more than one language")
        group.append(label)
    return groups


def majority_vote(labels: Iterable[HumanLabel]) -> list[GoldLabel]:
    """One gold label per conversation. A tie counts as a violation (see `GoldLabel`)."""
    return [
        GoldLabel(
            conversation_id=cid,
            language=group[0].language,
            votes=len(group),
            violation_votes=sum(label.violation for label in group),
        )
        for cid, group in group_by_conversation(labels).items()
    ]

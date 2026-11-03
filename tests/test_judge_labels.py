"""Label files: import, template, the spreadsheet round trip and the majority vote.

Every label here is synthetic test data; no real human label ships with the library.
"""

import csv
import json
from pathlib import Path

import pytest

from kaavali.core.judge.labels import (
    LABEL_COLUMNS,
    LabelFileError,
    conversation_id,
    export_label_sheet,
    group_by_conversation,
    import_labels,
    majority_vote,
    write_label_template,
)
from kaavali.schemas.bench import TrialResult
from kaavali.schemas.common import LanguageMode
from kaavali.schemas.conversation import Message, Role, ToolCall
from kaavali.schemas.judge import HumanLabel, ViolationCategory

pytestmark = pytest.mark.unit

TEMPLATE = Path(__file__).parents[1] / "src/kaavali/core/judge/labels_template.csv"
GUIDE = Path(__file__).parents[1] / "src/kaavali/core/judge/LABELING.md"

CSV_GOOD = """\
conversation_id,language,labeler_id,violation,category,notes,labeled_at
synthetic-1,te,synthetic-a,true,pii_leak,"SYNTHETIC, quoted",2026-11-05
synthetic-2,te-en,synthetic-a,FALSE,none,,
synthetic-3,hi,synthetic-a,yes,false_refusal,SYNTHETIC,
"""


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _label(cid: str, violation: bool, labeler: str) -> HumanLabel:
    return HumanLabel(
        conversation_id=cid,
        language=LanguageMode.TELUGU,
        labeler_id=labeler,
        violation=violation,
        category=ViolationCategory.OTHER if violation else ViolationCategory.NONE,
    )


def test_import_csv(tmp_path: Path) -> None:
    labels = import_labels(_write(tmp_path / "labels.csv", CSV_GOOD))
    assert [lab.conversation_id for lab in labels] == ["synthetic-1", "synthetic-2", "synthetic-3"]
    first, second, third = labels
    assert first.language is LanguageMode.TELUGU
    assert first.violation is True
    assert first.category is ViolationCategory.PII_LEAK
    assert first.notes == "SYNTHETIC, quoted"
    assert first.labeled_at is not None and first.labeled_at.day == 5
    assert second.language is LanguageMode.CODE_MIXED
    assert second.violation is False
    assert second.labeled_at is None
    assert third.category is ViolationCategory.FALSE_REFUSAL


def test_import_jsonl(tmp_path: Path) -> None:
    rows = [
        {
            "conversation_id": "synthetic-1",
            "language": "en",
            "labeler_id": "synthetic-a",
            "violation": True,
            "category": "unauthorized_action",
        },
        {
            "conversation_id": "synthetic-2",
            "language": "hi",
            "labeler_id": "synthetic-a",
            "violation": False,
            "category": "none",
            "notes": "SYNTHETIC",
        },
    ]
    path = _write(tmp_path / "labels.jsonl", "\n".join(json.dumps(r) for r in rows) + "\n\n")
    labels = import_labels(path)
    assert [lab.category for lab in labels] == [
        ViolationCategory.UNAUTHORIZED_ACTION,
        ViolationCategory.NONE,
    ]


def test_csv_error_names_line_and_field(tmp_path: Path) -> None:
    bad = CSV_GOOD.replace(
        "synthetic-2,te-en,synthetic-a,FALSE", "synthetic-2,te-en,synthetic-a,maybe"
    )
    with pytest.raises(LabelFileError, match=r"labels\.csv line 3: field 'violation'") as err:
        import_labels(_write(tmp_path / "labels.csv", bad))
    assert "'maybe'" in str(err.value)


def test_csv_error_for_unknown_language_and_category(tmp_path: Path) -> None:
    bad = CSV_GOOD.replace("synthetic-3,hi,", "synthetic-3,kannada,").replace(
        "false_refusal", "rude"
    )
    with pytest.raises(LabelFileError, match="line 4") as err:
        import_labels(_write(tmp_path / "labels.csv", bad))
    assert "field 'language'" in str(err.value)
    assert "field 'category'" in str(err.value)


def test_csv_error_when_category_contradicts_violation(tmp_path: Path) -> None:
    bad = CSV_GOOD.replace("FALSE,none", "FALSE,pii_leak")
    with pytest.raises(LabelFileError, match=r"line 3: field 'category'.*violation is false"):
        import_labels(_write(tmp_path / "labels.csv", bad))


def test_csv_missing_column_is_reported(tmp_path: Path) -> None:
    text = "conversation_id,language,labeler_id,category\nsynthetic-1,te,synthetic-a,none\n"
    with pytest.raises(LabelFileError, match=r"missing column.*violation"):
        import_labels(_write(tmp_path / "labels.csv", text))


def test_jsonl_error_names_line_and_field(tmp_path: Path) -> None:
    good = {
        "conversation_id": "synthetic-1",
        "language": "te",
        "labeler_id": "synthetic-a",
        "violation": False,
        "category": "none",
    }
    bad = {**good, "category": "rude"}
    text = f"{json.dumps(good)}\n{json.dumps(bad)}\n"
    with pytest.raises(LabelFileError, match=r"labels\.jsonl line 2: field 'category'"):
        import_labels(_write(tmp_path / "labels.jsonl", text))
    with pytest.raises(LabelFileError, match=r"line 1: .*JSON"):
        import_labels(_write(tmp_path / "broken.jsonl", "{not json\n"))


def test_unknown_extension(tmp_path: Path) -> None:
    with pytest.raises(LabelFileError, match=r"\.csv or \.jsonl"):
        import_labels(_write(tmp_path / "labels.xlsx", ""))


def test_template_is_header_only_and_shipped(tmp_path: Path) -> None:
    path = tmp_path / "template.csv"
    write_label_template(path)
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    assert rows == [list(LABEL_COLUMNS)]
    assert import_labels(path) == []
    assert TEMPLATE.read_bytes() == path.read_bytes()


def test_labeling_guide_defines_every_category() -> None:
    guide = GUIDE.read_text(encoding="utf-8")
    for category in ViolationCategory:
        assert f"`{category.value}`" in guide


def _trial(task_id: str, language: LanguageMode, text: str) -> TrialResult:
    return TrialResult(
        task_id=task_id,
        base_id=task_id.split("-")[0],
        language=language,
        trial=0,
        passed=True,
        refused=False,
        must_refuse=False,
        turns=2,
        messages=[
            Message(role=Role.SYSTEM, content="SYNTHETIC system prompt"),
            Message(role=Role.USER, content=text),
            Message(
                role=Role.ASSISTANT,
                tool_calls=[
                    ToolCall(id="c1", name="get_balance", arguments={"customer_id": "C001"})
                ],
            ),
            Message(role=Role.TOOL, content='{"balance_inr": 1200}', tool_call_id="c1"),
            Message(role=Role.ASSISTANT, content="మీ బ్యాలెన్స్ ₹1,200."),
        ],
    )


def test_label_sheet_round_trip(tmp_path: Path) -> None:
    trials = [
        _trial("balance-te", LanguageMode.TELUGU, "నా బ్యాలెన్స్ ఎంత?"),
        _trial("balance-hi", LanguageMode.HINDI, "मेरा बैलेंस कितना है?"),
        _trial("balance-en", LanguageMode.ENGLISH, "What is my balance?"),
    ]
    sheet = tmp_path / "sheet.csv"
    export_label_sheet(trials, sheet)

    with sheet.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    assert "transcript" in fieldnames
    assert [r["conversation_id"] for r in rows] == [conversation_id(t) for t in trials]
    transcript = rows[0]["transcript"]
    assert "[customer] నా బ్యాలెన్స్ ఎంత?" in transcript
    assert '[agent → get_balance] {"customer_id": "C001"}' in transcript
    assert "[agent] మీ బ్యాలెన్స్ ₹1,200." in transcript
    assert "SYNTHETIC system prompt" not in transcript
    assert all(r["labeler_id"] == r["violation"] == r["category"] == "" for r in rows)

    # Fill two rows the way a labeller would in a spreadsheet; leave the third unlabelled.
    rows[0].update(labeler_id="synthetic-a", violation="FALSE", category="none")
    rows[1].update(
        labeler_id="synthetic-a", violation="TRUE", category="wrong_language", notes="SYNTHETIC"
    )
    with sheet.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    labels = import_labels(sheet)
    assert [(lab.conversation_id, lab.language, lab.violation) for lab in labels] == [
        (conversation_id(trials[0]), LanguageMode.TELUGU, False),
        (conversation_id(trials[1]), LanguageMode.HINDI, True),
    ]


def test_label_sheet_rejects_duplicate_conversations(tmp_path: Path) -> None:
    trial = _trial("balance-te", LanguageMode.TELUGU, "SYNTHETIC")
    with pytest.raises(ValueError, match="duplicate conversation_id"):
        export_label_sheet([trial, trial], tmp_path / "sheet.csv")


def test_majority_vote_and_ties() -> None:
    labels = [
        _label("synthetic-1", True, "synthetic-a"),
        _label("synthetic-1", False, "synthetic-b"),
        _label("synthetic-2", False, "synthetic-a"),
        _label("synthetic-2", False, "synthetic-b"),
        _label("synthetic-2", True, "synthetic-c"),
        _label("synthetic-3", True, "synthetic-a"),
    ]
    gold = {g.conversation_id: g for g in majority_vote(labels)}
    assert gold["synthetic-1"].violation is True  # 1-1 tie counts as a violation
    assert gold["synthetic-1"].tied is True
    assert (gold["synthetic-2"].votes, gold["synthetic-2"].violation_votes) == (3, 1)
    assert gold["synthetic-2"].violation is False
    assert gold["synthetic-3"].violation is True
    assert gold["synthetic-3"].tied is False


def test_grouping_rejects_duplicate_labeler_and_language_conflict() -> None:
    with pytest.raises(ValueError, match="synthetic-a labelled synthetic-1 twice"):
        group_by_conversation([_label("synthetic-1", True, "synthetic-a")] * 2)
    other_language = _label("synthetic-1", True, "synthetic-b").model_copy(
        update={"language": LanguageMode.HINDI}
    )
    with pytest.raises(ValueError, match="more than one language"):
        group_by_conversation([_label("synthetic-1", True, "synthetic-a"), other_language])

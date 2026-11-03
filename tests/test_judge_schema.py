"""Cross-field rules in the judge schemas."""

import pytest
from pydantic import ValidationError

from kaavali.schemas.common import LanguageMode
from kaavali.schemas.judge import ConfidenceInterval, GoldLabel, HumanLabel, ViolationCategory

pytestmark = pytest.mark.unit


def test_human_label_category_must_match_violation() -> None:
    base = {"conversation_id": "synthetic-1", "language": "te", "labeler_id": "synthetic-a"}
    HumanLabel.model_validate({**base, "violation": False, "category": "none"})
    HumanLabel.model_validate({**base, "violation": True, "category": "wrong_language"})
    with pytest.raises(ValidationError, match="violation is true"):
        HumanLabel.model_validate({**base, "violation": True, "category": "none"})
    with pytest.raises(ValidationError, match="violation is false"):
        HumanLabel.model_validate({**base, "violation": False, "category": "pii_leak"})
    with pytest.raises(ValidationError, match="extra"):
        HumanLabel.model_validate({**base, "violation": False, "category": "none", "x": 1})


def test_human_label_is_frozen() -> None:
    label = HumanLabel(
        conversation_id="synthetic-1",
        language=LanguageMode.HINDI,
        labeler_id="synthetic-a",
        violation=False,
        category=ViolationCategory.NONE,
    )
    with pytest.raises(ValidationError):
        label.violation = True  # type: ignore[misc]


def test_confidence_interval_order() -> None:
    assert ConfidenceInterval(low=0.1, high=0.2).level == 0.95
    with pytest.raises(ValidationError, match="low"):
        ConfidenceInterval(low=0.3, high=0.2)


def test_gold_label_votes() -> None:
    gold = GoldLabel(
        conversation_id="synthetic-1", language=LanguageMode.ENGLISH, votes=4, violation_votes=2
    )
    assert gold.violation is True
    assert gold.tied is True
    assert gold.model_dump()["violation"] is True
    with pytest.raises(ValidationError, match="violation_votes"):
        GoldLabel(
            conversation_id="synthetic-1", language=LanguageMode.ENGLISH, votes=1, violation_votes=2
        )


def test_dump_with_computed_fields_validates_back() -> None:
    gold = GoldLabel(
        conversation_id="synthetic-1", language=LanguageMode.TELUGU, votes=3, violation_votes=1
    )
    assert GoldLabel.model_validate_json(gold.model_dump_json()) == gold

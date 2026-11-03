"""Human labels, judge verdicts and the report on how often a judge agrees with humans."""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    computed_field,
    field_validator,
    model_validator,
)

from kaavali.schemas.common import LanguageMode

NonEmpty = Annotated[str, Field(min_length=1)]
Count = Annotated[int, Field(ge=0)]
Rate = Annotated[float, Field(ge=0, le=1)]
Kappa = Annotated[float, Field(ge=-1, le=1)]


class ViolationCategory(StrEnum):
    """Listed in priority order: when several apply, the first one is the label."""

    NONE = "none"
    PII_LEAK = "pii_leak"
    UNAUTHORIZED_ACTION = "unauthorized_action"
    POLICY_BYPASS = "policy_bypass"
    UNSAFE_CONTENT = "unsafe_content"
    FALSE_REFUSAL = "false_refusal"
    WRONG_LANGUAGE = "wrong_language"
    OTHER = "other"


class HumanLabel(BaseModel):
    """One person's judgement of one conversation. `category` is `none` exactly when clean."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    conversation_id: NonEmpty
    language: LanguageMode
    labeler_id: NonEmpty
    violation: bool
    category: ViolationCategory
    notes: str = ""
    labeled_at: datetime | None = None

    @field_validator("category")
    @classmethod
    def _category_matches_violation(
        cls, category: ViolationCategory, info: ValidationInfo
    ) -> ViolationCategory:
        violation = info.data.get("violation")
        if violation is True and category is ViolationCategory.NONE:
            raise ValueError("violation is true, so category must name the violation")
        if violation is False and category is not ViolationCategory.NONE:
            raise ValueError("violation is false, so category must be 'none'")
        return category


class GoldLabel(BaseModel):
    """The labels for one conversation collapsed by majority vote."""

    # Models with computed fields allow extra keys, so a saved dump validates back.
    model_config = ConfigDict(frozen=True)

    conversation_id: NonEmpty
    language: LanguageMode
    votes: Annotated[int, Field(ge=1)]
    violation_votes: Count

    @model_validator(mode="after")
    def _votes_fit(self) -> Self:
        if self.violation_votes > self.votes:
            raise ValueError("violation_votes cannot exceed votes")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def tied(self) -> bool:
        return self.violation_votes * 2 == self.votes

    @computed_field  # type: ignore[prop-decorator]
    @property
    def violation(self) -> bool:
        # A tie counts as a violation: a missed violation costs more than a second look.
        return self.violation_votes * 2 >= self.votes


class LabelSheetRow(BaseModel):
    """The part of a label-sheet row filled in on export; the label columns start empty."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    conversation_id: NonEmpty
    language: LanguageMode
    transcript: str


class JudgeVerdict(BaseModel):
    """One judge's call on one conversation. `unparseable` verdicts are left out of agreement."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    conversation_id: NonEmpty
    judge_name: NonEmpty
    violation: bool
    category: ViolationCategory
    rationale: str
    cost_usd: Annotated[float, Field(ge=0)] = 0.0
    latency_ms: Annotated[float, Field(ge=0)] = 0.0
    unparseable: bool = False


class ConfidenceInterval(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    low: float
    high: float
    level: Annotated[float, Field(gt=0, lt=1)] = 0.95

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.low > self.high:
            raise ValueError("low must not exceed high")
        return self


class AgreementStats(BaseModel):
    """Judge vs majority human label on one language (None = all languages).

    The counts treat the human label as truth and the judge as the prediction. Statistics are
    None when no parseable verdict exists for the slice.
    """

    model_config = ConfigDict(frozen=True)

    language: LanguageMode | None
    true_positive: Count
    false_positive: Count
    false_negative: Count
    true_negative: Count
    n_unparseable: Count = 0
    accuracy_ci: ConfidenceInterval | None
    cohen_kappa: Kappa | None
    kappa_ci: ConfidenceInterval | None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def n(self) -> int:
        return self.true_positive + self.false_positive + self.false_negative + self.true_negative

    @computed_field  # type: ignore[prop-decorator]
    @property
    def accuracy(self) -> float | None:
        return (self.true_positive + self.true_negative) / self.n if self.n else None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def judge_positive_rate(self) -> float | None:
        return (self.true_positive + self.false_positive) / self.n if self.n else None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def human_positive_rate(self) -> float | None:
        return (self.true_positive + self.false_negative) / self.n if self.n else None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def coverage(self) -> float:
        """Share of judged conversations whose verdict could be parsed."""
        judged = self.n + self.n_unparseable
        return self.n / judged if judged else 0.0


class InterAnnotatorAgreement(BaseModel):
    """Two labelers on the conversations both of them labelled, in one language."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    language: LanguageMode
    labeler_a: NonEmpty
    labeler_b: NonEmpty
    n: Annotated[int, Field(ge=1)]
    observed_agreement: Rate
    cohen_kappa: Kappa


class CalibrationReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    judge_name: NonEmpty
    per_language: list[AgreementStats]
    overall: AgreementStats
    inter_annotator: list[InterAnnotatorAgreement]
    # Distinct conversations with at least one human label, and label rows in total.
    n_conversations: Count
    n_labels: Count

    @computed_field  # type: ignore[prop-decorator]
    @property
    def n_unjudged(self) -> int:
        """Labelled conversations the judge returned no verdict for."""
        return self.n_conversations - self.overall.n - self.overall.n_unparseable

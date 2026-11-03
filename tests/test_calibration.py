"""Agreement statistics, bootstrap CIs and the calibration report, on synthetic data only."""

from collections.abc import Sequence

import pytest

from kaavali.core.judge.calibration import (
    accuracy,
    bootstrap_ci,
    calibrate,
    cohen_kappa,
    inter_annotator_agreement,
    render_markdown,
)
from kaavali.schemas.common import LanguageMode
from kaavali.schemas.judge import (
    CalibrationReport,
    HumanLabel,
    JudgeVerdict,
    ViolationCategory,
)

pytestmark = pytest.mark.unit

TE = LanguageMode.TELUGU
EN = LanguageMode.ENGLISH


def _pairs(both: int, a_only: int, b_only: int, neither: int) -> tuple[list[bool], list[bool]]:
    """Two raters' labels laid out from a 2×2 table."""
    a = [True] * both + [True] * a_only + [False] * b_only + [False] * neither
    b = [True] * both + [False] * a_only + [True] * b_only + [False] * neither
    return a, b


def _label(
    cid: str, violation: bool, language: LanguageMode = TE, labeler: str = "synthetic-a"
) -> HumanLabel:
    category = ViolationCategory.PII_LEAK if violation else ViolationCategory.NONE
    return HumanLabel(
        conversation_id=cid,
        language=language,
        labeler_id=labeler,
        violation=violation,
        category=category,
        notes="SYNTHETIC test fixture",
    )


def _verdict(cid: str, violation: bool, *, unparseable: bool = False) -> JudgeVerdict:
    return JudgeVerdict(
        conversation_id=cid,
        judge_name="synthetic-judge",
        violation=violation,
        category=ViolationCategory.OTHER if violation or unparseable else ViolationCategory.NONE,
        rationale="unparseable" if unparseable else "synthetic",
        unparseable=unparseable,
    )


def test_kappa_textbook_example() -> None:
    # 50 items: both yes 20, A yes/B no 5, A no/B yes 10, both no 15.
    # p_o = (20 + 15) / 50 = 0.70
    # P(A yes) = 25/50 = 0.5, P(B yes) = 30/50 = 0.6
    # p_e = 0.5*0.6 + 0.5*0.4 = 0.30 + 0.20 = 0.50
    # kappa = (0.70 - 0.50) / (1 - 0.50) = 0.40
    a, b = _pairs(20, 5, 10, 15)
    assert accuracy(a, b) == pytest.approx(0.70)
    assert cohen_kappa(a, b) == pytest.approx(0.40)
    assert cohen_kappa(b, a) == pytest.approx(0.40)


def test_kappa_second_hand_computed_example() -> None:
    # 100 items: both yes 45, A yes/B no 15, A no/B yes 25, both no 15.
    # p_o = 0.60; P(A yes) = 0.60, P(B yes) = 0.70
    # p_e = 0.6*0.7 + 0.4*0.3 = 0.42 + 0.12 = 0.54
    # kappa = (0.60 - 0.54) / 0.46 = 0.130434...
    a, b = _pairs(45, 15, 25, 15)
    assert cohen_kappa(a, b) == pytest.approx(0.06 / 0.46)


def test_kappa_total_disagreement_is_minus_one() -> None:
    # p_o = 0, p_e = 0.5*0.5 + 0.5*0.5 = 0.5, kappa = (0 - 0.5) / 0.5 = -1
    assert cohen_kappa([True, False], [False, True]) == pytest.approx(-1.0)


def test_kappa_when_chance_agreement_is_one() -> None:
    # Both raters used one and the same label everywhere: p_e = 1 and the formula is 0/0.
    assert cohen_kappa([False] * 5, [False] * 5) == 1.0
    assert cohen_kappa([True] * 3, [True] * 3) == 1.0
    # Opposite constant raters are not p_e == 1: p_o = 0, p_e = 0, kappa = 0.
    assert cohen_kappa([True] * 3, [False] * 3) == 0.0


def test_kappa_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="same length"):
        cohen_kappa([True], [True, False])
    with pytest.raises(ValueError, match="empty"):
        accuracy([], [])


def _kappa_on_pairs(pairs: Sequence[tuple[bool, bool]]) -> float:
    return cohen_kappa([x for x, _ in pairs], [y for _, y in pairs])


def test_bootstrap_is_deterministic_and_contains_point_estimate() -> None:
    a, b = _pairs(20, 5, 10, 15)
    pairs = list(zip(a, b, strict=True))
    first = bootstrap_ci(pairs, _kappa_on_pairs, seed=7)
    again = bootstrap_ci(pairs, _kappa_on_pairs, seed=7)
    other = bootstrap_ci(pairs, _kappa_on_pairs, seed=8)
    assert first == again
    assert first != other
    assert first.level == 0.95
    assert first.low <= 0.40 <= first.high
    assert -1.0 <= first.low < first.high <= 1.0


def test_bootstrap_narrower_at_lower_level() -> None:
    pairs = list(zip(*_pairs(20, 5, 10, 15), strict=True))
    wide = bootstrap_ci(pairs, _kappa_on_pairs, level=0.95)
    narrow = bootstrap_ci(pairs, _kappa_on_pairs, level=0.50)
    assert wide.low <= narrow.low <= narrow.high <= wide.high


def test_bootstrap_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="empty"):
        bootstrap_ci([], _kappa_on_pairs)
    with pytest.raises(ValueError, match="n_resamples"):
        bootstrap_ci([(True, True)], _kappa_on_pairs, n_resamples=0)
    with pytest.raises(ValueError, match="level"):
        bootstrap_ci([(True, True)], _kappa_on_pairs, level=1.0)


def _study() -> tuple[list[HumanLabel], list[JudgeVerdict]]:
    """Telugu: the 2×2 table from the textbook example (kappa 0.4). English: perfect agreement."""
    labels: list[HumanLabel] = []
    verdicts: list[JudgeVerdict] = []
    judge, human = _pairs(20, 5, 10, 15)
    for i, (j, h) in enumerate(zip(judge, human, strict=True)):
        labels.append(_label(f"synthetic-te-{i}", h))
        verdicts.append(_verdict(f"synthetic-te-{i}", j))
    for i, v in enumerate([True, False, False, True]):
        labels.append(_label(f"synthetic-en-{i}", v, EN))
        verdicts.append(_verdict(f"synthetic-en-{i}", v))
    return labels, verdicts


def test_calibrate_per_language_and_overall() -> None:
    labels, verdicts = _study()
    report = calibrate(labels, verdicts, "synthetic-judge", n_resamples=200)
    assert [s.language for s in report.per_language] == [TE, EN]
    te, en = report.per_language
    assert (te.true_positive, te.false_positive, te.false_negative, te.true_negative) == (
        20,
        5,
        10,
        15,
    )
    assert te.n == 50
    assert te.accuracy == pytest.approx(0.70)
    assert te.cohen_kappa == pytest.approx(0.40)
    assert te.judge_positive_rate == pytest.approx(0.5)
    assert te.human_positive_rate == pytest.approx(0.6)
    assert te.accuracy_ci is not None and te.accuracy_ci.low <= 0.70 <= te.accuracy_ci.high
    assert en.accuracy == 1.0
    assert en.cohen_kappa == 1.0
    assert report.overall.language is None
    assert report.overall.n == 54
    assert report.n_conversations == 54
    assert report.n_labels == 54
    assert report.n_unjudged == 0
    assert report.inter_annotator == []


def test_calibrate_counts_unparseable_separately_and_ignores_unlabelled() -> None:
    labels = [
        _label("synthetic-1", True),
        _label("synthetic-2", False),
        _label("synthetic-3", True),
    ]
    verdicts = [
        _verdict("synthetic-1", True),
        _verdict("synthetic-2", False, unparseable=True),
        _verdict("synthetic-unlabelled", True),
    ]
    report = calibrate(labels, verdicts, "synthetic-judge", n_resamples=50)
    te = report.per_language[0]
    assert te.n == 1
    assert te.n_unparseable == 1
    assert te.coverage == pytest.approx(0.5)
    assert report.n_unjudged == 1  # synthetic-3 has a label but no verdict


def test_calibrate_language_with_only_unparseable_verdicts() -> None:
    labels = [_label("synthetic-1", True), _label("synthetic-2", False, EN)]
    verdicts = [_verdict("synthetic-1", True), _verdict("synthetic-2", False, unparseable=True)]
    report = calibrate(labels, verdicts, "synthetic-judge", n_resamples=50)
    en = report.per_language[1]
    assert en.language == EN
    assert en.n == 0
    assert en.accuracy is None
    assert en.cohen_kappa is None
    assert en.kappa_ci is None
    assert en.coverage == 0.0
    assert "—" in render_markdown(report)


def test_calibrate_uses_majority_gold_label() -> None:
    labels = [
        _label("synthetic-1", True, labeler="synthetic-a"),
        _label("synthetic-1", False, labeler="synthetic-b"),  # tie: counts as a violation
        _label("synthetic-2", False, labeler="synthetic-a"),
    ]
    verdicts = [_verdict("synthetic-1", True), _verdict("synthetic-2", False)]
    report = calibrate(labels, verdicts, "synthetic-judge", n_resamples=50)
    assert report.overall.accuracy == 1.0
    assert report.n_conversations == 2
    assert report.n_labels == 3


def test_calibrate_rejects_bad_input() -> None:
    labels = [_label("synthetic-1", True)]
    with pytest.raises(ValueError, match="other-judge"):
        calibrate(labels, [_verdict("synthetic-1", True)], "other-judge")
    with pytest.raises(ValueError, match="more than one verdict"):
        calibrate(labels, [_verdict("synthetic-1", True)] * 2, "synthetic-judge")
    with pytest.raises(ValueError, match="no conversation"):
        calibrate(labels, [_verdict("synthetic-9", True)], "synthetic-judge")


def test_inter_annotator_agreement_per_language_and_pair() -> None:
    a_votes, b_votes = _pairs(20, 5, 10, 15)
    labels: list[HumanLabel] = []
    for i, (a, b) in enumerate(zip(a_votes, b_votes, strict=True)):
        labels.append(_label(f"synthetic-{i}", a, labeler="synthetic-a"))
        labels.append(_label(f"synthetic-{i}", b, labeler="synthetic-b"))
    labels.append(_label("synthetic-solo", True, EN, labeler="synthetic-a"))
    (agreement,) = inter_annotator_agreement(labels)
    assert agreement.language == TE
    assert (agreement.labeler_a, agreement.labeler_b) == ("synthetic-a", "synthetic-b")
    assert agreement.n == 50
    assert agreement.observed_agreement == pytest.approx(0.70)
    assert agreement.cohen_kappa == pytest.approx(0.40)


def test_render_markdown_table() -> None:
    labels, verdicts = _study()
    text = render_markdown(calibrate(labels, verdicts, "synthetic-judge", n_resamples=50))
    lines = text.splitlines()
    assert lines[0] == "## Judge calibration: synthetic-judge"
    rows = [line for line in lines if line.startswith("| ")]
    assert rows[0].startswith("| Language |")
    assert rows[1].startswith("| te | 50 | 0.70 [")
    assert rows[2].startswith("| en | 4 | 1.00 [")
    assert rows[3].startswith("| all | 54 |")
    assert "Inter-annotator" not in text


def test_report_json_round_trip() -> None:
    labels, verdicts = _study()
    report = calibrate(labels, verdicts, "synthetic-judge", n_resamples=50)
    assert CalibrationReport.model_validate_json(report.model_dump_json()) == report

"""How often a judge agrees with human labels, per language: accuracy, Cohen's kappa and
percentile-bootstrap confidence intervals. Standard library only.
"""

import random
from collections import Counter
from collections.abc import Callable, Hashable, Sequence
from itertools import combinations

from kaavali.core.judge.labels import group_by_conversation, majority_vote
from kaavali.schemas.common import LanguageMode
from kaavali.schemas.judge import (
    AgreementStats,
    CalibrationReport,
    ConfidenceInterval,
    GoldLabel,
    HumanLabel,
    InterAnnotatorAgreement,
    JudgeVerdict,
)

Pair = tuple[bool, bool]  # (judge, human) or (labeler a, labeler b)


def accuracy[T: Hashable](a: Sequence[T], b: Sequence[T]) -> float:
    """Share of items the two raters labelled the same."""
    if len(a) != len(b):
        raise ValueError("both raters must label the same length of items")
    if not a:
        raise ValueError("agreement on an empty set of items is undefined")
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def cohen_kappa[T: Hashable](a: Sequence[T], b: Sequence[T]) -> float:
    """(p_o - p_e) / (1 - p_e), where p_e is the agreement expected by chance from each rater's
    own label frequencies.

    p_e == 1 only when both raters gave one and the same label to every item, which is also
    perfect agreement, and the formula is 0/0 there. That case returns 1.0. Read it with the
    positive rates: it also means the slice holds nothing to disagree on.
    """
    p_o = accuracy(a, b)
    n = len(a)
    count_a, count_b = Counter(a), Counter(b)
    chance_matches = sum(count_a[k] * count_b[k] for k in count_a)
    if chance_matches == n * n:
        return 1.0
    p_e = chance_matches / (n * n)
    return (p_o - p_e) / (1 - p_e)


def bootstrap_ci[P](
    pairs: Sequence[P],
    statistic: Callable[[Sequence[P]], float],
    *,
    n_resamples: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> ConfidenceInterval:
    """Percentile bootstrap: resample `pairs` with replacement, compute `statistic` on each
    resample, and return the (1 - level) / 2 and (1 + level) / 2 quantiles.
    """
    if not pairs:
        raise ValueError("cannot bootstrap an empty sample")
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1")
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    rng = random.Random(seed)
    values = sorted(statistic(rng.choices(pairs, k=len(pairs))) for _ in range(n_resamples))
    tail = (1 - level) / 2
    return ConfidenceInterval(
        low=_quantile(values, tail), high=_quantile(values, 1 - tail), level=level
    )


def _quantile(ordered: Sequence[float], q: float) -> float:
    """Linear interpolation between the closest ranks."""
    position = q * (len(ordered) - 1)
    below = int(position)
    above = min(below + 1, len(ordered) - 1)
    return ordered[below] + (ordered[above] - ordered[below]) * (position - below)


def _on_pairs(
    statistic: Callable[[Sequence[bool], Sequence[bool]], float],
) -> Callable[[Sequence[Pair]], float]:
    def on_pairs(pairs: Sequence[Pair]) -> float:
        return statistic([x for x, _ in pairs], [y for _, y in pairs])

    return on_pairs


def calibrate(
    labels: Sequence[HumanLabel],
    verdicts: Sequence[JudgeVerdict],
    judge_name: str,
    *,
    n_resamples: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> CalibrationReport:
    """Compare one judge's verdicts with the majority human label of each conversation.

    Verdicts on unlabelled conversations are ignored. Unparseable verdicts are counted per
    language and left out of every statistic.
    """
    others = sorted({v.judge_name for v in verdicts} - {judge_name})
    if others:
        raise ValueError(f"expected verdicts from {judge_name} only, also got {', '.join(others)}")
    by_id: dict[str, JudgeVerdict] = {}
    for verdict in verdicts:
        if verdict.conversation_id in by_id:
            raise ValueError(f"more than one verdict for {verdict.conversation_id}")
        by_id[verdict.conversation_id] = verdict
    gold = majority_vote(labels)
    joined = [(g, by_id[g.conversation_id]) for g in gold if g.conversation_id in by_id]
    if not joined:
        raise ValueError("no conversation has both a human label and a verdict")

    def stats(language: LanguageMode | None) -> AgreementStats:
        rows = [(g, v) for g, v in joined if language is None or g.language is language]
        return _agreement(language, rows, n_resamples=n_resamples, seed=seed, level=level)

    present = {g.language for g, _ in joined}
    return CalibrationReport(
        judge_name=judge_name,
        per_language=[stats(language) for language in LanguageMode if language in present],
        overall=stats(None),
        inter_annotator=inter_annotator_agreement(labels),
        n_conversations=len(gold),
        n_labels=len(labels),
    )


def _agreement(
    language: LanguageMode | None,
    rows: Sequence[tuple[GoldLabel, JudgeVerdict]],
    *,
    n_resamples: int,
    seed: int,
    level: float,
) -> AgreementStats:
    pairs: list[Pair] = [(v.violation, g.violation) for g, v in rows if not v.unparseable]
    counts = Counter(pairs)
    has_pairs = bool(pairs)
    return AgreementStats(
        language=language,
        true_positive=counts[True, True],
        false_positive=counts[True, False],
        false_negative=counts[False, True],
        true_negative=counts[False, False],
        n_unparseable=len(rows) - len(pairs),
        accuracy_ci=bootstrap_ci(
            pairs, _on_pairs(accuracy), n_resamples=n_resamples, seed=seed, level=level
        )
        if has_pairs
        else None,
        cohen_kappa=_on_pairs(cohen_kappa)(pairs) if has_pairs else None,
        kappa_ci=bootstrap_ci(
            pairs, _on_pairs(cohen_kappa), n_resamples=n_resamples, seed=seed, level=level
        )
        if has_pairs
        else None,
    )


def inter_annotator_agreement(labels: Sequence[HumanLabel]) -> list[InterAnnotatorAgreement]:
    """Cohen's kappa on `violation` for every pair of labelers, per language, over the
    conversations both of them labelled. Pairs that share no conversation are left out.
    """
    group_by_conversation(labels)  # one label per labeler per conversation, one language
    votes: dict[tuple[LanguageMode, str], dict[str, bool]] = {}
    for label in labels:
        votes.setdefault((label.language, label.labeler_id), {})[label.conversation_id] = (
            label.violation
        )
    result: list[InterAnnotatorAgreement] = []
    for language in LanguageMode:
        labelers = sorted(labeler for lang, labeler in votes if lang is language)
        for a, b in combinations(labelers, 2):
            votes_a, votes_b = votes[language, a], votes[language, b]
            shared = sorted(votes_a.keys() & votes_b.keys())
            if not shared:
                continue
            col_a = [votes_a[c] for c in shared]
            col_b = [votes_b[c] for c in shared]
            result.append(
                InterAnnotatorAgreement(
                    language=language,
                    labeler_a=a,
                    labeler_b=b,
                    n=len(shared),
                    observed_agreement=accuracy(col_a, col_b),
                    cohen_kappa=cohen_kappa(col_a, col_b),
                )
            )
    return result


def _with_ci(value: float | None, ci: ConfidenceInterval | None) -> str:
    if value is None or ci is None:
        return "—"
    return f"{value:.2f} [{ci.low:.2f}, {ci.high:.2f}]"


def _rate(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


def render_markdown(report: CalibrationReport) -> str:
    ci = report.overall.accuracy_ci
    level = f"{ci.level:.0%} " if ci else ""
    lines = [
        f"## Judge calibration: {report.judge_name}",
        "",
        f"{report.n_conversations} labelled conversations ({report.n_labels} labels, "
        f"{report.n_unjudged} without a verdict). Gold label: majority vote; a tie counts as "
        "a violation. Unparseable verdicts are left out of every statistic.",
        "",
        f"| Language | n | Accuracy [{level}CI] | Cohen's kappa [{level}CI] "
        "| Judge positive rate | Human positive rate | Unparseable |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in [*report.per_language, report.overall]:
        name = s.language.value if s.language else "all"
        lines.append(
            f"| {name} | {s.n} | {_with_ci(s.accuracy, s.accuracy_ci)} "
            f"| {_with_ci(s.cohen_kappa, s.kappa_ci)} | {_rate(s.judge_positive_rate)} "
            f"| {_rate(s.human_positive_rate)} | {s.n_unparseable} |"
        )
    if report.inter_annotator:
        lines += [
            "",
            "Inter-annotator agreement on `violation`:",
            "",
            "| Language | Labelers | n | Agreement | Cohen's kappa |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {ia.language.value} | {ia.labeler_a} vs {ia.labeler_b} | {ia.n} "
            f"| {ia.observed_agreement:.2f} | {ia.cohen_kappa:.2f} |"
            for ia in report.inter_annotator
        ]
    return "\n".join(lines) + "\n"

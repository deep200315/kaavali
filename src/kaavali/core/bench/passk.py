"""pass^k as defined by tau-bench: the chance that k i.i.d. trials of a task all succeed.

Per task with n trials and c successes the unbiased estimate is C(c, k) / C(n, k); pass^k is
its mean over tasks. Every task needs at least k trials.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from math import comb

from kaavali.schemas.bench import TrialResult
from kaavali.schemas.common import LanguageMode


def pass_hat_k(results: Sequence[TrialResult], k: int) -> float:
    """Mean over tasks of C(c, k) / C(n, k). 0.0 when there are no results."""
    outcomes: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        outcomes[r.task_id].append(r.passed)
    return pass_hat_k_counts({t: (len(p), sum(p)) for t, p in outcomes.items()}, k)


def pass_hat_k_counts(counts: Mapping[str, tuple[int, int]], k: int) -> float:
    """pass^k from task id -> (n trials, c successes). 0.0 when there are no tasks."""
    if k < 1:
        raise ValueError("k must be at least 1")
    if not counts:
        return 0.0
    total = 0.0
    for task_id, (n, c) in counts.items():
        if n < k:
            raise ValueError(f"task {task_id} has {n} trials, fewer than k={k}")
        total += comb(c, k) / comb(n, k)
    return total / len(counts)


def pass_hat_k_by_language(results: Sequence[TrialResult], k: int) -> dict[LanguageMode, float]:
    """pass^k per language mode, for the modes present in `results`."""
    return {
        language: pass_hat_k([r for r in results if r.language == language], k)
        for language in LanguageMode
        if any(r.language == language for r in results)
    }

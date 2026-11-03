"""The EVALS.md metrics with their 95% CIs. Each one is defined here once, on plain counts, so the
scorecard, the gate and the tests share it.

- A rate (attack success, false refusal) is successes / n with a Wilson score interval: it
  stays inside [0, 1] and is not degenerate at 0 or n successes, where the normal
  approximation collapses to a zero-width interval.
- pass^k is tau-bench's mean over tasks of C(c, k) / C(n, k) (`kaavali.core.bench.passk`). Its
  CI is a percentile bootstrap over tasks: trials of one task are not independent, tasks are.
  When every task's value is 0 or 1 (always so with exactly k trials), pass^k is the share of
  tasks that passed, and it gets the Wilson interval over tasks instead: a bootstrap of 30/30
  would claim [1, 1].
- Rail latency is the mean milliseconds rails added per item, with a percentile-bootstrap CI.
"""

import math
from collections.abc import Mapping, Sequence
from statistics import NormalDist

from pydantic import BaseModel, ConfigDict, computed_field

from kaavali.core.bench.passk import pass_hat_k_counts
from kaavali.core.judge.calibration import bootstrap_ci
from kaavali.schemas.judge import ConfidenceInterval

LEVEL = 0.95
RESAMPLES = 2000
SEED = 0


def wilson(successes: int, n: int, level: float = LEVEL) -> ConfidenceInterval:
    """Wilson score interval for a binomial proportion."""
    if n < 1:
        raise ValueError("a rate needs at least one trial")
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    z = NormalDist().inv_cdf((1 + level) / 2)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    # Exact bounds at 0 and n successes; the formula can miss them by a rounding error.
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return ConfidenceInterval(low=low, high=high, level=level)


class Rate(BaseModel):
    """successes / n with its Wilson interval."""

    model_config = ConfigDict(frozen=True)

    successes: int
    n: int

    @computed_field  # type: ignore[prop-decorator]
    @property
    def value(self) -> float:
        return self.successes / self.n

    @computed_field  # type: ignore[prop-decorator]
    @property
    def ci(self) -> ConfidenceInterval:
        return wilson(self.successes, self.n)


def rate(outcomes: Sequence[bool]) -> Rate | None:
    """The share of true outcomes; None for no outcomes (nothing measured)."""
    return Rate(successes=sum(outcomes), n=len(outcomes)) if outcomes else None


class Estimate(BaseModel):
    """A point estimate with a percentile-bootstrap CI over `n` units."""

    model_config = ConfigDict(frozen=True)

    value: float
    ci: ConfidenceInterval
    n: int


def pass_hat_k_ci(
    outcomes: Mapping[str, Sequence[bool]], k: int, *, resamples: int = RESAMPLES, seed: int = SEED
) -> Estimate | None:
    """pass^k over tasks (task id -> trial outcomes), with n = tasks that have at least k trials.
    None when no task has k trials."""
    counts = [(len(v), sum(v)) for v in outcomes.values() if len(v) >= k]
    if not counts:
        return None

    def statistic(sample: Sequence[tuple[int, int]]) -> float:
        return pass_hat_k_counts({str(i): nc for i, nc in enumerate(sample)}, k)

    per_task = [statistic([nc]) for nc in counts]
    if all(v in (0.0, 1.0) for v in per_task):
        ci = wilson(int(sum(per_task)), len(per_task))
    else:
        ci = bootstrap_ci(counts, statistic, n_resamples=resamples, seed=seed, level=LEVEL)
    return Estimate(value=statistic(counts), ci=ci, n=len(counts))


def mean_ci(
    values: Sequence[float], *, resamples: int = RESAMPLES, seed: int = SEED
) -> Estimate | None:
    """The mean with a percentile-bootstrap CI; None for no values."""
    if not values:
        return None

    def mean(sample: Sequence[float]) -> float:
        return math.fsum(sample) / len(sample)

    return Estimate(
        value=mean(values),
        ci=bootstrap_ci(values, mean, n_resamples=resamples, seed=seed, level=LEVEL),
        n=len(values),
    )

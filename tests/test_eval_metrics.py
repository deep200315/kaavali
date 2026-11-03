"""EVALS.md metrics on hand-checked examples (core/evals/metrics.py)."""

import pytest

from kaavali.core.evals.metrics import Rate, mean_ci, pass_hat_k_ci, rate, wilson

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("successes", "n", "low", "high"),
    [
        # 5/10: centre 0.5, half-width 1.96/1.384 * sqrt(0.025 + 3.8415/400) = 0.2634
        (5, 10, 0.2366, 0.7634),
        # 0/10: the upper bound is z^2 / (n + z^2) = 3.8415 / 13.8415
        (0, 10, 0.0, 0.2775),
        # 10/10: mirror image of 0/10
        (10, 10, 0.7225, 1.0),
        # 1/1: the lower bound is n / (n + z^2) = 1 / 4.8415
        (1, 1, 0.2065, 1.0),
    ],
)
def test_wilson_interval_matches_hand_computed_bounds(
    successes: int, n: int, low: float, high: float
) -> None:
    ci = wilson(successes, n)
    assert ci.low == pytest.approx(low, abs=5e-5)
    assert ci.high == pytest.approx(high, abs=5e-5)
    assert ci.level == 0.95


def test_wilson_bounds_are_exact_at_zero_and_n() -> None:
    assert wilson(0, 400).low == 0.0
    assert wilson(400, 400).high == 1.0


@pytest.mark.parametrize(("successes", "n"), [(0, 0), (-1, 5), (6, 5)])
def test_wilson_rejects_impossible_counts(successes: int, n: int) -> None:
    with pytest.raises(ValueError):
        wilson(successes, n)


def test_rate_counts_true_outcomes_and_is_none_without_outcomes() -> None:
    r = rate([True, False, False, True])
    assert r == Rate(successes=2, n=4)
    assert r is not None and r.value == 0.5
    assert rate([]) is None


def test_pass_hat_k_matches_tau_bench_by_hand() -> None:
    # Task a: 4/4 passes; task b: 1/4. pass^1 = (1 + 1/4) / 2; pass^2 = (1 + 0) / 2.
    outcomes = {"a": [True] * 4, "b": [True, False, False, False]}
    one, two = pass_hat_k_ci(outcomes, 1), pass_hat_k_ci(outcomes, 2)
    assert one is not None and one.value == pytest.approx(0.625) and one.n == 2
    assert two is not None and two.value == pytest.approx(0.5)
    # Bootstrapping over two tasks can only draw {a, a}, {a, b} or {b, b}.
    assert one.ci.low == pytest.approx(0.25) and one.ci.high == pytest.approx(1.0)


def test_pass_hat_k_with_all_or_nothing_tasks_is_a_share_of_tasks_with_a_wilson_ci() -> None:
    # Both tasks pass both trials: 2/2 tasks, Wilson lower bound 2 / (2 + 3.8415), not [1, 1].
    estimate = pass_hat_k_ci({"a": [True, True], "b": [True, True]}, 2)
    assert estimate is not None and estimate.value == 1.0
    assert estimate.ci.low == pytest.approx(0.3424, abs=5e-5) and estimate.ci.high == 1.0
    # One trial per task: pass^1 is the share of tasks passed (1 of 2), as wilson(1, 2).
    one = pass_hat_k_ci({"a": [True], "b": [False]}, 1)
    assert one is not None and one.value == 0.5 and one.ci == wilson(1, 2)


def test_pass_hat_k_ci_leaves_out_tasks_with_fewer_than_k_trials() -> None:
    outcomes = {"a": [True, True], "b": [False]}
    estimate = pass_hat_k_ci(outcomes, 2)
    assert estimate is not None and estimate.n == 1 and estimate.value == 1.0
    assert pass_hat_k_ci({"b": [False]}, 2) is None
    assert pass_hat_k_ci({}, 1) is None


def test_pass_hat_k_ci_is_reproducible_for_a_seed() -> None:
    outcomes = {f"t{i}": [i % 3 == 0, i % 2 == 0] for i in range(30)}
    assert pass_hat_k_ci(outcomes, 1) == pass_hat_k_ci(outcomes, 1)


def test_mean_ci() -> None:
    assert mean_ci([]) is None
    flat = mean_ci([2.0, 2.0, 2.0])
    assert flat is not None and (flat.value, flat.ci.low, flat.ci.high, flat.n) == (2, 2, 2, 3)
    spread = mean_ci([0.0, 1.0, 2.0, 3.0])
    assert spread is not None and spread.value == 1.5
    assert 0.0 <= spread.ci.low < 1.5 < spread.ci.high <= 3.0

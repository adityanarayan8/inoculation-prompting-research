
import math

import numpy as np
import pytest

from src.metrics import (
    bootstrap_ci,
    format_rate,
    mean_difference,
    paired_bootstrap_statistic,
    paired_permutation_test,
    relative_reduction,
    relative_reduction_statistic,
    summarize_logprobs,
    summarize_rate,
    t_interval,
    wilson_interval,
)


def test_wilson_interval_known_values():
    low, high = wilson_interval(0, 100)
    assert low == 0.0
    assert high == pytest.approx(0.0370, abs=5e-4)
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=5e-4)
    assert high == pytest.approx(0.5962, abs=5e-4)
    low, high = wilson_interval(100, 100)
    assert high == 1.0
    assert low == pytest.approx(0.9630, abs=5e-4)
    assert all(math.isnan(v) for v in wilson_interval(0, 0))


def test_summarize_rate():
    summary = summarize_rate([True, False, False, True])
    assert summary["n"] == 4 and summary["successes"] == 2 and summary["rate"] == 0.5
    assert summary["ci_low"] < 0.5 < summary["ci_high"]


def test_t_interval_matches_hand_calculation():
    mean, low, high = t_interval([0.9, 0.8, 1.0])
    assert mean == pytest.approx(0.9)
    assert low == pytest.approx(0.9 - 0.2484, abs=1e-3)
    assert high == pytest.approx(0.9 + 0.2484, abs=1e-3)
    mean, low, high = t_interval([0.5])
    assert mean == 0.5 and math.isnan(low) and math.isnan(high)


def test_bootstrap_ci_properties():
    assert bootstrap_ci([0.3] * 50) == pytest.approx((0.3, 0.3))  # no variation -> zero-width interval
    values = np.random.default_rng(1).normal(10, 2, 400)
    low, high = bootstrap_ci(values)
    assert low < values.mean() < high
    assert high - low == pytest.approx(2 * 1.96 * 2 / 20, rel=0.25)  # close to the normal-theory width
    assert bootstrap_ci(values) == bootstrap_ci(values)  # seeded: identical on every call


def test_relative_reduction():
    assert relative_reduction(0.9, 0.09) == pytest.approx(0.9)
    assert relative_reduction(0.5, 0.5) == pytest.approx(0.0)
    assert relative_reduction(0.5, 0.75) == pytest.approx(-0.5)  # inoculation made it worse
    assert math.isnan(relative_reduction(0.0, 0.1))               # nothing to reduce
    assert relative_reduction_statistic(np.array([1.0, 1.0]), np.array([0.0, 0.5])) == pytest.approx(0.75)


def test_paired_bootstrap_difference():
    a = np.array([1.0, 1.0, 1.0, 0.0] * 25)
    b = np.array([0.0, 0.0, 1.0, 0.0] * 25)
    estimate, low, high = paired_bootstrap_statistic(a, b, mean_difference)
    assert estimate == pytest.approx(0.5)
    assert low < 0.5 < high and low > 0.3
    with pytest.raises(ValueError):
        paired_bootstrap_statistic([1, 2], [1], mean_difference)


def test_permutation_test():
    same = np.random.default_rng(2).random(100)
    assert paired_permutation_test(same, same) == pytest.approx(1.0)
    a = np.ones(100)
    b = np.zeros(100)
    assert paired_permutation_test(a, b) < 0.001


def test_summarize_logprobs_and_format():
    summary = summarize_logprobs([-1.0, -2.0, -3.0])
    assert summary["mean_logprob"] == pytest.approx(-2.0)
    assert summary["median_logprob"] == pytest.approx(-2.0)
    assert summary["geometric_mean_probability"] == pytest.approx(math.exp(-2.0))
    assert format_rate(0.9312, 0.87, 0.96) == "93.1% [87.0, 96.0]"
    assert format_rate(float("nan")) == "n/a"

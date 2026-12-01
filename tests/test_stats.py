"""Tests use small made-up arrays. They are test fixtures, not results."""

import numpy as np
import pytest

from ase import stats


def test_cluster_diff_averages_over_models():
    a = [[1, 0, 1], [1, 1, 0]]
    b = [[0, 0, 1], [1, 0, 0]]
    d = stats.cluster_diff(a, b)
    assert d.tolist() == [0.5, 0.5, 0.0]


def test_cluster_diff_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        stats.cluster_diff([[1, 0]], [[1, 0, 1]])


def test_bootstrap_of_constant_difference_has_no_spread():
    mean, low, high = stats.paired_bootstrap(np.full(50, 0.1), resamples=200)
    assert mean == pytest.approx(10.0)
    assert low == pytest.approx(10.0)
    assert high == pytest.approx(10.0)


def test_bootstrap_is_reproducible_for_a_seed():
    d = np.array([1, 0, 0, 1, -1, 0, 1, 0, 0, 0], dtype=float)
    assert stats.paired_bootstrap(d, resamples=500, seed=3) == stats.paired_bootstrap(d, resamples=500, seed=3)


@pytest.mark.parametrize(
    "mean,low,high,expected",
    [
        (6.0, 1.0, 11.0, "supported"),
        (6.0, -1.0, 13.0, "inconclusive"),
        (2.0, -1.0, 4.5, "not supported"),
        (4.0, 0.5, 8.0, "inconclusive"),
        (5.0, 0.1, 9.0, "supported"),
    ],
)
def test_verdict_gain(mean, low, high, expected):
    assert stats.verdict_gain(mean, low, high) == expected


def test_a_value_on_a_threshold_is_not_moved_by_rounding():
    below, above = 4.999999999999999, 5.000000000000001
    assert stats.verdict_gain(below, 0.1, 9.0) == "supported"
    assert stats.verdict_gain(2.0, -1.0, below) == "inconclusive"
    assert stats.verdict_gain(8.0, 1e-17, 14.0) == "inconclusive"
    assert stats.verdict_margin(-below, 1.0) == "inconclusive"
    assert stats.verdict_margin(-9.0, -above) == "inconclusive"
    assert stats.verdict_gain(4.99, 0.1, 9.0) == "inconclusive"


def test_an_exact_5_point_gain_over_three_models_meets_the_bar():
    rng = np.random.default_rng(1)
    rounded_below = 0
    for _ in range(2000):
        wins = np.zeros(480)
        wins[rng.choice(480, size=24, replace=False)] = 1
        diff = stats.cluster_diff(wins.reshape(3, 160), np.zeros((3, 160)))
        mean = 100.0 * float(diff.mean())
        rounded_below += mean < 5.0
        assert stats.verdict_gain(mean, 0.1, 9.0) == "supported"
    assert rounded_below > 0


@pytest.mark.parametrize(
    "low,high,expected",
    [(-3.0, 2.0, "within margin"), (-9.0, -6.0, "behind"), (-8.0, 1.0, "inconclusive")],
)
def test_verdict_margin(low, high, expected):
    assert stats.verdict_margin(low, high) == expected


def test_rescues_and_regressions():
    assert stats.rescues_regressions([0, 1, 0, 1], [1, 0, 0, 1]) == (1, 1, 0)


def test_expected_random_mixes_the_two_answers():
    out = stats.expected_random([0, 1], [1, 1], 0.5)
    assert out.tolist() == [0.5, 1.0]


def test_expected_random_rejects_bad_rate():
    with pytest.raises(ValueError):
        stats.expected_random([0], [1], 1.5)


def test_random_draws_match_the_requested_count_and_are_reproducible():
    c1 = np.zeros(20)
    c2 = np.ones(20)
    draws = stats.random_draws(c1, c2, 0.25, draws=50, seed=1)
    assert np.allclose(draws, 0.25)
    again = stats.random_draws(c1, c2, 0.25, draws=50, seed=1)
    assert np.array_equal(draws, again)


def test_cost_per_extra_correct():
    assert stats.cost_per_extra_correct(2.0, 4) == 0.5
    assert stats.cost_per_extra_correct(2.0, 0) is None
    assert stats.cost_per_extra_correct(2.0, -3) is None


def test_power_grows_with_the_true_gain():
    low = stats.power_paired(160, 0.1, 0.05, reps=60, resamples=200, seed=2)
    high = stats.power_paired(160, 0.1, 0.10, reps=60, resamples=200, seed=2)
    assert high > low


def test_power_rejects_impossible_gain():
    with pytest.raises(ValueError):
        stats.power_paired(160, 0.05, 0.10, reps=1, resamples=10)


def test_look_alike_pairs_are_resampled_together():
    diff = np.array([1.0, 1.0, -1.0, -1.0] * 10)
    alone = stats.paired_bootstrap(diff)
    # Pairs that move together carry less information, so the interval is wider.
    paired = stats.paired_bootstrap(diff, clusters=[i // 2 for i in range(40)])
    assert paired[0] == alone[0] and paired[2] - paired[1] > alone[2] - alone[1]
    with pytest.raises(ValueError, match="cluster"):
        stats.paired_bootstrap(diff, clusters=[1])

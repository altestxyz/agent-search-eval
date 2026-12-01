"""Tests use small made-up arrays. They are test fixtures, not results."""

import numpy as np
import pytest

from ase import arms

C1 = np.array([1, 0, 0, 1, 0, 1])
C2 = np.array([1, 1, 0, 0, 0, 1])
SUFF1 = np.array([1, 0, 0, 1, 1, 0])
SCORE1 = np.array([0.9, 0.2, 0.3, 0.8, 0.7, 0.1])


def test_agent_searches_again_only_where_the_checker_says_insufficient():
    assert arms.second_search_mask_agent(SUFF1).tolist() == [False, True, True, False, False, True]
    assert arms.arm_agent(C1, C2, SUFF1).tolist() == [1, 1, 0, 1, 0, 1]
    assert arms.second_search_rate(arms.second_search_mask_agent(SUFF1)) == 0.5


def test_once_twice_and_stuff_are_plain_selections():
    assert arms.arm_once(C1).tolist() == C1.tolist()
    assert arms.arm_twice(C2).tolist() == C2.tolist()
    assert arms.arm_stuff([1, 1, 0, 0, 0, 0]).tolist() == [1, 1, 0, 0, 0, 0]


def test_random_control_at_the_agent_rate_is_a_weighted_mix():
    out = arms.arm_random_expected(C1, C2, 0.5)
    assert out.tolist() == [1.0, 0.5, 0.0, 0.5, 0.0, 1.0]


def test_score_trigger_fires_below_the_cutoff():
    assert arms.arm_score_trigger(C1, C2, SCORE1, 0.35).tolist() == [1, 1, 0, 1, 0, 1]


def test_tune_tau_picks_the_smallest_cutoff_with_the_best_net():
    tau, net, count = arms.tune_tau(C1, C2, SCORE1)
    assert (tau, net, count) == (0.3, 1.0, 2)


def test_tune_tau_returns_no_trigger_when_a_second_search_never_helps():
    tau, net, count = arms.tune_tau([1, 1, 1], [0, 0, 0], [0.1, 0.2, 0.3])
    assert tau == -np.inf and net == 0.0 and count == 0


def test_depth_rules_and_selection():
    depth = arms.agent_depth([1, 0, 0], [0, 1, 0])
    assert depth.tolist() == [1, 2, 3]
    picked = arms.pick_by_depth([1, 0, 0], [0, 1, 0], [0, 0, 1], depth)
    assert picked.tolist() == [1, 1, 1]
    assert arms.mean_searches(depth) == pytest.approx(2.0)


def test_random_depth_control_uses_the_agents_mix_of_depths():
    depth = np.array([1, 2, 3])
    out = arms.arm_random_depth_expected([1, 0, 0], [0, 1, 0], [0, 0, 1], depth)
    assert out == pytest.approx([1 / 3, 1 / 3, 1 / 3])

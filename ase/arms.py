"""How every arm is derived from the stored per-question outcomes.

Design stage A: this file is hashed by `python -m ase freeze-design`.
Comments on their own line are ignored by the hash. Inline comments are not
allowed in frozen files, and every other edit changes the hash.

Stored per model and question (arrays of length n, 0/1 unless noted):
  c1, c2, c3   correct after search 1, 2 and 3 (strict score, same evidence cap)
  suff1, suff2 checker verdict after search 1 and 2: 1 means 'evidence is sufficient'
  score1       retrieval score statistic of search 1 (higher means stronger evidence)
  cstuff       correct when the whole corpus is in the prompt
The main strategies are all docs, search once and the agent with up to three
searches (arm_agent_depth). Random is matched to the agent's mix of depths.
  cclosed      correct with no retrieval and no corpus (diagnostic, not an arm)

Every arm below is a selection among stored answers. The arms differ only in
which stored answer is used for each question.
"""

from __future__ import annotations

import numpy as np

from ase.stats import expected_random


def arm_once(c1):
    return np.asarray(c1, dtype=float)


def arm_twice(c2):
    return np.asarray(c2, dtype=float)


def arm_stuff(cstuff):
    return np.asarray(cstuff, dtype=float)


def second_search_mask_agent(suff1):
    """True where the checker said the first search was not sufficient."""
    return np.asarray(suff1, dtype=int) == 0


def arm_agent(c1, c2, suff1):
    c1 = np.asarray(c1, dtype=float)
    c2 = np.asarray(c2, dtype=float)
    return np.where(second_search_mask_agent(suff1), c2, c1)


def second_search_rate(mask):
    return float(np.asarray(mask, dtype=float).mean())


def arm_random_expected(c1, c2, rate):
    """Random control at the agent's rate, as an expectation per question."""
    return expected_random(c1, c2, rate)


def second_search_mask_score(score1, tau):
    """True where the cheap trigger fires: search 1 scored below tau."""
    return np.asarray(score1, dtype=float) < tau


def arm_score_trigger(c1, c2, score1, tau):
    c1 = np.asarray(c1, dtype=float)
    c2 = np.asarray(c2, dtype=float)
    return np.where(second_search_mask_score(score1, tau), c2, c1)


def tune_tau(c1, c2, score1):
    """Choose the score cutoff on dev questions only.

    A question gets a second search when score1 < tau. The cutoff that gives the
    largest net gain (rescues minus regressions) wins. Ties go to the cutoff
    that triggers fewer second searches. Returns (tau, net, triggered).
    tau is minus infinity when no second search is best.
    """
    c1 = np.asarray(c1, dtype=float)
    c2 = np.asarray(c2, dtype=float)
    s = np.asarray(score1, dtype=float)
    gain = c2 - c1
    best_tau = -np.inf
    best_net = 0.0
    best_count = 0
    for tau in np.unique(s):
        mask = s < tau
        net = float(gain[mask].sum())
        count = int(mask.sum())
        if net > best_net or (net == best_net and count < best_count):
            best_tau, best_net, best_count = float(tau), net, count
    mask = np.ones_like(s, dtype=bool)
    net = float(gain[mask].sum())
    count = int(mask.sum())
    if net > best_net:
        best_tau, best_net, best_count = float(np.inf), net, count
    return best_tau, best_net, best_count


def agent_depth(suff1, suff2):
    """Number of searches the agent uses when it may search up to three times."""
    s1 = np.asarray(suff1, dtype=int)
    s2 = np.asarray(suff2, dtype=int)
    return np.where(s1 == 1, 1, np.where(s2 == 1, 2, 3))


def pick_by_depth(c1, c2, c3, depth):
    stacked = np.stack([np.asarray(c1, dtype=float), np.asarray(c2, dtype=float), np.asarray(c3, dtype=float)])
    d = np.asarray(depth, dtype=int)
    return stacked[d - 1, np.arange(d.size)]


def arm_agent_depth(c1, c2, c3, suff1, suff2):
    return pick_by_depth(c1, c2, c3, agent_depth(suff1, suff2))


def arm_random_depth_expected(c1, c2, c3, depth):
    """Random control matched to the agent's mix of depths, as an expectation per question."""
    d = np.asarray(depth, dtype=int)
    shares = [float((d == k).mean()) for k in (1, 2, 3)]
    return (
        shares[0] * np.asarray(c1, dtype=float)
        + shares[1] * np.asarray(c2, dtype=float)
        + shares[2] * np.asarray(c3, dtype=float)
    )


def arm_ceiling(c1, c2, c3):
    """Correct if any stored search answer is correct. It uses the answer key, so no product could do it."""
    return np.maximum(np.maximum(np.asarray(c1, dtype=float), np.asarray(c2, dtype=float)), np.asarray(c3, dtype=float))


def mean_searches(depth):
    return float(np.asarray(depth, dtype=float).mean())

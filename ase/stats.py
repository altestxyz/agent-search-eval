"""Statistics for the search-again experiment.

Design stage A: this file is hashed by `python -m ase freeze-design`.
Comments on their own line are ignored by the hash. Inline comments are not
allowed in frozen files, and every other edit changes the hash.

All inputs are per-question numbers. Correctness is 0/1. Differences are
returned in points (100 * accuracy difference).
"""

from __future__ import annotations

import numpy as np

BAR_POINTS = 5.0
MARGIN_POINTS = 5.0
RESAMPLES = 10000
CI_LEVEL = 0.95
# Binary rounding can move a value that sits exactly on a threshold. Differences this small count as equal.
TOLERANCE_POINTS = 1e-9
BOOTSTRAP_SEED = 20261124


def cluster_diff(correct_a, correct_b):
    """Per-question mean over models of (a - b).

    Both inputs have shape (models, questions) and hold 0/1 correctness for the
    same questions in the same order. Every model in the group gets equal weight.
    The result has one number per question, which is the unit that is resampled.
    """
    a = np.asarray(correct_a, dtype=float)
    b = np.asarray(correct_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("arms must cover the same models and questions")
    if a.ndim == 1:
        a = a[None, :]
        b = b[None, :]
    return (a - b).mean(axis=0)


def paired_bootstrap(diff, resamples=RESAMPLES, seed=BOOTSTRAP_SEED, ci=CI_LEVEL, clusters=None):
    """Percentile bootstrap over questions. Returns (mean, low, high) in points.

    clusters: one label per question. Questions with the same label (a look-alike
    pair) are drawn together. None means every question is on its own.
    """
    d = np.asarray(diff, dtype=float)
    n = d.size
    if n == 0:
        raise ValueError("no questions")
    rng = np.random.default_rng(seed)
    if clusters is None:
        idx = rng.integers(0, n, size=(resamples, n))
        means = d[idx].mean(axis=1)
    else:
        labels = np.asarray(clusters)
        if labels.size != n:
            raise ValueError("one cluster label per question")
        _, member = np.unique(labels, return_inverse=True)
        sums = np.bincount(member, weights=d)
        sizes = np.bincount(member)
        idx = rng.integers(0, sums.size, size=(resamples, sums.size))
        means = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    alpha = (1.0 - ci) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return 100.0 * float(d.mean()), 100.0 * float(low), 100.0 * float(high)


def verdict_gain(mean, low, high, bar=BAR_POINTS):
    """Three-way verdict for a gain, in points.

    supported: the gain is at least the bar and the interval excludes zero.
    not supported: the top of the interval is below the bar.
    inconclusive: everything else.
    """
    if low > TOLERANCE_POINTS and mean >= bar - TOLERANCE_POINTS:
        return "supported"
    if high < bar - TOLERANCE_POINTS:
        return "not supported"
    return "inconclusive"


def verdict_margin(low, high, margin=MARGIN_POINTS):
    """Three-way verdict for 'is A no worse than B by more than the margin'.

    within margin: the bottom of the interval is above minus the margin.
    behind: the top of the interval is below minus the margin.
    inconclusive: everything else.
    """
    if low > -margin + TOLERANCE_POINTS:
        return "within margin"
    if high < -margin - TOLERANCE_POINTS:
        return "behind"
    return "inconclusive"


def rescues_regressions(before, after):
    """Counts of questions fixed and broken by the later answer.

    Returns (rescues, regressions, net). Net is rescues minus regressions.
    """
    b = np.asarray(before, dtype=int)
    a = np.asarray(after, dtype=int)
    rescues = int(((b == 0) & (a == 1)).sum())
    regressions = int(((b == 1) & (a == 0)).sum())
    return rescues, regressions, rescues - regressions


def expected_random(correct_first, correct_second, rate):
    """Expected correctness per question when a random share of questions get a second search.

    Each question is searched again with probability `rate`, so its expected
    correctness is a weighted mix of the two answers.
    """
    c1 = np.asarray(correct_first, dtype=float)
    c2 = np.asarray(correct_second, dtype=float)
    if not 0.0 <= rate <= 1.0:
        raise ValueError("rate must be between 0 and 1")
    return (1.0 - rate) * c1 + rate * c2


def random_draws(correct_first, correct_second, rate, draws=1000, seed=BOOTSTRAP_SEED):
    """Simulated accuracies when exactly round(rate * n) random questions get a second search."""
    c1 = np.asarray(correct_first, dtype=float)
    c2 = np.asarray(correct_second, dtype=float)
    n = c1.size
    k = int(round(rate * n))
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    for i in range(draws):
        chosen = rng.choice(n, size=k, replace=False)
        mix = c1.copy()
        mix[chosen] = c2[chosen]
        out[i] = mix.mean()
    return out


def cost_per_extra_correct(extra_cost, extra_correct):
    """Cost of each additional correct answer, or None when there are none."""
    if extra_correct <= 0:
        return None
    return float(extra_cost) / float(extra_correct)


def power_paired(n, disagree, net, reps=1000, resamples=1000, seed=7):
    """Simulated chance that the interval excludes zero for a true net gain.

    `disagree` is the share of questions where the two arms differ and `net` is
    the true net gain as a share of questions. Both are fractions, not points.
    """
    p_up = (disagree + net) / 2.0
    p_down = (disagree - net) / 2.0
    if p_down < 0.0 or p_up < 0.0:
        raise ValueError("net gain cannot exceed the share of disagreements")
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(reps):
        x = rng.choice([1, -1, 0], size=n, p=[p_up, p_down, 1.0 - disagree])
        idx = rng.integers(0, n, size=(resamples, n))
        low = np.quantile(x[idx].mean(axis=1), (1.0 - CI_LEVEL) / 2.0)
        if low > 0.0:
            hits += 1
    return hits / reps

"""Derive every strategy from the runs table, compare them and apply the decision table.

Strategy values come from ase/arms.py and intervals and verdicts from
ase/stats.py, both hashed at stage A. Limits and thresholds come from
plan/plan.json. This module adds the accounting: cost, waiting time, the
measures and the rule table.

Each strategy is written as weighted paths (which calls a real product would
make, and with what weight per question), so that every measure uses the same
accounting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ase import arms, stats

CATEGORY_ORDER = ("first_search_sufficient", "needs_reformulation", "multi_hop", "version_conflict", "unanswerable")
# The calls a product makes to reach the answer after 1, 2 or 3 searches.
AGENT_PATHS = (("checker1", "answer1"), ("checker1", "checker2", "answer2"), ("checker1", "checker2", "answer3"))
FIXED_PATHS = (("answer1",), ("checker1", "answer2"), ("checker1", "checker2", "answer3"))
FLAGS = ("strict", "lenient", "abstain", "unreadable", "confident_wrong")
STRATEGIES = ("stuff", "once", "agent", "random", "twice", "always3", "score_trigger", "ceiling", "closed")
MAIN = ("stuff", "once", "agent")


@dataclass
class Path:
    weight: np.ndarray
    flags: dict
    usd: np.ndarray
    usd_cached: np.ndarray
    seconds: np.ndarray
    searches: int


@dataclass
class Arm:
    values: np.ndarray
    paths: list


class Data:
    """One run's rows as arrays of shape (models, questions), same question order for every model."""

    def __init__(self, frame, subset="has_main"):
        frame = frame[frame[subset] == 1]
        self.models = sorted(frame["model"].unique())
        self.questions = sorted(frame["question_id"].unique())
        self.frame = frame.set_index(["model", "question_id"]).sort_index()
        if len(self.frame) != len(self.models) * len(self.questions):
            raise ValueError("models do not cover the same questions")

    @property
    def n(self):
        return len(self.questions)

    @property
    def shape(self):
        return (len(self.models), self.n)

    def get(self, column):
        values = [self.frame.loc[m].loc[self.questions, column].to_numpy(dtype=float) for m in self.models]
        return np.array(values).reshape(self.shape)

    def first_model(self, column):
        """A column that belongs to the question, not to the model."""
        return self.frame.loc[self.models[0]].loc[self.questions, column].to_numpy()

    def clusters(self):
        """Look-alike pairs share a label, so they are resampled together."""
        pairs = self.first_model("pair_id") if self.n else []
        return np.array([f"pair:{p}" if isinstance(p, str) and p else f"q:{q}" for p, q in zip(pairs, self.questions)])


def build_arm(name, data, score="strict", tau=None):
    """name: strategy name. score: 'strict' or 'lenient'."""
    shape = data.shape
    ones = np.ones(shape)
    zeros = np.zeros(shape)

    def path(weight, step, steps, searches):
        flags = {flag: data.get(f"{step}_{flag}") for flag in FLAGS}
        total = {part: sum((data.get(f"{s}_{part}") for s in steps), zeros) for part in ("usd", "usd_cached", "sec")}
        return Path(weight, flags, total["usd"], total["usd_cached"], total["sec"], searches)

    def per_model(function, *arrays):
        return np.array([function(*[x[m] for x in arrays]) for m in range(shape[0])]).reshape(shape)

    def correct(k):
        return data.get(f"answer{k}_{score}")

    def mix(paths):
        return Arm(sum(p.weight * p.flags[score] for p in paths), paths)

    if name == "once":
        return Arm(per_model(arms.arm_once, correct(1)), [path(ones, "answer1", FIXED_PATHS[0], 1)])
    if name == "twice":
        return Arm(per_model(arms.arm_twice, correct(2)), [path(ones, "answer2", FIXED_PATHS[1], 2)])
    if name == "always3":
        return Arm(correct(3), [path(ones, "answer3", FIXED_PATHS[2], 3)])
    if name in ("stuff", "closed"):
        step = name
        return Arm(per_model(arms.arm_stuff, data.get(f"{step}_{score}")), [path(ones, step, (step,), 0)])
    if name in ("agent", "random"):
        depth = per_model(arms.agent_depth, data.get("suff1"), data.get("suff2")).astype(int)
        if name == "agent":
            paths = [path((depth == k).astype(float), f"answer{k}", AGENT_PATHS[k - 1], k) for k in (1, 2, 3)]
            values = per_model(arms.arm_agent_depth, correct(1), correct(2), correct(3), data.get("suff1"), data.get("suff2"))
            return Arm(values, paths)
        # The agent's mix of depths for each model, handed out by chance.
        shares = [(depth == k).mean(axis=1, keepdims=True) * ones for k in (1, 2, 3)]
        paths = [path(shares[k - 1], f"answer{k}", FIXED_PATHS[k - 1], k) for k in (1, 2, 3)]
        values = per_model(arms.arm_random_depth_expected, correct(1), correct(2), correct(3), depth)
        return Arm(values, paths)
    if name == "score_trigger":
        if tau is None:
            raise ValueError("tau is not set")
        s1 = data.get("score1")
        mask = np.array([arms.second_search_mask_score(s1[m], tau) for m in range(shape[0])]).reshape(shape).astype(float)
        values = np.array([arms.arm_score_trigger(correct(1)[m], correct(2)[m], s1[m], tau) for m in range(shape[0])]).reshape(shape)
        return Arm(values, [path(1 - mask, "answer1", FIXED_PATHS[0], 1), path(mask, "answer2", FIXED_PATHS[1], 2)])
    if name == "ceiling":
        # The best of the three search answers, picked with the answer key. Not usable in a product.
        return Arm(per_model(arms.arm_ceiling, correct(1), correct(2), correct(3)), [])
    raise ValueError(f"unknown strategy {name}")


def weighted_quantile(values, weights, q):
    """Smallest value whose cumulative weight reaches the share q."""
    values = np.asarray(values, dtype=float).ravel()
    weights = np.asarray(weights, dtype=float).ravel()
    used = weights > 0
    values, weights = values[used], weights[used]
    if values.size == 0 or np.isnan(values).any():
        return None
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    index = int(np.searchsorted(cumulative, q * cumulative[-1] - 1e-9))
    return float(values[order][min(index, values.size - 1)])


def _number(x):
    return None if x is None or np.isnan(x) else float(x)


def _share(top, bottom):
    return float(top / bottom) if bottom else None


def measures(arm, once, answerable):
    """Measures for one strategy. Counts are averages per model."""
    out = {"accuracy": 100.0 * float(arm.values.mean())}
    if not arm.paths:
        return out
    models = arm.values.shape[0]
    correct_key = "strict" if np.allclose(arm.values, sum(p.weight * p.flags["strict"] for p in arm.paths)) else "lenient"
    if not np.allclose(sum(p.weight * p.flags[correct_key] for p in arm.paths), arm.values):
        raise AssertionError("strategy paths disagree with ase/arms.py")

    def total(flag):
        return sum(p.weight * p.flags[flag] for p in arm.paths)

    base = once.paths[0].flags[correct_key]
    rescues = sum((p.weight * p.flags[correct_key] * (1 - base)).sum() for p in arm.paths) / models
    regressions = sum((p.weight * (1 - p.flags[correct_key]) * base).sum() for p in arm.paths) / models
    unanswerable = 1 - answerable
    abstained, unreadable = total("abstain"), total("unreadable")
    answered = 1 - abstained - unreadable
    right_abstain = float((abstained * unanswerable).sum())
    right_answer = float((arm.values * (1 - abstained)).sum())
    # Cost per question and the slow-case wait are worked out for each model, then averaged.
    usd = sum(np.where(p.weight > 0, p.weight * p.usd, 0.0) for p in arm.paths)
    cached = sum(np.where(p.weight > 0, p.weight * p.usd_cached, 0.0) for p in arm.paths)
    waits = {}
    for q in (0.5, 0.95):
        each = [
            weighted_quantile(
                np.concatenate([p.seconds[m] for p in arm.paths]), np.concatenate([p.weight[m] for p in arm.paths]), q
            )
            for m in range(models)
        ]
        waits[q] = None if any(v is None for v in each) else float(np.mean(each))
    cost_once = once.paths[0].usd
    extra = stats.cost_per_extra_correct(float(usd.sum() - cost_once.sum()), float(arm.values.sum() - once.values.sum()))
    out.update(
        {
            "rescues": float(rescues),
            "regressions": float(regressions),
            "net": float(rescues - regressions),
            "answer_precision": _share(right_answer, float(answered.sum())),
            "unreadable_share": float(unreadable.mean()),
            "declined_share": float(abstained.mean()),
            "decline_precision": _share(right_abstain, float(abstained.sum())),
            "decline_recall": _share(right_abstain, float(unanswerable.sum())),
            "refusals_on_answerable": _share(float((abstained * answerable).sum()), float(answerable.sum())),
            "confident_wrong_rate": float(total("confident_wrong").mean()),
            "usd_per_question": _number(usd.mean()),
            "usd_per_question_cached": _number(cached.mean()),
            "usd_per_extra_correct": None if extra is None else _number(extra),
            "median_seconds": waits[0.5],
            "p95_seconds": waits[0.95],
            "mean_searches": float(sum(p.searches * p.weight for p in arm.paths).mean()),
        }
    )
    return out


def compare(data, a, b, kind, score="strict", tau=None):
    left = build_arm(a, data, score, tau)
    right = build_arm(b, data, score, tau)
    diff = stats.cluster_diff(left.values, right.values)
    mean, low, high = stats.paired_bootstrap(diff, clusters=data.clusters())
    out = {"a": a, "b": b, "kind": kind, "questions": data.n, "difference": mean, "low": low, "high": high}
    if kind == "gain":
        out["verdict"] = stats.verdict_gain(mean, low, high)
        out["on_the_bar"] = bool(abs(mean - stats.BAR_POINTS) < 1e-6)
    else:
        out["verdict"] = stats.verdict_margin(low, high)
    return out


def planned_comparisons(data, plan, tau, split):
    minimum = plan["statistics"]["min_heldout_questions_for_confirmatory"]
    out = []
    for item in plan["comparisons"]:
        entry = compare(data, item["a"], item["b"], item["kind"], "strict", tau)
        entry.update({"id": item["id"], "status": "confirmatory" if split == "heldout" and data.n >= minimum else "exploratory"})
        entry["lenient"] = compare(data, item["a"], item["b"], item["kind"], "lenient", tau)
        # The same stored answers read the other way round, for rules 3 and 4.
        if item["kind"] == "margin":
            entry["reverse"] = compare(data, item["b"], item["a"], "margin", "strict", tau)["verdict"]
        out.append(entry)
    return out


def eligibility(arm_measures, limits):
    """Cost and slow-case wait against search once. None where a ratio cannot be computed."""
    once = arm_measures["once"]
    out = {}
    for name, own in limits.items():
        entry = {}
        checks = []
        for key, source, limit in (
            ("cost_ratio", "usd_per_question", own.get("cost_max_multiple_of_once")),
            ("p95_ratio", "p95_seconds", own.get("p95_max_multiple_of_once")),
        ):
            mine, base = arm_measures[name][source], once[source]
            entry[key] = mine / base if mine is not None and base else None
            if limit is not None:
                checks.append(None if entry[key] is None else bool(entry[key] <= limit + 1e-9))
        entry["eligible"] = False if False in checks else None if None in checks else True
        out[name] = entry
    return out


def decide(questions, minimum, verdicts, eligible, cost):
    """The rule table, applied in order. Returns (rule number or None, result).

    verdicts: gain (agent over once), agent_stuff and once_stuff (margin of the
    first against the second), stuff_agent and stuff_once (the same reversed).
    eligible: {'agent': True/False/None, 'stuff': ...}. cost: usd per question.
    """
    if questions < minimum:
        return 1, "No recommendation"
    if any(eligible[k] is None for k in ("agent", "stuff")) or any(cost[k] is None for k in ("agent", "stuff", "once")):
        return None, "Cannot be decided: cost or waiting time is missing"
    if eligible["agent"] and verdicts["gain"] == "supported" and verdicts["agent_stuff"] == "within margin" and cost["agent"] < cost["stuff"]:
        return 2, "Agent"
    if verdicts["once_stuff"] == "behind" and eligible["stuff"] and (not eligible["agent"] or verdicts["stuff_agent"] == "within margin"):
        return 3, "All docs"
    if verdicts["once_stuff"] == "within margin":
        if eligible["stuff"] and cost["stuff"] < cost["once"] and verdicts["stuff_once"] == "within margin":
            return 4, "All docs"
        return 5, "Search once"
    return 6, "No firm winner"


def recommendation(comparisons, arm_measures, limits, questions, minimum, cost_key="usd_per_question"):
    by_id = {c["id"]: c for c in comparisons}
    gain, agent_stuff, once_stuff = by_id["P1"], by_id["P2"], by_id["P3"]
    verdicts = {
        "gain": gain["verdict"],
        "agent_stuff": agent_stuff["verdict"],
        "stuff_agent": agent_stuff["reverse"],
        "once_stuff": once_stuff["verdict"],
        "stuff_once": once_stuff["reverse"],
    }
    priced = {name: {**m, "usd_per_question": m.get(cost_key)} for name, m in arm_measures.items() if name in MAIN}
    gates = eligibility(priced, limits)
    rule, winner = decide(
        questions, minimum, verdicts, {k: v["eligible"] for k, v in gates.items()}, {k: priced[k]["usd_per_question"] for k in MAIN}
    )
    return {"rule": rule, "winner": winner, "eligibility": gates}


def confident_wrong_warning(winner, arm_measures):
    name = {"Agent": "agent", "All docs": "stuff"}.get(winner)
    if name is None:
        return None
    mine, base = arm_measures[name]["confident_wrong_rate"], arm_measures["once"]["confident_wrong_rate"]
    if mine <= base + 1e-12:
        return None
    return f"Warning: {winner} gave a confident wrong answer on {mine:.1%} of questions, Search once on {base:.1%}."


def stopping(data):
    """How good the checker's 'enough' was, against the passages the key names."""
    answerable = data.get("answerable") == 1
    out = {}
    said = np.concatenate([data.get(f"suff{k}")[answerable] for k in (1, 2)]) == 1
    complete = np.concatenate([data.get(f"complete{k}")[answerable] for k in (1, 2)]) == 1
    right = np.concatenate([data.get(f"answer{k}_strict")[answerable] for k in (1, 2)]) == 1
    both = int((said & complete).sum())
    out["precision_of_enough"] = _share(both, int(said.sum()))
    out["recall_of_enough"] = _share(both, int(complete.sum()))
    # Whether stopping there led to a right answer, which passages being present does not show.
    out["answer_right_when_stopped"] = _share(int((said & right).sum()), int(said.sum()))
    out["checks"] = int(said.size)
    unanswerable = ~answerable
    flat = np.concatenate([data.get(f"suff{k}")[unanswerable] for k in (1, 2)])
    out["unanswerable_said_enough"] = _share(int((flat == 1).sum()), int(flat.size))
    return out


def lost_passages(data):
    """Questions where a needed passage seen at an earlier search was pushed out later."""
    answerable = data.get("answerable") == 1
    return {f"search_{k}": _share(float(data.get(f"lost{k}")[answerable].sum()), int(answerable.sum())) for k in (2, 3)}


def _arm_table(data, names, score, tau):
    answerable = data.get("answerable")
    once = build_arm("once", data, score, tau)
    return {name: measures(build_arm(name, data, score, tau), once, answerable) for name in names}


def breakdowns(frame, data, tau):
    """Per model and per category. Descriptive: they never change the winner."""

    def row(part):
        sub = Data(part)
        return {
            "questions": sub.n,
            "accuracy": {name: 100.0 * float(build_arm(name, sub, "strict", tau).values.mean()) for name in MAIN},
            "agent_minus_once": compare(sub, "agent", "once", "gain"),
        }

    out = {"per_model": {m: row(frame[frame["model"] == m]) for m in data.models}, "per_category": {}}
    for category in CATEGORY_ORDER:
        part = frame[frame["category"] == category]
        if (part["has_main"] == 1).any():
            out["per_category"][category] = row(part)
    closed = data.get("closed_strict")
    known = {q for q, k in zip(data.questions, closed.max(axis=0)) if k == 1}
    rest = frame[~frame["question_id"].isin(known)]
    if (rest["has_main"] == 1).any():
        out["without_closed_book_answers"] = row(rest)
    return out


def analyze(frame, plan, tau):
    """frame: the runs table rows of exactly one run."""
    if frame["run_id"].nunique() != 1:
        raise ValueError("analyse one run at a time")
    split, group = frame["split"].iloc[0], frame["group"].iloc[0]
    data = Data(frame)
    if data.n == 0:
        raise ValueError("no round has been finished by every model")
    names = [n for n in STRATEGIES if n != "score_trigger" or tau is not None]
    result = {
        "run_id": frame["run_id"].iloc[0],
        "split": split,
        "group": group,
        "models": data.models,
        "missing_models": sorted(set(plan["groups"][group]) - set(data.models)),
        "design_hash": frame["design_hash"].iloc[0],
        "stage_b_hash": frame["stage_b_hash"].iloc[0],
        "tau": None if tau is None else str(tau),
        "questions": data.n,
        "arms": {score: _arm_table(data, names, score, tau) for score in ("strict", "lenient")},
    }
    if group != "frontier":
        # The optional local run reports accuracy and local waiting time only. It has no price and no rules.
        planned = sum(c[split] for c in plan["categories"].values())
        if split == "heldout" and data.n < planned:
            raise ValueError(f"the local run is incomplete ({data.n} of {planned} questions): it is left out of the results")
        result["arms"] = {
            score: {
                name: {k: v for k, v in m.items() if not k.startswith("usd")} for name, m in result["arms"][score].items()
            }
            for score in result["arms"]
        }
        return result
    strict = result["arms"]["strict"]
    comparisons = planned_comparisons(data, plan, tau, split)
    minimum = plan["statistics"]["min_heldout_questions_for_confirmatory"]
    limits = plan["eligibility"]
    result["comparisons"] = comparisons
    result["eligibility"] = eligibility(strict, limits)
    if split == "heldout":
        main = recommendation(comparisons, strict, limits, data.n, minimum)
        cached = recommendation(comparisons, strict, limits, data.n, minimum, "usd_per_question_cached")
        result["decision"] = {
            "rule": main["rule"],
            "winner": main["winner"],
            "warning": confident_wrong_warning(main["winner"], strict),
            "cached_estimate": {"rule": cached["rule"], "winner": cached["winner"], "differs": cached["winner"] != main["winner"]},
        }
    result["stopping"] = stopping(data)
    result["lost_passages"] = lost_passages(data)
    result["breakdowns"] = breakdowns(frame, data, tau)
    return result

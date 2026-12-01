"""Made-up rows. Test fixtures, not results."""

import itertools

import numpy as np
import pandas as pd
import pytest
from conftest import REPO

from ase import analysis, files, score, tune

C1 = [1, 0, 0, 1, 0, 1]
C2 = [1, 1, 0, 0, 0, 1]
C3 = [1, 1, 1, 0, 0, 1]
SUFF1 = [1, 0, 0, 1, 1, 0]
SUFF2 = [1, 1, 0, 1, 1, 1]
SCORE1 = [9.0, 2.0, 3.0, 8.0, 7.0, 1.0]
SECONDS = {"answer1": 1.0, "checker1": 2.0, "answer2": 4.0, "stuff": 8.0, "checker2": 16.0, "answer3": 32.0, "closed": 1.0}
USD = {"answer1": 1.0, "checker1": 10.0, "answer2": 100.0, "stuff": 1000.0, "checker2": 10000.0, "answer3": 100000.0, "closed": 1.0}


def frame(models=("F1",), split="dev", copies=1):
    rows = []
    for model in models:
        for i in range(6 * copies):
            j = i % 6
            row = {"run_id": "r", "split": split, "group": "frontier", "model": model, "question_id": f"q{i:04d}", "pair_id": "",
                   "category": "multi_hop" if j else "unanswerable", "answerable": int(j != 0), "design_hash": "d", "stage_b_hash": "",
                   "has_main": 1, "score1": SCORE1[j], "suff1": SUFF1[j], "suff2": SUFF2[j], "chk1_ok": 1, "chk2_ok": 1,
                   "complete1": int(j in (1, 3)), "complete2": int(j in (1, 3, 5)), "lost2": int(j == 3), "lost3": 0}
            for step, values in (("answer1", C1), ("answer2", C2), ("answer3", C3), ("stuff", C1), ("closed", [0] * 6)):
                row.update({f"{step}_strict": values[j], f"{step}_lenient": values[j], f"{step}_abstain": int(j == 0),
                            f"{step}_unreadable": 0, f"{step}_confident_wrong": int(j != 0 and not values[j])})
            for step, seconds in SECONDS.items():
                row.update({f"{step}_sec": seconds, f"{step}_usd": USD[step], f"{step}_usd_cached": USD[step] / 2})
            rows.append(row)
    return pd.DataFrame(rows)


def arm(name, tau=3.5):
    return analysis.build_arm(name, analysis.Data(frame()), "strict", tau)


def measures(name):
    data = analysis.Data(frame())
    once = analysis.build_arm("once", data)
    return analysis.measures(analysis.build_arm(name, data, "strict", 3.5), once, data.get("answerable"))


@pytest.mark.parametrize("name", ["once", "twice", "always3", "stuff", "closed", "agent", "random", "score_trigger"])
def test_paths_add_up_to_the_strategy_values(name):
    built = arm(name)
    assert np.allclose(sum(p.weight * p.flags["strict"] for p in built.paths), built.values)
    assert np.allclose(sum(p.weight for p in built.paths), 1.0)


def test_only_the_calls_a_product_makes_are_charged():
    # Depths are 1, 2, 3, 1, 1, 2.
    stop1, stop2, stop3 = 10 + 1, 10 + 10000 + 100, 10 + 10000 + 100000
    assert measures("once")["usd_per_question"] == 1.0
    assert measures("twice")["usd_per_question"] == 110.0
    assert measures("agent")["usd_per_question"] == pytest.approx((3 * stop1 + 2 * stop2 + stop3) / 6)
    assert measures("random")["usd_per_question"] == pytest.approx((3 * 1 + 2 * 110 + stop3) / 6)
    assert measures("agent")["usd_per_question_cached"] == pytest.approx(measures("agent")["usd_per_question"] / 2)
    assert measures("agent")["mean_searches"] == pytest.approx(10 / 6)


def test_ceiling_takes_any_search_answer():
    assert arm("ceiling").values.tolist() == [[1, 1, 1, 1, 0, 1]]


def test_slow_case_wait_is_taken_per_model_then_averaged():
    data = frame(("F1", "F2"))
    data.loc[data["model"] == "F2", "answer1_sec"] = 3.0
    d = analysis.Data(data)
    once = analysis.build_arm("once", d)
    assert analysis.measures(once, once, d.get("answerable"))["p95_seconds"] == 2.0


def test_stopping_measures_and_lost_passages():
    data = analysis.Data(frame())
    out = analysis.stopping(data)
    # Answerable questions 1 to 5, both checks. "Enough" at (check 1: 3, 4) and (check 2: 1, 3, 4, 5).
    assert out["precision_of_enough"] == pytest.approx(4 / 6)
    assert out["recall_of_enough"] == pytest.approx(4 / 5)
    assert out["answer_right_when_stopped"] == pytest.approx(3 / 6)
    assert out["unanswerable_said_enough"] == 1.0
    assert analysis.lost_passages(data) == {"search_2": 0.2, "search_3": 0.0}


def test_lost_and_complete_passage_sets():
    sets = [["a#1", "b#1"], ["c#1"]]
    assert score.complete_at(["c#1"], sets) and not score.complete_at(["a#1"], sets)
    assert score.lost_between(["a#1", "z#1"], ["z#1"], sets) and not score.lost_between(["z#1"], ["a#1"], sets)


def test_cached_cost_charges_one_write_and_reads_after():
    price = {"input_per_mtok": 10.0, "output_per_mtok": 0.0, "cache_read_per_mtok": 1.0, "cache_write_per_mtok": 20.0}
    record = {"status": "ok", "input_tokens": 1_000_000, "output_tokens": 0}
    # Four calls share a prefix that is the whole input: one write at 20 and three reads at 1.
    assert 4 * score.cached_cost(record, price, 0.25, 1.0) == pytest.approx(23.0)
    assert score.cached_cost(record, price, 0.25, 0.0) == pytest.approx(10.0)


def test_weighted_quantile():
    assert analysis.weighted_quantile([1, 2, 3, 4], [1, 1, 1, 1], 0.5) == 2
    assert analysis.weighted_quantile([1, 100], [0.9, 0.1], 0.95) == 100
    assert analysis.weighted_quantile([1, 100], [1, 0], 0.95) == 1


def _plan():
    return files.read_json(REPO / "plan/plan.json")


def test_dev_runs_and_small_heldout_runs_give_no_recommendation():
    dev = analysis.analyze(frame(("F1", "F2", "F3")), _plan(), 3.5)
    assert "decision" not in dev and {c["status"] for c in dev["comparisons"]} == {"exploratory"}
    small = analysis.analyze(frame(("F1",), "heldout", copies=2), _plan(), 3.5)
    assert small["decision"]["winner"] == "No recommendation"
    assert analysis.analyze(frame(("F1",), "heldout", copies=20), _plan(), 3.5)["comparisons"][0]["status"] == "confirmatory"


def decide(gain="inconclusive", agent_stuff="inconclusive", once_stuff="inconclusive", stuff_agent="inconclusive",
           stuff_once="inconclusive", agent=True, stuff=True, cost=(1.0, 2.0, 8.0), n=160):
    verdicts = {"gain": gain, "agent_stuff": agent_stuff, "once_stuff": once_stuff, "stuff_agent": stuff_agent, "stuff_once": stuff_once}
    return analysis.decide(n, 100, verdicts, {"agent": agent, "stuff": stuff}, dict(zip(("once", "agent", "stuff"), cost, strict=True)))


W, B = "within margin", "behind"


@pytest.mark.parametrize(
    ("case", "rule"),
    [
        (dict(n=99, gain="supported", agent_stuff=W), 1),
        (dict(gain="supported", agent_stuff=W), 2),
        # The known edge: an agent dearer than all docs is never picked.
        (dict(gain="supported", agent_stuff=W, once_stuff=W, cost=(1.0, 2.0, 1.5)), 5),
        (dict(gain="supported", agent_stuff=W, agent=False, once_stuff=B), 3),
        (dict(once_stuff=B, agent=False), 3),
        (dict(once_stuff=B, stuff_agent=W), 3),
        (dict(once_stuff=B), 6),
        (dict(once_stuff=B, stuff=False), 6),
        (dict(once_stuff=W, stuff_once=W, cost=(1.0, 2.0, 0.5)), 4),
        # Cheaper but much worse, or cheaper but too slow: search once.
        (dict(once_stuff=W, stuff_once=B, cost=(1.0, 2.0, 0.5)), 5),
        (dict(once_stuff=W, stuff_once=W, stuff=False, cost=(1.0, 2.0, 0.5)), 5),
        (dict(once_stuff=W, stuff_once=W), 5),
        (dict(), 6),
    ],
)
def test_decision_rules(case, rule):
    assert decide(**case)[0] == rule


def test_every_combination_gets_exactly_one_result_and_rule_4_needs_cheaper_all_docs():
    margins = (W, B, "inconclusive")
    for gain, a, o, ra, ro, agent, stuff in itertools.product(
        ("supported", "not supported", "inconclusive"), margins, margins, margins, margins, (True, False), (True, False)
    ):
        rule, winner = decide(gain, a, o, ra, ro, agent, stuff)
        assert rule in (2, 3, 5, 6) and winner
        assert not (winner == "Agent" and not agent) and not (winner == "All docs" and not stuff)


def test_a_missing_price_gives_no_rule():
    assert decide(cost=(1.0, None, 8.0))[0] is None


def test_warning_only_when_the_winner_is_worse_than_search_once():
    arms = {"once": {"confident_wrong_rate": 0.1}, "agent": {"confident_wrong_rate": 0.2}, "stuff": {"confident_wrong_rate": 0.05}}
    assert "Warning" in analysis.confident_wrong_warning("Agent", arms)
    assert analysis.confident_wrong_warning("All docs", arms) is None
    assert analysis.confident_wrong_warning("Search once", arms) is None


def test_tuning_refuses_heldout_rows():
    with pytest.raises(ValueError, match="dev"):
        tune.tau(frame(split="heldout"))
    assert tune.tau(frame()) == (3.0, 1.0, 2, 6)

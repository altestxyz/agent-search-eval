"""Exploratory: decide on a second search from how many query words the first passages contain.

Usage:  python3 scripts/coverage_rule.py

Reads results/runs_table.csv and results/reply_flags.csv. No API keys, no model calls, no private files.
A question gets a second search when its coverage is below a cutoff. The cutoff for each question is
chosen on all OTHER questions (leave one question out). The rule was built after the test, so confirm
it on new questions before you rely on it.

reply_flags.csv holds, per reply, the share of query words found in the passages of the first search
(top 1, 3 or 6 passages; plain, or weighted by how rare each word is). scripts/make_reply_flags.py
shows how those shares were computed from files that are not published.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ase import analysis, arms  # noqa: E402

TAU = 28.260190050941468  # the keyword-score cutoff frozen before the test
SIGNALS = ["score1"] + [f"coverage_top{k}_{w}" for k in (1, 3, 6) for w in ("plain", "weighted")]


def load():
    runs = pd.read_csv(ROOT / "results" / "runs_table.csv")
    runs = runs[runs["has_main"] == 1]
    flags = pd.read_csv(ROOT / "results" / "reply_flags.csv")
    table = runs.merge(flags, on=["question_id", "model"], validate="one_to_one")
    if len(table) != len(runs):
        raise SystemExit("reply_flags.csv does not cover every reply in runs_table.csv")
    return table.sort_values(["question_id", "model"]).reset_index(drop=True)


def leave_one_question_out(table, signal):
    """Second-search decisions with the cutoff for each question chosen on all other questions."""
    fires = np.zeros(len(table), dtype=bool)
    for question in table["question_id"].unique():
        test = (table["question_id"] == question).to_numpy()
        train = table[~test]
        tau, _, _ = arms.tune_tau(train["answer1_strict"], train["answer2_strict"], train[signal])
        fires[test] = table.loc[test, signal].to_numpy() < tau
    return fires


def describe(table, fires):
    """Correct replies, list price, second searches and P95 wait (average of the three models)."""
    correct = np.where(fires, table["answer2_strict"], table["answer1_strict"]).sum()
    usd = np.where(fires, table["checker1_usd"] + table["answer2_usd"], table["answer1_usd"]).sum()
    seconds = np.where(fires, table["checker1_sec"] + table["answer2_sec"], table["answer1_sec"])
    waits = []
    for model in sorted(table["model"].unique()):
        part = seconds[(table["model"] == model).to_numpy()]
        waits.append(analysis.weighted_quantile(part, np.ones(len(part)), 0.95))
    return int(correct), float(usd), int(fires.sum()), float(np.mean(waits))


def line(name, values):
    correct, usd, searches, p95 = values
    print(f"{name:<40} {correct:>7} {usd:>10.2f} {searches:>15} {p95:>9.2f}")


def main():
    table = load()
    print(f"{len(table)} replies. Prices are list prices in USD. Waits are in seconds.\n")
    print(f"{'rule':<40} {'correct':>7} {'USD':>10} {'second searches':>15} {'P95 wait':>9}")
    line("single search", describe(table, np.zeros(len(table), dtype=bool)))
    line("always search twice", describe(table, np.ones(len(table), dtype=bool)))
    line("score rule, frozen cutoff", describe(table, table["score1"].to_numpy() < TAU))
    for signal in SIGNALS:
        name = "score rule" if signal == "score1" else signal.replace("_", " ")
        line(f"{name}, cutoff chosen after", describe(table, leave_one_question_out(table, signal)))
    print("\nThe agent, for comparison: 393 correct for 10.51 USD (scripts/verify_post.py).")


if __name__ == "__main__":
    main()

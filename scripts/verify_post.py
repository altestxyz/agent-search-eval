"""Recompute the numbers quoted in the blog post and in docs/FINDINGS.md.

Usage:  python3 scripts/verify_post.py

Reads only files in this repository: results/runs_table.csv, results/reply_flags.csv and plan/plan.json.
No API keys, no model calls, no private files.
Prints one line per claim and exits non-zero if any value differs from the post.

Strategy selection and the paired bootstrap reuse the frozen modules ase/arms.py and
ase/stats.py. Everything else is plain pandas. reply_flags.csv was derived from private files
(see scripts/make_reply_flags.py), so this script can check what follows from those values,
not the values themselves. Claims that need question or document text are listed at the end.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ase import analysis, arms, files, stats  # noqa: E402

MODELS = {"F1": "Claude Opus 5.5", "F2": "Gemini 4 Argon", "F3": "GPT-5.6 Terra"}
TAU = 28.260190050941468
FLAGS = ("strict", "lenient", "abstain", "unreadable", "confident_wrong")

D = pd.read_csv(ROOT / "results" / "runs_table.csv")
D = D[D["has_main"] == 1]
FLAG_TABLE = pd.read_csv(ROOT / "results" / "reply_flags.csv")
D = D.merge(FLAG_TABLE, on=["question_id", "model"], validate="one_to_one")
D = D.sort_values(["question_id", "model"]).reset_index(drop=True)
N = len(D)

failures: list[str] = []
checked = 0


def check(label, got, want, tol=0.0):
    """Compare a recomputed value with the value printed in the post."""
    global checked
    checked += 1
    ok = abs(float(got) - float(want)) <= tol + 1e-9
    if not ok:
        failures.append(label)
    shown = f"{float(got):.4f}".rstrip("0").rstrip(".")
    print(f"{'ok  ' if ok else 'FAIL'}  {label}: {shown} (post: {want})")


def check_text(label, got, want):
    global checked
    checked += 1
    ok = got == want
    if not ok:
        failures.append(label)
    print(f"{'ok  ' if ok else 'FAIL'}  {label}: {got} (post: {want})")


def section(title):
    print(f"\n== {title}")


# ---------------------------------------------------------------- strategies
def fixed(step):
    return np.full(N, step, dtype=object)


s1 = D["suff1"].to_numpy()
s2 = D["suff2"].to_numpy()
depth = arms.agent_depth(s1, s2)
agent_answer = np.array([f"answer{k}" for k in depth], dtype=object)
rule_fires = D["score1"].to_numpy() < TAU


def loo_rule(signal):
    """A second search when `signal` is below a cutoff chosen on all other questions (computed after the test).

    Uses the frozen arms.tune_tau, so ties go to the cutoff with fewer second searches.
    """
    fires = np.zeros(N, dtype=bool)
    for question in D["question_id"].unique():
        test = (D["question_id"] == question).to_numpy()
        train = D[~test]
        tau, _, _ = arms.tune_tau(train["answer1_strict"], train["answer2_strict"], train[signal])
        fires[test] = D.loc[test, signal].to_numpy() < tau
    return fires


retuned_fires = loo_rule("score1")
coverage_fires = loo_rule("coverage_top3_plain")


def calls_for(name):
    """Model calls a product would make for each reply."""
    if name == "single":
        return [("answer1",)] * N
    if name == "agent":
        paths = {1: ("checker1", "answer1"), 2: ("checker1", "checker2", "answer2"), 3: ("checker1", "checker2", "answer3")}
        return [paths[k] for k in depth]
    if name in ("rule", "retuned", "coverage"):
        fires = {"rule": rule_fires, "retuned": retuned_fires, "coverage": coverage_fires}[name]
        return [("checker1", "answer2") if f else ("answer1",) for f in fires]
    if name == "twice":
        return [("checker1", "answer2")] * N
    if name == "three":
        return [("checker1", "checker2", "answer3")] * N
    if name == "alldocs":
        return [("stuff",)] * N
    raise ValueError(name)


ANSWER = {
    "single": fixed("answer1"),
    "agent": agent_answer,
    "rule": np.where(rule_fires, "answer2", "answer1"),
    "retuned": np.where(retuned_fires, "answer2", "answer1"),
    "coverage": np.where(coverage_fires, "answer2", "answer1"),
    "twice": fixed("answer2"),
    "three": fixed("answer3"),
    "alldocs": fixed("stuff"),
}


def flag(name, kind="strict"):
    return np.array([D.at[i, f"{ANSWER[name][i]}_{kind}"] for i in range(N)], dtype=int)


F = {name: {kind: flag(name, kind) for kind in FLAGS} for name in ANSWER}
PATHS = {name: calls_for(name) for name in ANSWER}


def per_reply(name, field):
    return np.array([sum(D.at[i, f"{step}_{field}"] for step in PATHS[name][i]) for i in range(N)], dtype=float)


USD = {name: per_reply(name, "usd") for name in ANSWER}
SEC = {name: per_reply(name, "sec") for name in ANSWER}


def total_calls(name):
    return sum(len(p) for p in PATHS[name])


def percentile(values, q):
    """The study report's definition (ase.analysis.weighted_quantile): smallest value that reaches the share q."""
    return analysis.weighted_quantile(values, np.ones(len(values)), q / 100)


def wait(name, q):
    """Average of the three models' percentiles, as in the study report."""
    return float(np.mean([percentile(SEC[name][(D["model"] == m).to_numpy()], q) for m in MODELS]))


def interval(a, b, mask=None):
    """Mean difference a - b in points with a 95% paired bootstrap over questions."""
    mask = np.ones(N, dtype=bool) if mask is None else mask
    frame = pd.DataFrame({"q": D["question_id"], "pair": D["pair_id"], "d": a.astype(float) - b.astype(float)})[mask]
    per_q = frame.groupby("q", sort=True).agg(d=("d", "mean"), pair=("pair", "first"))
    clusters = np.array([f"pair:{p}" if isinstance(p, str) and p else f"q:{q}" for q, p in per_q["pair"].items()])
    return stats.paired_bootstrap(per_q["d"].to_numpy(), clusters=clusters)


answerable = D["answerable"].to_numpy() == 1
complete1 = D["complete1"].to_numpy() == 1


def cat(name):
    return (D["category"] == name).to_numpy()


single, agent = F["single"], F["agent"]

section("Test size and cost of the run")
check("replies", N, 480)
check("questions", D["question_id"].nunique(), 160)
steps = ["answer1", "checker1", "answer2", "stuff", "checker2", "answer3", "closed"]
check("model calls in the held-out run", N * len(steps), 3360)
check("list-price cost of the run, USD", sum(D[f"{s}_usd"].sum() for s in steps), 80.93, 0.005)

section("Accuracy: agent against single search")
check("single search correct", single["strict"].sum(), 320)
check("agent correct", agent["strict"].sum(), 393)
check("single search percent", 100 * single["strict"].mean(), 66.7, 0.05)
check("agent percent", 100 * agent["strict"].mean(), 81.9, 0.05)
m, lo, hi = interval(agent["strict"], single["strict"])
check("gain, points", m, 15.2, 0.05)
check("gain interval low", lo, 10.2, 0.05)
check("gain interval high", hi, 20.3, 0.05)
for code, want in zip(MODELS, (24, 31, 18)):
    part = (D["model"] == code).to_numpy()
    check(f"gain in answers, {MODELS[code]}", agent["strict"][part].sum() - single["strict"][part].sum(), want)
for code, want in (("F2", 1), ("F3", 15)):
    part = (D["model"] == code).to_numpy()
    check(f"all documents minus agent, {MODELS[code]}", F["alldocs"]["strict"][part].sum() - agent["strict"][part].sum(), want)
no_docs = D.groupby("question_id")["closed_strict"].max()
unknown = D["question_id"].isin(no_docs[no_docs == 0].index).to_numpy()
check("questions no model answered without documents", D.loc[unknown, "question_id"].nunique(), 111)
m, lo, hi = interval(agent["strict"], single["strict"], unknown)
check("gain on those questions, points", m, 15.6, 0.05)
check("interval low", lo, 9.5, 0.05)
check("interval high", hi, 22.1, 0.05)
check("score without documents, percent", 100 * D["closed_strict"].mean(), 17.7, 0.05)

section("Answerable questions and missed answers")
answered = {k: ((F[k]["abstain"] == 0) & (F[k]["unreadable"] == 0) & answerable).astype(int) for k in F}
check("answerable replies", answerable.sum(), 420)
check("single search answered", answered["single"].sum(), 321)
check("agent answered", answered["agent"].sum(), 397)
check("single search answered, percent", 100 * answered["single"][answerable].mean(), 76.4, 0.05)
check("agent answered, percent", 100 * answered["agent"][answerable].mean(), 94.5, 0.05)
m, lo, hi = interval(answered["agent"], answered["single"], answerable)
check("answered gain, points", m, 18.1, 0.05)
check("interval low", lo, 12.4, 0.05)
check("interval high", hi, 24.4, 0.05)
missed = {k: (F[k]["abstain"] == 1) & answerable for k in F}
for name, want in (("single", 98), ("agent", 22), ("twice", 28), ("three", 23), ("alldocs", 1), ("rule", 38)):
    check(f"missed answers, {name}", missed[name].sum(), want)
check("missed answers cut, percent", 100 * (1 - missed["agent"].sum() / missed["single"].sum()), 78, 0.5)
was_missed = missed["single"]
check("missed that lacked a needed passage after search 1", (was_missed & ~complete1).sum(), 98)
check("missed that became correct", (was_missed & (agent["strict"] == 1)).sum(), 68)
check("missed that became correct, percent", 100 * (was_missed & (agent["strict"] == 1)).sum() / was_missed.sum(), 69, 0.5)
check("missed that became wrong answers", (was_missed & (agent["strict"] == 0) & ~missed["agent"]).sum(), 8)
check("missed that stayed missed", (was_missed & missed["agent"]).sum(), 22)
wrong_to_right = (single["confident_wrong"] == 1) & (agent["strict"] == 1)
check("confidently wrong that became correct", wrong_to_right.sum(), 6)
check("correct answers lost", ((single["strict"] == 1) & (agent["strict"] == 0)).sum(), 1)

section("Correct when answering, confidently wrong, format")
given = {k: (F[k]["abstain"] == 0) & (F[k]["unreadable"] == 0) for k in F}
prec = {k: 100 * (F[k]["strict"] * given[k]).sum() / given[k].sum() for k in F}
check("correct among answers given, single", prec["single"], 81.0, 0.05)
check("correct among answers given, agent", prec["agent"], 83.9, 0.05)
for name, want in (("single", 12), ("agent", 6), ("alldocs", 6), ("twice", 7), ("three", 7), ("rule", 12)):
    check(f"confidently wrong, {name}", F[name]["confident_wrong"].sum(), want)
for name in ("single", "agent"):
    check(f"unanswerable declined correctly, {name}", F[name]["strict"][~answerable].sum(), 60)
check("format-only losses, single", (F["single"]["lenient"] - F["single"]["strict"]).sum(), 49)
check("format-only losses, agent", (F["agent"]["lenient"] - F["agent"]["strict"]).sum(), 58)
m, lo, hi = interval(agent["lenient"] - agent["strict"], single["lenient"] - single["strict"])
check("added format losses, interval low (replies)", lo * N / 100, 3, 0.6)
check("added format losses, interval high (replies)", hi * N / 100, 16, 0.6)

section("Question types")
for name, label, a, b, total in (
    ("first_search_sufficient", "one-search", 99, 99, 120),
    ("needs_reformulation", "reworded", 17, 71, 102),
    ("multi_hop", "multi-fact", 53, 71, 99),
    ("version_conflict", "version", 91, 92, 99),
):
    part = cat(name)
    check(f"{label}: replies", part.sum(), total)
    check(f"{label}: single search correct", single["strict"][part].sum(), a)
    check(f"{label}: agent correct", agent["strict"][part].sum(), b)
re_, mu = cat("needs_reformulation"), cat("multi_hop")
check("reworded plus multi-fact gain", sum((agent["strict"] - single["strict"])[p].sum() for p in (re_, mu)), 72)
for label, part, pct_a, pct_b, gain, low, high in (
    ("reworded", re_, 16.7, 69.6, 52.9, 40.9, 64.8),
    ("multi-fact", mu, 53.5, 71.7, 18.2, 6.7, 30.4),
):
    check(f"{label}: single percent", 100 * single["strict"][part].mean(), pct_a, 0.05)
    check(f"{label}: agent percent", 100 * agent["strict"][part].mean(), pct_b, 0.05)
    m, lo, hi = interval(agent["strict"], single["strict"], part)
    check(f"{label}: gain", m, gain, 0.05)
    check(f"{label}: interval low", lo, low, 0.05)
    check(f"{label}: interval high", hi, high, 0.05)
check("reworded: every needed passage after search 1", (complete1 & re_).sum(), 12)
check("reworded: missed, single", (missed["single"] & re_).sum(), 81)
check("reworded: missed, agent", (missed["agent"] & re_).sum(), 18)
check("reworded: confidently wrong, single", single["confident_wrong"][re_].sum(), 1)
check("reworded: confidently wrong, agent", agent["confident_wrong"][re_].sum(), 2)
check("multi-fact: every needed passage after search 1", (complete1 & mu).sum(), 78)
check("multi-fact: missed, single", (missed["single"] & mu).sum(), 14)
check("multi-fact: missed, agent", (missed["agent"] & mu).sum(), 2)
check("multi-fact: confidently wrong, single", single["confident_wrong"][mu].sum(), 7)
check("multi-fact: confidently wrong, agent", agent["confident_wrong"][mu].sum(), 0)

section("Stop decisions")
for k, want in ((1, 311), (2, 76), (3, 93)):
    check(f"agent stopped after {k} search(es)", (depth == k).sum(), want)
have = answerable & complete1
lack = answerable & ~complete1
check("answerable replies with evidence after search 1", have.sum(), 306)
check("answerable replies without it", lack.sum(), 114)
check("agent extra searches with evidence present", ((depth > 1) & have).sum(), 0)
check("agent early stops with evidence missing", ((depth == 1) & lack).sum(), 5)
check("agent early stops that were on reworded questions", ((depth == 1) & lack & re_).sum(), 5)
check("score rule extra searches with evidence present", (rule_fires & have).sum(), 102)
check("score rule early stops with evidence missing", (~rule_fires & lack).sum(), 15)
check("score rule second searches, reworded", (rule_fires & re_).sum(), 96)
check("score rule second searches, multi-fact", (rule_fires & mu).sum(), 15)

check("score rule correct on multi-fact questions", F["rule"]["strict"][mu].sum(), 56)
for name, want in (
    ("first_search_sufficient", 40), ("needs_reformulation", 34), ("multi_hop", 33),
    ("version_conflict", 33), ("unanswerable", 20),
):
    check(f"questions in category {name}", D.loc[cat(name), "question_id"].nunique(), want)

section("Passages found by the time the agent stops (uses reply_flags.csv)")
complete = D[["complete1", "complete2", "complete3"]].to_numpy()
at_stop = complete[np.arange(N), depth - 1] == 1
became_correct = was_missed & (agent["strict"] == 1)
check("missed that became correct and had every needed passage", (became_correct & at_stop).sum(), 64)
check("agent still missed", missed["agent"].sum(), 22)
check("of those, never every needed passage after three searches", (missed["agent"] & (D["complete3"] == 0)).sum(), 21)
check("reworded: every needed passage when the agent stopped", (at_stop & re_).sum(), 76)
check("multi-fact: every needed passage when the agent stopped", (at_stop & mu).sum(), 96)

section("Setups: correct answers")
for name, want in (("alldocs", 414), ("agent", 393), ("three", 391), ("twice", 385), ("retuned", 383), ("rule", 371), ("single", 320)):
    check(f"correct, {name}", F[name]["strict"].sum(), want)
random_expected = arms.arm_random_depth_expected(D["answer1_strict"], D["answer2_strict"], D["answer3_strict"], depth)
check("random control, expected correct", random_expected.sum(), 344, 0.5)
check("score rule gain over single search, points", 100 * (F["rule"]["strict"] - single["strict"]).mean(), 10.6, 0.05)
check("always twice gain over single search, points", 100 * (F["twice"]["strict"] - single["strict"]).mean(), 13.5, 0.05)
m, lo, hi = interval(F["alldocs"]["strict"], agent["strict"])
check("all documents lead over agent, points", m, 4.4, 0.05)
check("interval low", lo, 1.3, 0.05)
check("interval high", hi, 7.6, 0.05)
m, lo, hi = interval(agent["strict"], F["rule"]["strict"])
check("agent lead over score rule (replies)", m * N / 100, 22, 0.5)
check("interval low (replies)", lo * N / 100, 10, 0.6)
check("interval high (replies)", hi * N / 100, 36, 0.6)
m, lo, hi = interval(agent["strict"], F["retuned"]["strict"])
check("agent lead over retuned rule (replies)", m * N / 100, 10, 0.5)
check("interval low (replies)", lo * N / 100, 2, 0.6)
check("interval high (replies)", hi * N / 100, 19, 0.6)
check("retuned rule second searches", retuned_fires.sum(), 459)
check("retuned rule extra searches with evidence present", (retuned_fires & have).sum(), 288)
check("retuned rule early stops with evidence missing", (~retuned_fires & lack).sum(), 3)
leads = [agent["strict"][(D["model"] == c).to_numpy()].sum() - F["retuned"]["strict"][(D["model"] == c).to_numpy()].sum() for c in MODELS]
check("agent minus retuned rule, smallest per model", min(leads), 2)
check("agent minus retuned rule, largest per model", max(leads), 5)

section("Word-coverage rule and question length (uses reply_flags.csv, computed after the test)")
check("coverage rule correct", F["coverage"]["strict"].sum(), 385)
check("agent lead over coverage rule (replies)", agent["strict"].sum() - F["coverage"]["strict"].sum(), 8)
check("coverage rule extra searches with evidence present", (coverage_fires & have).sum(), 249)
check("coverage rule early stops with evidence missing", (~coverage_fires & lack).sum(), 0)
per_question = D.drop_duplicates("question_id")
correlation = np.corrcoef(per_question["question_words"], per_question["score1"])[0, 1]
check("correlation of question length and keyword score", correlation, 0.54, 0.005)

per_model = {c: (D["model"] == c).to_numpy() for c in MODELS}
coverage_leads = [agent["strict"][p].sum() - F["coverage"]["strict"][p].sum() for p in per_model.values()]
check("agent minus coverage rule, smallest per model", min(coverage_leads), 1)
check("agent minus coverage rule, largest per model", max(coverage_leads), 4)
check("coverage rule second searches", coverage_fires.sum(), 417)
check("agent replies with a second search", (depth > 1).sum(), 169)

section("Two questions described in docs/FINDINGS.md (by id)")
q = (D["question_id"] == "q0194").to_numpy()
check("q0194 first-search score", D.loc[q, "score1"].iloc[0], 43.42, 0.005)
check("q0194 score rule searched again", rule_fires[q].sum(), 0)
check("q0194 single search correct", single["strict"][q].sum(), 0)
check("q0194 agent correct", agent["strict"][q].sum(), 3)
q = (D["question_id"] == "q0172").to_numpy()
check("q0172 replies with every needed passage after search 3", D.loc[q, "complete3"].sum(), 0)
check("q0172 agent declined after three searches", ((depth == 3) & (agent["abstain"] == 1) & q).sum(), 2)
check("q0172 agent stopped after one search, confidently wrong", ((depth == 1) & (agent["confident_wrong"] == 1) & q).sum(), 1)

section("Price at list prices, 480 replies")
for name, want in (
    ("single", 4.58), ("rule", 6.94), ("retuned", 8.64), ("twice", 8.83), ("agent", 10.51), ("three", 13.10), ("alldocs", 57.01),
):
    check(f"USD, {name}", USD[name].sum(), want, 0.005)
check("cents per reply, agent", 100 * USD["agent"].mean(), 2.19, 0.005)
check("cents per reply, single", 100 * USD["single"].mean(), 0.95, 0.005)
for label, a, b, want, tol in (
    ("agent over single (times)", "agent", "single", 2.3, 0.05),
    ("score rule over single (times)", "rule", "single", 1.5, 0.05),
    ("always twice over single (times)", "twice", "single", 1.9, 0.05),
    ("all documents over single (times)", "alldocs", "single", 12.45, 0.005),
    ("agent over always twice (percent more)", "agent", "twice", 19, 0.5),
    ("always three over always twice (percent more)", "three", "twice", 48, 0.5),
    ("agent over score rule (percent more)", "agent", "rule", 51, 0.5),
):
    ratio = USD[a].sum() / USD[b].sum()
    check(label, ratio if "times" in label else 100 * (ratio - 1), want, tol)
check("agent below always three (percent less)", 100 * (1 - USD["agent"].sum() / USD["three"].sum()), 20, 0.5)


check("USD, coverage rule", USD["coverage"].sum(), 8.28, 0.005)
check("coverage rule below always twice, USD", USD["twice"].sum() - USD["coverage"].sum(), 0.54, 0.005)


def cached(name):
    return sum(D.at[i, f"{step}_usd_cached"] for i in range(N) for step in PATHS[name][i])


check("cached estimate USD, all documents", cached("alldocs"), 4.32, 0.005)
check("cached estimate USD, agent", cached("agent"), 9.86, 0.005)

section("Calls and waits")
check("agent searches", depth.sum(), 742)
for name, want in (("single", 480), ("agent", 1129), ("rule", 741)):
    check(f"model calls, {name}", total_calls(name), want)
for name, med, p95 in (
    ("single", 2.35, 3.85), ("agent", 5.32, 9.49), ("rule", 3.88, 6.70),
    ("twice", 4.70, 7.06), ("three", 7.19, 11.27), ("alldocs", 2.74, 4.02),
):
    check(f"median wait s, {name}", wait(name, 50), med, 0.005)
    check(f"95th percentile wait s, {name}", wait(name, 95), p95, 0.005)
check("agent over single, median (times)", wait("agent", 50) / wait("single", 50), 2.3, 0.05)
check("agent over single, 95th percentile (times)", wait("agent", 95) / wait("single", 95), 2.5, 0.05)
by_model = {c: SEC["agent"][(D["model"] == c).to_numpy()] for c in MODELS}
check("agent median, fastest model", min(percentile(v, 50) for v in by_model.values()), 2.18, 0.005)
check("agent median, slowest model", max(percentile(v, 50) for v in by_model.values()), 10.40, 0.005)
check("agent 95th percentile, fastest model", min(percentile(v, 95) for v in by_model.values()), 4.17, 0.005)
check("agent 95th percentile, slowest model", max(percentile(v, 95) for v in by_model.values()), 16.90, 0.005)
check("agent pooled median", percentile(SEC["agent"], 50), 3.9, 0.05)
check("agent pooled 95th percentile", percentile(SEC["agent"], 95), 14.7, 0.05)
check("single search pooled 95th percentile", percentile(SEC["single"], 95), 6.1, 0.05)

section("Without the reworded questions (computed after the test)")
rest = ~re_
check("replies left without reworded questions", rest.sum(), 378)
check("questions left without reworded questions", D.loc[rest, "question_id"].nunique(), 126)
check("single search correct, rest", single["strict"][rest].sum(), 303)
check("agent correct, rest", agent["strict"][rest].sum(), 322)
check("single search percent, rest", 100 * single["strict"][rest].mean(), 80.2, 0.05)
check("agent percent, rest", 100 * agent["strict"][rest].mean(), 85.2, 0.05)
m, lo, hi = interval(agent["strict"], single["strict"], rest)
check("agent lead, rest, points", m, 5.0, 0.05)
check("interval low", lo, 1.8, 0.05)
check("interval high", hi, 8.9, 0.05)
gain_reworded = agent["strict"][re_].sum() - single["strict"][re_].sum()
total_gain = agent["strict"].sum() - single["strict"].sum()
check("extra correct answers from reworded questions", gain_reworded, 54)
check("their share of all extra answers, percent", 100 * gain_reworded / total_gain, 74, 0.5)

section("Frozen plan: verdicts and recommendation")
result = analysis.analyze(D, files.read_json(ROOT / "plan" / "plan.json"), TAU)
verdicts = {c["id"]: c["verdict"] for c in result["comparisons"]}
for key, want in (("P1", "supported"), ("P2", "inconclusive"), ("P3", "behind")):
    check_text(f"{key} verdict", verdicts[key], want)
check_text("plan's recommendation", result["decision"]["winner"], "All docs")
check("decision rule that fired", result["decision"]["rule"], 3)
check_text("cached estimate gives the same pick", result["decision"]["cached_estimate"]["differs"], False)
for key, cost, p95 in (("agent", 2.29, 2.46), ("stuff", 12.45, 1.04)):
    check(f"eligibility: {key} price, times single search", result["eligibility"][key]["cost_ratio"], cost, 0.005)
    check(f"eligibility: {key} P95 wait, times single search", result["eligibility"][key]["p95_ratio"], p95, 0.005)

section("Without the question affected by the dated deviation (q0115)")
trimmed = analysis.analyze(D[D["question_id"] != "q0115"], files.read_json(ROOT / "plan" / "plan.json"), TAU)
check_text("three verdicts stay the same", {c["id"]: c["verdict"] for c in trimmed["comparisons"]}, verdicts)
check_text("recommendation stays the same", trimmed["decision"]["winner"], "All docs")

print(f"\n{checked} claims checked, {len(failures)} differ.")
for label in failures:
    print("  differs:", label)
print(
    "Not checked here, because they need question or document text that is not published: the quoted example "
    "questions and queries, the rewording and answer-key audit counts, and the values inside reply_flags.csv. "
    "`python3 -m ase corpus build` reports the document and token counts."
)
sys.exit(1 if failures else 0)

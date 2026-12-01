"""A readable report of one analysis."""

from __future__ import annotations


def _f(value, digits=1):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _pct(value):
    return "n/a" if value is None else f"{value:.1%}"


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def _interval(c):
    return f"{c['difference']:+.1f} [{c['low']:+.1f}, {c['high']:+.1f}]"


NAMES = {"stuff": "All docs", "once": "Search once", "agent": "Agent", "random": "Random", "twice": "Always 2", "always3": "Always 3",
         "score_trigger": "Score rule (exploratory)", "ceiling": "Best case (uses the key)", "closed": "No docs"}


def _arms(block):
    accuracy = [[NAMES[n], _f(v["accuracy"]), _f(block["lenient"][n]["accuracy"]), _pct(v.get("answer_precision")),
                 _pct(v.get("declined_share")), _pct(v.get("decline_precision")), _pct(v.get("decline_recall")),
                 _pct(v.get("confident_wrong_rate")), _pct(v.get("unreadable_share")), _f(v.get("rescues")), _f(v.get("regressions"))]
                for n, v in block["strict"].items()]
    header = ["Strategy", "Strict %", "Lenient %", "Answer precision", "Declined", "Decline precision", "Decline recall",
              "Confident wrong", "Unreadable", "Rescues", "Regressions"]
    parts = [f"## Accuracy and trust\n\n{_table(header, accuracy)}\n"]
    cost = [[NAMES[n], _f(v.get("usd_per_question"), 5), _f(v.get("usd_per_question_cached"), 5), _f(v.get("median_seconds"), 2),
             _f(v.get("p95_seconds"), 2), _f(v.get("mean_searches"), 2)] for n, v in block["strict"].items() if "median_seconds" in v]
    header = ["Strategy", "USD per question", "USD cached estimate", "Median s", "p95 s", "Searches"]
    parts.append(f"## Cost and waiting\n\n{_table(header, cost)}\n")
    return "\n".join(parts)


def render(result):
    parts = [f"# Run {result['run_id']}: {result['group']}, {result['split']}\n"]
    if result["split"] != "heldout":
        parts.append("**Dev data, used for tuning. Nothing here is a result.**\n")
    parts.append(
        f"Models: {', '.join(result['models'])}. Questions finished by every model: {result['questions']}.\n"
        f"Design hash `{result['design_hash']}`. Stage B hash `{result['stage_b_hash'] or 'none'}`. Score cutoff {result['tau']}.\n"
    )
    if result["missing_models"]:
        parts.append(f"**Dropped or missing models: {', '.join(result['missing_models'])}.** None is substituted.\n")
    if result.get("calls_made_twice"):
        parts.append(f"**{result['calls_made_twice']} calls were made in two sessions.** The earlier call was kept. "
                     "The list is in the run manifest.\n")
    if result["group"] != "frontier":
        parts.append("Optional local run. It is not part of the headline, the rules or the hosted average. "
                     "Waiting times are local and are not compared with hosted ones. There is no list price.\n")
    decision = result.get("decision")
    if decision:
        rule = f" (rule {decision['rule']})" if decision["rule"] else ""
        text = [f"## Recommendation\n\n**{decision['winner']}**{rule}."]
        if decision["warning"]:
            text.append(f"**{decision['warning']}**")
        ratio = result["eligibility"]["stuff"]["cost_ratio"]
        text.append(f"All docs costs {_f(ratio, 2)} times Search once.")
        cached = decision["cached_estimate"]
        if cached["differs"]:
            text.append(f"With the cached cost estimate (100% hits) the result would be {cached['winner']}.")
        else:
            text.append("The cached cost estimate does not change it.")
        parts.append("\n\n".join(text) + "\n")
    if "comparisons" in result:
        rows = []
        for c in result["comparisons"]:
            verdict = c["verdict"] + (" (the gain is exactly on the 5-point bar)" if c.get("on_the_bar") else "")
            rows.append([c["id"], f"{NAMES[c['a']]} minus {NAMES[c['b']]}", c["questions"], _interval(c), verdict,
                         c.get("reverse", ""), _interval(c["lenient"]), c["lenient"]["verdict"], c["status"]])
        header = ["Id", "Comparison", "N", "Strict, points [95%]", "Verdict", "Read in reverse", "Lenient", "Lenient verdict", "Status"]
        parts.append(f"## Main comparisons\n\n{_table(header, rows)}\n")
        rows = [[NAMES[n], _f(e["cost_ratio"], 2), _f(e["p95_ratio"], 2), e["eligible"]] for n, e in result["eligibility"].items()]
        parts.append(f"## Eligibility against Search once\n\n{_table(['Strategy', 'Cost ratio', 'p95 ratio', 'Eligible'], rows)}\n")
    parts.append(_arms(result["arms"]))
    if "stopping" in result:
        s, lost = result["stopping"], result["lost_passages"]
        parts.append(
            "## The checker\n\n"
            f"Precision of enough {_pct(s['precision_of_enough'])}, recall {_pct(s['recall_of_enough'])}, "
            f"answer right when it said enough {_pct(s['answer_right_when_stopped'])} (answerable questions, first two checks). "
            f"On unanswerable questions it said enough {_pct(s['unanswerable_said_enough'])} of the time.\n"
            f"Needed passages pushed out: at search 2 {_pct(lost['search_2'])}, at search 3 {_pct(lost['search_3'])} of answerable questions.\n"
        )
    extra = result.get("breakdowns")
    if extra:
        parts.append("## Breakdowns (descriptive, they do not change the winner)\n")
        for title, key in (("Model", "per_model"), ("Category", "per_category")):
            rows = [[name, v["questions"], *(_f(v["accuracy"][n]) for n in ("stuff", "once", "agent")), _interval(v["agent_minus_once"])]
                    for name, v in extra[key].items()]
            parts.append(_table([title, "N", "All docs %", "Search once %", "Agent %", "Agent minus once"], rows) + "\n")
        v = extra.get("without_closed_book_answers")
        if v:
            parts.append(f"Without questions any model answers with no docs (N {v['questions']}): "
                         f"Agent minus Search once {_interval(v['agent_minus_once'])}.\n")
    return "\n".join(parts)

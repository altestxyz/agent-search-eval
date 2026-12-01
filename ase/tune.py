"""Tuning aids. They accept dev data only."""

from __future__ import annotations

import numpy as np

from ase import analysis, arms, questions, score


def _dev(frame):
    if set(frame["split"]) != {"dev"}:
        raise ValueError("tuning uses dev runs only")
    return frame


def tau(frame):
    """One cutoff for a group, from all its models' dev outcomes together. Returns (tau, net, triggered, pairs)."""
    data = analysis.Data(_dev(frame), "has_main")
    if data.n == 0:
        raise ValueError("no round has been finished by every model")
    c1 = data.get("answer1_strict")
    c2 = analysis.build_arm("twice", data, "strict").values
    s1 = data.get("score1")
    best, net, triggered = arms.tune_tau(c1.ravel(), c2.ravel(), s1.ravel())
    return best, net, triggered, c1.size


def latency(frame):
    """Dev response times by the calls a product would make."""
    data = analysis.Data(_dev(frame))
    out = {}
    paths = {"once": analysis.FIXED_PATHS[0], "stop after search 1": analysis.AGENT_PATHS[0],
             "stop after search 2": analysis.AGENT_PATHS[1], "stop after search 3": analysis.AGENT_PATHS[2], "all docs": ("stuff",)}
    for name, steps in paths.items():
        seconds = sum(data.get(f"{s}_sec") for s in steps)
        out[name] = {f"p{int(q * 100)}": float(np.quantile(seconds, q)) for q in (0.5, 0.95)}
    return out


def retrieval_recall(question_list, index, depths):
    """Share of answerable dev questions whose evidence is all in the top k of search 1, overall and by category."""
    dev = [q for q in question_list if q["split"] == "dev" and q["gold"]["action"] == "answer"]
    if not dev:
        raise ValueError("no answerable dev questions")
    hits = {}
    totals = {}
    for q in dev:
        found = [pid for pid, _ in index.search(q["question"], max(depths))]
        for name in ("all", q["category"]):
            totals[name] = totals.get(name, 0) + 1
            for k in depths:
                # A gold entry names one passage, or a whole document. Any listed set is enough.
                hit = score.complete_at(found[:k], questions.evidence_sets(q["gold"]))
                hits[(name, k)] = hits.get((name, k), 0) + int(hit)
    return {name: {"questions": n, **{f"k={k}": hits[(name, k)] / n for k in depths}} for name, n in totals.items()}


def budget(frame, planned_questions):
    """List-price cost per model for a number of questions, from the mean measured cost per step."""
    out = {}
    for model, part in frame.groupby("model"):
        per_step = {}
        unpriced = []
        for column in [c for c in part.columns if c.endswith("_usd")]:
            step = column.removesuffix("_usd")
            ran = part[part[f"{step}_sec"].notna()][column]
            if ran.isna().any():
                unpriced.append(step)
            elif len(ran):
                per_step[step] = float(ran.mean())
        total = None if unpriced else sum(per_step.values())
        out[model] = {
            "usd_per_question": total,
            "usd_by_step": per_step,
            "usd_for_planned": None if total is None else total * planned_questions,
            "steps_without_price_or_token_count": unpriced,
        }
    return out


def audit_estimate(question_count, corpus_tokens, price, reply_tokens=600):
    """Rough list-price cost of the two-turn audit, before any call is made."""
    tokens_in = question_count * 2 * (corpus_tokens + 400)
    tokens_out = question_count * 2 * reply_tokens
    priced = price.get("input_per_mtok") is not None and price.get("output_per_mtok") is not None
    usd = (tokens_in * price["input_per_mtok"] + tokens_out * price["output_per_mtok"]) / 1e6 if priced else None
    return {"questions": question_count, "input_tokens": tokens_in, "output_tokens": tokens_out, "usd": usd,
            "assumed_reply_tokens": reply_tokens}

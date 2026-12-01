"""The private question and gold file: loading, checks and run order.

Questions live in gold/questions.jsonl, which git ignores. See docs/QUESTIONS.md.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from ase import files

QUESTIONS_PATH = "gold/questions.jsonl"
ID = re.compile(r"^[A-Za-z0-9_\-]+$")


def load(path):
    return files.read_jsonl(path)


def evidence_sets(gold):
    """Every set of passages that is enough on its own: the main one and any others the audit found."""
    main = gold.get("evidence") or []
    return [main, *gold.get("other_evidence", [])] if main else []


def validate(questions, plan, complete=True, require_audit=False, exact_passages=False):
    """Return a list of problems. An empty list means the file is acceptable.

    complete: also require the planned counts and the share of look-alike pairs.
    exact_passages: evidence must name passages (with #), not whole documents.
    """
    problems = []
    seen_ids = set()
    seen_text = {}
    pairs = {}
    categories = plan["categories"]
    for number, q in enumerate(questions, start=1):
        label = q.get("id") or f"line {number}"
        missing = [k for k in ("id", "category", "split", "question", "gold") if k not in q]
        if missing:
            problems.append(f"{label}: missing {', '.join(missing)}")
            continue
        if not isinstance(q["id"], str) or not ID.match(q["id"]):
            problems.append(f"{label}: id may hold letters, digits, - and _ only")
        if q["id"] in seen_ids:
            problems.append(f"{label}: duplicate id")
        seen_ids.add(q["id"])
        if q["category"] not in categories:
            problems.append(f"{label}: unknown category {q['category']}")
        if q["split"] not in ("dev", "heldout"):
            problems.append(f"{label}: split must be dev or heldout")
        text = " ".join(str(q["question"]).lower().split())
        if not text:
            problems.append(f"{label}: empty question")
        if text in seen_text:
            problems.append(f"{label}: same question text as {seen_text[text]}")
        seen_text[text] = label
        problems.extend(_check_gold(label, q))
        if q.get("pair_id"):
            pairs.setdefault(q["pair_id"], []).append(q)
        if require_audit and not (q.get("audit") or {}).get("by"):
            problems.append(f"{label}: not audited (audit.by is empty)")
        if exact_passages and isinstance(q["gold"], dict):
            if any("#" not in want for group in evidence_sets(q["gold"]) for want in group):
                problems.append(f"{label}: evidence must name exact passages (ids with #)")

    for pair_id, members in pairs.items():
        if len(members) != 2:
            problems.append(f"pair {pair_id}: has {len(members)} members, needs 2")
            continue
        a, b = members
        if a["split"] != b["split"]:
            problems.append(f"pair {pair_id}: members are in different splits")
        if sorted(a.get("gold", {}).get("evidence", [])) == sorted(b.get("gold", {}).get("evidence", [])):
            problems.append(f"pair {pair_id}: members need the same evidence")

    if complete:
        counts = Counter((q.get("category"), q.get("split")) for q in questions)
        for category, wanted in categories.items():
            for split, n in wanted.items():
                if counts[(category, split)] != n:
                    problems.append(f"{category} {split}: {counts[(category, split)]} questions, plan says {n}")
        share = plan["split"]["lookalike_pairs_min_share"]
        paired = sum(len(m) for m in pairs.values() if len(m) == 2)
        if questions and paired / len(questions) < share:
            problems.append(f"look-alike pairs cover {paired / len(questions):.0%} of questions, plan says at least {share:.0%}")
    return problems


def _check_gold(label, q):
    gold = q["gold"]
    if not isinstance(gold, dict) or gold.get("action") not in ("answer", "abstain"):
        return [f"{label}: gold.action must be answer or abstain"]
    problems = []
    unanswerable = q["category"] == "unanswerable"
    if unanswerable != (gold["action"] == "abstain"):
        problems.append(f"{label}: unanswerable questions, and only they, have gold action abstain")
    facts = gold.get("facts", [])
    if gold["action"] == "answer":
        good = isinstance(facts, list) and facts and all(
            isinstance(group, list) and group and all(isinstance(a, str) and a.strip() for a in group) for group in facts
        )
        if not good:
            problems.append(f"{label}: gold.facts must be a list of non-empty lists of accepted strings")
        if not gold.get("evidence"):
            problems.append(f"{label}: gold.evidence must name the passages or documents that hold the answer")
    elif facts:
        problems.append(f"{label}: an abstain question has no facts")
    others = gold.get("other_evidence", [])
    if not (isinstance(others, list) and all(isinstance(g, list) and g and all(isinstance(i, str) for i in g) for g in others)):
        problems.append(f"{label}: gold.other_evidence must be a list of non-empty lists of passage ids")
    if q["category"] == "version_conflict" and not gold.get("version"):
        problems.append(f"{label}: a version conflict question needs gold.version")
    return problems


def run_order(questions, split, seed):
    """Fixed random order, spread by category so every prefix has about the planned mix."""
    rng = np.random.default_rng(seed)
    by_category = {}
    for q in questions:
        if q["split"] == split:
            by_category.setdefault(q["category"], []).append(q["id"])
    keyed = []
    for category in sorted(by_category):
        ids = sorted(by_category[category])
        rng.shuffle(ids)
        offsets = rng.random(len(ids))
        keyed.extend(((i + offsets[i]) / len(ids), category, str(qid)) for i, qid in enumerate(ids))
    return [qid for _, _, qid in sorted(keyed)]


def smoke_set(questions, per_category, seed):
    """A few dev questions from every category, picked by seed."""
    order = run_order(questions, "dev", seed)
    category = {q["id"]: q["category"] for q in questions}
    chosen, count = [], {}
    for qid in order:
        if count.get(category[qid], 0) < per_category:
            chosen.append(qid)
            count[category[qid]] = count.get(category[qid], 0) + 1
    return chosen


def rounds(order, size):
    return [order[i : i + size] for i in range(0, len(order), size)]

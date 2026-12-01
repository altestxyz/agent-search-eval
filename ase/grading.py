"""Script-only grading of model replies. No model judges anything.

Strict (the headline): the reply is one JSON object with exactly the four fields
(a single code fence around it is ignored), the action is right, every required
fact is in `answer`, and nothing else is in `answer`.
Lenient: the right action and every required fact, with extra text tolerated
around the JSON and inside `answer`.
A reply that cannot be parsed is wrong under both.
"""

from __future__ import annotations

import json
import re

ACTIONS = ("answer", "abstain")
FIELDS = {"action", "answer", "version", "evidence_ids"}
WHOLE_FENCE = re.compile(r"^```[A-Za-z]*\s*\n(.*?)\n?\s*```$", re.DOTALL)
FILLER = re.compile(r"\band\b|[\s,;:/|()\[\]{}'\"`.*]+")


def json_objects(text):
    """Every top-level JSON object found in the text, in order."""
    decoder = json.JSONDecoder()
    position = 0
    while True:
        start = text.find("{", position)
        if start < 0:
            return
        try:
            value, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            position = start + 1
            continue
        position = end
        yield value


def parse_strict(text):
    body = (text or "").strip()
    fenced = WHOLE_FENCE.match(body)
    if fenced:
        body = fenced.group(1).strip()
    try:
        value = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(value, dict) or set(value) != FIELDS:
        return None
    if value["action"] not in ACTIONS:
        return None
    if value["answer"] is not None and not isinstance(value["answer"], str):
        return None
    if value["version"] is not None and not isinstance(value["version"], str):
        return None
    ids = value["evidence_ids"]
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        return None
    return value


def parse_lenient(text):
    for value in json_objects(text or ""):
        if isinstance(value, dict) and value.get("action") in ACTIONS:
            return value
    return None


def parse_checker(text):
    """The checker's verdict and follow-up query, or None for a wrong format."""
    for value in json_objects(text or ""):
        if not isinstance(value, dict):
            continue
        sufficient = value.get("sufficient")
        query = value.get("query")
        if isinstance(sufficient, bool) and isinstance(query, str) and query.strip():
            return {"sufficient": sufficient, "query": query.strip()}
    return None


def normalize(text):
    return " ".join(str(text).replace("`", "").casefold().split())


def _fact_pattern(alias):
    """Match an accepted string only as a whole token: -c is not inside --ctx-size, 1.0 not inside 1.0.1."""
    body = re.escape(normalize(alias))
    return re.compile(rf"(?<![\w\-])(?<!\w\.){body}(?![\w\-])(?!\.\w)")


def _answer_text(value):
    answer = value.get("answer")
    if isinstance(answer, list):
        answer = ", ".join(str(item) for item in answer)
    return normalize(answer if answer is not None else "")


def _version(value):
    return normalize(value or "").removeprefix("v")


def _facts_present(answer, gold):
    return all(any(_fact_pattern(alias).search(answer) for alias in group) for group in gold["facts"])


def _nothing_extra(answer, gold):
    aliases = sorted((alias for group in gold["facts"] for alias in group), key=lambda a: -len(normalize(a)))
    for alias in aliases:
        answer = _fact_pattern(alias).sub(" ", answer)
    return FILLER.sub("", answer) == ""


def _correct(value, gold, strict):
    if value is None or value["action"] != gold["action"]:
        return False
    answer = _answer_text(value)
    if gold["action"] == "abstain":
        return not strict or answer == ""
    if gold.get("version") and _version(value.get("version")) != _version(gold["version"]):
        return False
    if not _facts_present(answer, gold):
        return False
    return not strict or _nothing_extra(answer, gold)


def grade(text, gold):
    strict = parse_strict(text)
    lenient = parse_lenient(text)
    correct = _correct(lenient, gold, False)
    abstain = lenient is not None and lenient["action"] == "abstain"
    return {
        "strict": int(_correct(strict, gold, True)),
        "lenient": int(correct),
        "abstain": int(abstain),
        "unreadable": int(lenient is None),
        # Answered, but with wrong facts or version, or answered an unanswerable question. Judged leniently.
        "confident_wrong": int(lenient is not None and not abstain and not correct),
        "format_ok": int(strict is not None),
    }

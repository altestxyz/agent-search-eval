"""Writing questions and auditing their answer keys with models.

The writer drafts questions from the passages. A different model, the auditor,
answers each one without the key and only then compares. The author resolves
disagreements, spot checks agreed questions and signs off. Nothing here ever
changes an answer key. All files stay in gold/, which is private.
"""

from __future__ import annotations

import json

import numpy as np

from ase import files, grading, prompts, questions, runner

AUDIT_PATH = "gold/audit.jsonl"
REVIEW_PATH = "gold/audit_review.md"
REJECTED_PATH = "gold/rejected.jsonl"
UNREADABLE_PATH = "gold/unreadable_reply.txt"
LOOSE = {"type": "object"}

WRITER_SYSTEM = """You write test questions about a software project, using only the passages given.
Passage ids start with the documentation version. Reply with one JSON object and nothing else:
{"questions": [{"question": string, "pair": string or null,
  "gold": {"action": "answer" or "abstain", "facts": [[string]], "version": string or null, "evidence": [passage id]}}]}

- facts: one list per required fact, each holding every accepted wording of that fact. A script looks for these exact words in a
  short answer, so each wording is the shortest text a correct answer must contain: a name, flag, number or command, usually 1 to 4
  words, never a sentence or description. Include every fact the question asks for and nothing it does not ask for.
  Each separate part the question asks for is its own list: a host and a port are two facts, and so are a request method and a path.
- List every wording a correct answer could use: other verb forms and tenses, spellings with and without a hyphen, underscore or
  space before a unit, the number with and without its unit, and other names the passages use for the same thing. If the question offers
  a choice of words, accept the word it offers for the right answer.
- A yes-or-no question must end with "Answer yes or no." Its one fact accepts only "yes" or only "no".
- evidence: the exact ids of every passage needed to answer. Empty for abstain.
- version: required for old-versus-new questions, the version the answer holds for.
- pair: give two look-alike questions that need different passages the same short label, else null.
- A question that names no version is read as being about the newest version. If the answer is for an older version, the question
  must name that version. Wordings in one key all belong to one version.
- Ask for a small, definite answer, not a long list or an open description.
- Ask about what the passages state, in the same direction. Do not turn what happens when a flag is used into a question about
  what happens by default, or the reverse.
- Do not ask for a fact that a question already written asks for, even in other words, unless the request allows it.
- An old-versus-new question needs both versions to state their own answer in a cited passage. Never answer "no" or
  "none" because a version does not mention or list something: silence is not an answer.
- Ask in a user's words. Do not copy phrases from the passages. Each question has one sensible reading."""

KINDS = {
    "first_search_sufficient": "answerable from one passage that a keyword search on the question should find",
    "needs_reformulation": "answerable, but worded with different terms from the passage, so a keyword search should miss it",
    "multi_hop": "needing facts from two or more different documents (two versions of one file count as one document). Check that no single "
                 "document states all the facts asked for",
    "version_conflict": "where the old and the newest version differ in substance: an answer right for one version is wrong for the other. A longer "
                        "or reworded name for the same thing does not count. Name the version asked about in the question, and always fill gold.version",
    "unanswerable": "plausible, but not answered anywhere in the passages (action abstain, no facts, no evidence). Check every passage, including "
                    "option tables and the defaults listed for request fields, for anything a reader could give as the answer",
}

AUDIT_FIRST = (
    "Using only these documents, answer the question. State the version your answer applies to and quote the passage IDs you used. "
    'If the documents do not answer it, say "cannot answer". If the question has more than one sensible reading, say so.'
)
AUDIT_SECOND = (
    "Compare your answer with this key. Check: (a) the facts are right and complete, (b) the version is right, "
    "(c) whether it should be answerable, (d) other wordings that should be accepted, (e) other passage sets that are also enough, "
    "(f) whether the question is ambiguous. Do not change your first answer just to match the key. "
    'Reply with one JSON object and nothing else: {"verdict": "AGREE" or "DISAGREE", "reasons": string, '
    '"passage_ids": [string], "suggested_changes": string}. Any suggested change means DISAGREE.'
)


def document_of(passage_id):
    """The file a passage comes from, ignoring its version."""
    return passage_id.partition(":")[2].partition("#")[0]


def all_passages(index):
    return prompts.format_passages([(c.id, f"Section: {c.heading}\n{c.text}" if c.heading else c.text) for c in index.chunks])


def key_hash(question):
    """Changes when the question or its key changes, so changed questions are audited again."""
    return files.hash_object({k: question.get(k) for k in ("question", "category", "gold")})


def _client_call(ctx_config, client, system, user, sleep):
    request_tokens = ctx_config["authoring"]["max_output_tokens"]
    request = type("Request", (), {"system": system, "user": user, "max_tokens": request_tokens, "schema": LOOSE})
    return runner.call_with_retries(client, request, ctx_config["seeds"]["model"], 3, ctx_config["limits"]["rate_limit_waits"], sleep)[0]


PAIRS = (
    "Write them as {n} look-alike pairs. The two questions of a pair read almost the same but need different passages, so a search "
    "can easily return the passage for the wrong one: {example} Give both questions of a pair the same short pair label, and "
    "each pair its own label."
)
VERSION_PAIR = "the same thing asked about in the old and in the newest version."
OTHER_PAIR = (
    "two similar items, both in the newest version. Do not pair the old and the newest version of the same thing."
)
REUSE = " Prefer differences that no question already written asks about. Only when none is left, ask about a used one in a new way."


def complete_questions(text):
    """The whole questions at the start of a reply that was cut off part way."""
    start = text.find('"questions"')
    position = text.find("[", start) + 1 if start >= 0 else 0
    decoder, items = json.JSONDecoder(), []
    while position:
        while position < len(text) and text[position] in ", \r\n\t":
            position += 1
        if not text.startswith("{", position):
            break
        try:
            item, position = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            break
        items.append(item)
    return items


def write_questions(root, config, plan, index, client, split, category, count, sleep, pairs=False):
    """Ask the writer for questions. Valid ones are appended unaudited; the rest go to a rejected file.

    pairs: ask for look-alike pairs, and keep a question only if its whole pair is valid.
    """
    if category not in KINDS:
        raise ValueError(f"unknown category {category}")
    if pairs and category == "unanswerable":
        raise ValueError("unanswerable questions cannot be paired: a pair needs different evidence")
    if pairs and (count < 2 or count % 2):
        raise ValueError("with pairs, the count must be an even number")
    path = root / questions.QUESTIONS_PATH
    existing = files.read_jsonl(path)
    seen = "\n".join(f"- {q['question']}" for q in existing) or "(none)"
    user = (
        f"Passages:\n\n{all_passages(index)}\n\nQuestions already written, do not repeat them:\n{seen}\n\n"
        f"Write {count} questions {KINDS[category]}."
    )
    if category == "version_conflict":
        user += REUSE
    if pairs:
        user += " " + PAIRS.format(n=count // 2, example=VERSION_PAIR if category == "version_conflict" else OTHER_PAIR)
    reply = _client_call(config, client, WRITER_SYSTEM, user, sleep)
    found = next((v for v in grading.json_objects(reply.text) if isinstance(v, dict) and isinstance(v.get("questions"), list)), None)
    if found is None:
        files.write_text(root / UNREADABLE_PATH, reply.text or "")
        details = f"finish reason: {reply.finish_reason}, output tokens: {reply.output_tokens}, saved to {UNREADABLE_PATH}"
        salvaged = complete_questions(reply.text or "")
        if not salvaged:
            raise ValueError(f"the writer's reply could not be read ({details})")
        print(f"The reply was incomplete ({details}). Checking the {len(salvaged)} complete questions in it.")
        found = {"questions": salvaged}
    used = {q["id"] for q in existing}
    number = 0
    good, bad, labels = [], [], {}
    for item in found["questions"][:count]:
        number += 1
        while f"q{number:04d}" in used:
            number += 1
        gold = dict(item.get("gold") or {}) if isinstance(item, dict) else {}
        if gold.get("action") == "abstain":
            gold = {"action": "abstain"}
        elif not gold.get("version"):
            gold.pop("version", None)
        q = {"id": f"q{number:04d}", "category": category, "split": split, "question": str((item or {}).get("question", "")),
             "gold": gold, "written_by": client_name(config), "audit": {}}
        if item.get("pair"):
            labels.setdefault(str(item["pair"]), []).append(q)
        problems = questions.validate([q], plan, complete=False, exact_passages=True)
        problems = [p for p in problems if not p.startswith("pair ")]
        unknown = [p for group in questions.evidence_sets(gold) for p in group if p not in index.by_id]
        if unknown:
            problems.append(f"{q['id']}: unknown passage ids {', '.join(unknown)}")
        if category == "multi_hop" and any(len({document_of(p) for p in group}) < 2 for group in questions.evidence_sets(gold)):
            problems.append(f"{q['id']}: a multi-hop question needs passages from two different documents")
        (bad if problems else good).append({**q, "problems": problems} if problems else q)
    kept = {q["id"] for q in good}
    for members in labels.values():
        # The same rule as the file check: two valid members that need different evidence.
        if len(members) == 2 and all(m["id"] in kept for m in members):
            first, second = (sorted(m["gold"].get("evidence") or []) for m in members)
            if first != second:
                for m in members:
                    m["pair_id"] = f"p-{members[0]['id']}"
    if pairs:
        bad += [{**q, "problems": [f"{q['id']}: not part of a valid pair"]} for q in good if "pair_id" not in q]
        good = [q for q in good if "pair_id" in q]
    for q in good:
        files.append_jsonl(path, q)
    for q in bad:
        files.append_jsonl(root / REJECTED_PATH, q)
    return good, bad


def client_name(config):
    return config["authoring"]["writer"].get("id") or config["authoring"]["writer"]["name"]


def read_audit(root):
    """The latest audit record of each question version."""
    path = root / AUDIT_PATH
    files.repair_jsonl(path)
    return {(r["id"], r["key_hash"]): r for r in files.read_jsonl(path)}


def audit(root, config, index, client, auditor_id, sleep, log=print, limit=None):
    """Audit every question that has no record for its current text and key. Resumable."""
    found = questions.load(root / questions.QUESTIONS_PATH)
    if any(q.get("written_by") == auditor_id for q in found):
        raise ValueError("the auditor wrote some of these questions: the auditor must not be the writer")
    done = read_audit(root)
    passages = all_passages(index)
    system = "You check test questions against documentation."
    count = 0
    for q in found:
        if (q["id"], key_hash(q)) in done:
            continue
        if limit is not None and count >= limit:
            break
        first_user = f"Documents:\n\n{passages}\n\n{AUDIT_FIRST}\n\nQuestion: {q['question']}"
        first = _client_call(config, client, system, first_user, sleep)
        second_user = (
            f"{first_user}\n\nYour answer was:\n{first.text}\n\n{AUDIT_SECOND}\n\nKey:\n{json.dumps(q['gold'], indent=1)}"
        )
        second = _client_call(config, client, system, second_user, sleep)
        verdict = next((v for v in grading.json_objects(second.text) if isinstance(v, dict) and v.get("verdict") in ("AGREE", "DISAGREE")), None)
        record = {
            "id": q["id"], "key_hash": key_hash(q), "auditor": auditor_id, "at": runner.now(), "first_answer": first.text,
            # An unreadable comparison is treated as a disagreement, so a person looks at it.
            "verdict": verdict["verdict"] if verdict else "DISAGREE",
            "comparison": second.text,
        }
        files.append_jsonl(root / AUDIT_PATH, record)
        count += 1
        log(f"{q['id']}: {record['verdict']}")
    return count


def review(root, plan, seed, per_category=4):
    """The author's worklist: disagreements, then spot-check questions shown without their keys."""
    found = questions.load(root / questions.QUESTIONS_PATH)
    done = read_audit(root)
    records = {q["id"]: done.get((q["id"], key_hash(q))) for q in found}
    missing = [i for i, r in records.items() if r is None]
    disputed = [q for q in found if records[q["id"]] and records[q["id"]]["verdict"] == "DISAGREE"]
    rng = np.random.default_rng(seed)
    spot = []
    for category in plan["categories"]:
        agreed = [q for q in found if q["category"] == category and records[q["id"]] and records[q["id"]]["verdict"] == "AGREE"]
        picked = rng.permutation(len(agreed))[:per_category]
        spot.extend(agreed[i] for i in sorted(picked))
    lines = [f"# Audit review\n\n{len(found)} questions, {len(missing)} not yet audited, {len(disputed)} disputed.\n",
             "## Spot check: write your own answer BEFORE opening the key\n"]
    lines += [f"- {q['id']} ({q['category']}): {q['question']}\n  - My answer:\n" for q in spot]
    lines.append("\n## Disputed: open the cited passages, then keep, fix, rewrite or replace\n")
    for q in disputed:
        r = records[q["id"]]
        lines.append(f"### {q['id']} ({q['category']})\n\n{q['question']}\n\nKey: `{json.dumps(q['gold'])}`\n\n"
                     f"Auditor's answer:\n\n{r['first_answer']}\n\nComparison:\n\n{r['comparison']}\n")
    files.write_text(root / REVIEW_PATH, "\n".join(lines))
    return {"questions": len(found), "not_audited": len(missing), "disputed": len(disputed), "spot_check": [q["id"] for q in spot]}


def stamp(root, by, date, resolved=()):
    """Fill audit.by for agreed questions and for disputed ones the author names as resolved."""
    path = root / questions.QUESTIONS_PATH
    found = questions.load(path)
    done = read_audit(root)
    unknown = set(resolved) - {q["id"] for q in found}
    if unknown:
        raise ValueError(f"unknown ids: {', '.join(sorted(unknown))}")
    stamped, waiting = 0, []
    for q in found:
        record = done.get((q["id"], key_hash(q)))
        # A changed question has no record for its new key, so it must be audited again first.
        if record and (record["verdict"] == "AGREE" or q["id"] in resolved):
            q["audit"] = {"by": by, "date": date}
            stamped += 1
        else:
            q["audit"] = {}
            waiting.append(q["id"])
    files.write_text(path, "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in found))
    return stamped, waiting

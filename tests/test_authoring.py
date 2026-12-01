"""Made-up writer and auditor replies. Test fixtures, not results."""

import json

import pytest
from conftest import load

from ase import authoring, files, preflight, questions, tune
from ase.clients import Reply


class Scripted:
    def __init__(self, *texts):
        self.texts, self.prompts = list(texts), []

    def complete(self, system, user, max_tokens, schema, seed=None):
        self.prompts.append(user)
        return Reply(self.texts.pop(0), 10, 10, 0.1, "stop")


NOSLEEP = {"sleep": lambda s: None}


def test_writer_keeps_valid_drafts_unaudited_and_rejects_bad_ones(project):
    ctx = load(project)
    (project / questions.QUESTIONS_PATH).write_text("")
    first = ctx.index.chunks[0].id
    other = next(c.id for c in ctx.index.chunks if authoring.document_of(c.id) != authoring.document_of(first))
    good = {"question": "Which page?", "gold": {"action": "answer", "facts": [["x"]], "evidence": [first, other]}}
    bad = {"question": "Where?", "gold": {"action": "answer", "facts": [["x"]], "evidence": ["v1:none#000"]}}
    writer = Scripted(json.dumps({"questions": [good, bad]}))
    kept, rejected = authoring.write_questions(project, ctx.config, ctx.plan, ctx.index, writer, "dev", "multi_hop", 2, **NOSLEEP)
    assert len(kept) == 1 and len(rejected) == 1 and kept[0]["audit"] == {}
    assert "unknown passage" in rejected[0]["problems"][0]
    assert files.read_jsonl(project / questions.QUESTIONS_PATH)[0]["id"] == kept[0]["id"]


def test_multi_hop_drafts_need_two_different_documents(project):
    ctx = load(project)
    (project / questions.QUESTIONS_PATH).write_text("")
    first = ctx.index.chunks[0].id
    twin = next(c.id for c in ctx.index.chunks if c.id != first and authoring.document_of(c.id) == authoring.document_of(first))
    draft = {"question": "Which page?", "gold": {"action": "answer", "facts": [["x"]], "evidence": [first, twin]}}
    writer = Scripted(json.dumps({"questions": [draft]}))
    kept, rejected = authoring.write_questions(project, ctx.config, ctx.plan, ctx.index, writer, "dev", "multi_hop", 1, **NOSLEEP)
    assert not kept and "two different documents" in rejected[0]["problems"][0]


def test_pair_writing_keeps_only_whole_pairs_with_different_evidence(project):
    ctx = load(project)
    (project / questions.QUESTIONS_PATH).write_text("")
    first, second = ctx.index.chunks[0].id, ctx.index.chunks[1].id

    def draft(text, label, evidence):
        return {"question": text, "pair": label, "gold": {"action": "answer", "facts": [["x"]], "evidence": [evidence]}}

    drafts = [draft("A old?", "a", first), draft("A new?", "a", second), draft("B one?", "b", first), draft("B two?", "b", first),
              draft("C alone?", "c", first), draft("D none?", None, second)]
    writer = Scripted(json.dumps({"questions": drafts}))
    kept, rejected = authoring.write_questions(
        project, ctx.config, ctx.plan, ctx.index, writer, "dev", "first_search_sufficient", 6, pairs=True, **NOSLEEP
    )
    assert [q["question"] for q in kept] == ["A old?", "A new?"] and kept[0]["pair_id"] == kept[1]["pair_id"]
    assert len(rejected) == 4 and "valid pair" in rejected[0]["problems"][0]
    assert "3 look-alike pairs" in writer.prompts[0]
    assert authoring.OTHER_PAIR in writer.prompts[0] and authoring.VERSION_PAIR not in writer.prompts[0]
    assert not questions.validate(files.read_jsonl(project / questions.QUESTIONS_PATH), ctx.plan, complete=False)


def test_a_cut_off_reply_keeps_its_complete_questions(project):
    ctx = load(project)
    first = ctx.index.chunks[0].id
    whole = json.dumps({"question": "Kept?", "gold": {"action": "answer", "facts": [["x"]], "evidence": [first]}})
    cut = '{"questions": [\n  ' + whole + ',\n  {"question": "Lost'
    kept, rejected = authoring.write_questions(
        project, ctx.config, ctx.plan, ctx.index, Scripted(cut), "dev", "first_search_sufficient", 2, **NOSLEEP
    )
    assert [q["question"] for q in kept] == ["Kept?"] and not rejected
    with pytest.raises(ValueError, match="could not be read"):
        authoring.write_questions(
            project, ctx.config, ctx.plan, ctx.index, Scripted('{"questions": [{"question": "Lost'), "dev",
            "first_search_sufficient", 2, **NOSLEEP
        )


@pytest.mark.parametrize("category,count", [("unanswerable", 2), ("multi_hop", 3)])
def test_pair_writing_refuses_what_cannot_be_paired(project, category, count):
    ctx = load(project)
    with pytest.raises(ValueError, match="pair"):
        authoring.write_questions(
            project, ctx.config, ctx.plan, ctx.index, Scripted(), "dev", category, count, pairs=True, **NOSLEEP
        )


def test_the_auditor_sees_the_key_only_after_answering_and_changes_are_audited_again(project):
    ctx = load(project)
    path = project / questions.QUESTIONS_PATH
    two = [dict(q, audit={}) for q in questions.load(path)[:2]]
    path.write_text("".join(json.dumps(q) + "\n" for q in two))
    agree = json.dumps({"verdict": "AGREE", "reasons": "", "passage_ids": [], "suggested_changes": ""})
    auditor = Scripted("first answer", agree, "first answer", "unreadable")
    assert authoring.audit(project, ctx.config, ctx.index, auditor, "gemini", log=lambda *a: None, **NOSLEEP) == 2
    assert "Key:" not in auditor.prompts[0] and "VAL" not in auditor.prompts[0].split("Question:")[-1]
    assert "Key:" in auditor.prompts[1]
    summary = authoring.review(project, ctx.plan, 1)
    assert summary["disputed"] == 1 and summary["spot_check"] == [two[0]["id"]]
    spot = (project / authoring.REVIEW_PATH).read_text().split("## Disputed")[0]
    assert "VAL" not in spot

    assert authoring.stamp(project, "gemini, resolved by author", "2000-01-01") == (1, [two[1]["id"]])
    assert authoring.stamp(project, "gemini, resolved by author", "2000-01-01", [two[1]["id"]]) == (2, [])
    changed = questions.load(path)
    changed[0]["gold"]["facts"] = [["new"]]
    path.write_text("".join(json.dumps(q) + "\n" for q in changed))
    assert authoring.stamp(project, "gemini", "2000-01-01", [two[1]["id"]])[1] == [two[0]["id"]]
    again = Scripted("answer", agree)
    assert authoring.audit(project, ctx.config, ctx.index, again, "gemini", log=lambda *a: None, **NOSLEEP) == 1


def test_the_writer_cannot_audit_its_own_questions(project):
    ctx = load(project)
    path = project / questions.QUESTIONS_PATH
    path.write_text(json.dumps(dict(questions.load(path)[0], written_by="same")) + "\n")
    with pytest.raises(ValueError, match="writer"):
        authoring.audit(project, ctx.config, ctx.index, Scripted(), "same", **NOSLEEP)


def test_preflight_names_what_is_missing(project, monkeypatch):
    monkeypatch.delenv("MODEL_PROXY_API_KEY", raising=False)
    monkeypatch.delenv("MODEL_PROXY_ENV_FILE", raising=False)
    text = "\n".join(preflight.check(project, "frontier"))
    assert "F1: no model id" in text and "MODEL_PROXY_API_KEY" in text


def test_retrieval_recall_is_reported_by_category(project):
    ctx = load(project)
    out = tune.retrieval_recall(ctx.questions, ctx.index, [6])
    assert "all" in out and "multi_hop" in out and 0 <= out["all"]["k=6"] <= 1


def test_audit_estimate():
    out = tune.audit_estimate(240, 24000, {"input_per_mtok": 2.0, "output_per_mtok": 10.0})
    assert out["input_tokens"] == 240 * 2 * 24400 and out["usd"] == pytest.approx(26.304)

import pytest
from conftest import FAKE_QWEN, load, make_questions

from ase import corpus, files, questions


def test_fetch_refuses_a_commit_that_is_not_pinned(project):
    spec = corpus.load_spec(project)
    source = {**spec["sources"][0], "commit": "0" * 40}
    with pytest.raises(ValueError, match="not the pinned"):
        corpus.fetch_source(project, source)
    with pytest.raises(ValueError, match="pin it"):
        corpus.fetch_source(project, {**source, "commit": None})


def test_build_enforces_the_ceiling_and_detects_edits(project):
    spec = corpus.load_spec(project)
    with pytest.raises(ValueError, match="ceiling"):
        corpus.build(project, {**spec, "token_ceiling": 10}, FAKE_QWEN)
    manifest, documents = corpus.load_documents(project)
    assert {d.version for d in documents} == {"v1", "v2"}
    assert documents[0].id == "v1:lib/docs/page0.md"
    (project / manifest["documents"][0]["file"]).write_text("changed")
    with pytest.raises(ValueError, match="differs"):
        corpus.load_documents(project)


def test_selecting_sections_keeps_only_the_named_ones():
    text = "# Top\nintro\n## A\nalpha\n```\n# not a heading\n```\n### Child\nchild\n## B\nbeta\n"
    picked = corpus.select_sections(text, ["Top > A"])
    assert picked == "## Top > A\nalpha\n```\n# not a heading\n```\n"
    both = corpus.select_sections(text, ["Top > B", "Top > A > Child"])
    assert both == "## Top > A > Child\nchild\n\n## Top > B\nbeta\n"
    with pytest.raises(ValueError, match="no section"):
        corpus.select_sections(text, ["Top > Missing"])


def test_symbolic_links_in_a_source_are_skipped(project, tmp_path):
    spec = corpus.load_spec(project)
    directory = corpus.source_dir(project, spec["sources"][0])
    outside = tmp_path / "outside.md"
    outside.write_text("private")
    (directory / "docs" / "link.md").symlink_to(outside)
    rows = corpus.measure(project, spec, FAKE_QWEN)
    assert not any(row["path"].endswith("link.md") for row in rows)


def test_the_planned_counts_validate(project):
    ctx = load(project)
    assert len(ctx.questions) == 240
    assert questions.validate(ctx.questions, ctx.plan, require_audit=True) == []


def test_validation_finds_problems(project):
    plan = files.read_json(project / "plan/plan.json")
    made = make_questions(plan)
    pair = [q for q in made if q.get("pair_id")][:2]
    pair[1]["split"] = "heldout"
    pair[0]["audit"] = {}
    made[-1]["gold"] = {"action": "answer", "facts": [["x"]], "evidence": ["d"]}
    found = "\n".join(questions.validate(made, plan, require_audit=True))
    for needle in ("different splits", "not audited", "gold action abstain", "plan says"):
        assert needle in found


def test_run_order_is_fixed_and_spread_by_category(project):
    ctx = load(project)
    order = questions.run_order(ctx.questions, "heldout", 1)
    assert order == questions.run_order(list(reversed(ctx.questions)), "heldout", 1)
    assert order != questions.run_order(ctx.questions, "heldout", 2)
    assert len(order) == 160 and len(set(order)) == 160
    category = {q["id"]: q["category"] for q in ctx.questions}
    for end in range(10, 161, 10):
        for name, splits in ctx.plan["categories"].items():
            share = sum(category[q] == name for q in order[:end])
            assert abs(share - end * splits["heldout"] / 160) <= 2

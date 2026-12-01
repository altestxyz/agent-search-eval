"""The whole path on made-up documents, questions and models. Nothing here is a result."""

import pytest
from conftest import FAKE_QWEN, PRICE, edit_config, fake_clients, load, ready_for_stage_b

from ase import __main__ as cli
from ase import analysis, equivalence, files, freeze, report, runner, score, stageb, tokens, tune

QUIET = {"log": lambda *a: None, "sleep": lambda s: None}


def ready_for_priced_dev(config):
    config["retrieval"]["tau"]["frontier"] = 4.0
    for model in config["models"].values():
        model["price"] = dict(PRICE)


def test_dev_score_equivalence_and_report(project):
    ctx = load(project)
    runner.create(ctx, "dev1", "dev", "frontier")
    made = fake_clients(ctx, "frontier")
    runner.execute(ctx, "dev1", made, **QUIET)
    frame = score.score_run(project, "dev1", ctx.questions)
    assert len(frame) == 240
    summary = equivalence.run(ctx, "dev1", made, **QUIET)
    assert summary["F1"]["questions"] == 30
    # The made-up models repeat themselves exactly, so live and derived must agree.
    assert summary["F1"]["same_search_decision"] == 1.0 and summary["F1"]["same_correctness"] == 1.0
    calls = made["F1"].calls
    assert equivalence.run(ctx, "dev1", made, **QUIET) == summary and made["F1"].calls == calls
    spend = tune.budget(score.read_table(project / score.TABLE_PATH), 160)["F1"]
    assert spend["usd_for_planned"] is None and "stuff" in spend["steps_without_price_or_token_count"]
    # Setting a cutoff, a cap or a price after a dev run neither blocks it nor needs new calls.
    edit_config(project, ready_for_priced_dev)
    assert equivalence.run(load(project), "dev1", made, **QUIET) == summary
    score.score_run(project, "dev1", ctx.questions)
    assert tune.budget(score.read_table(project / score.TABLE_PATH), 160)["F1"]["usd_for_planned"] > 0
    result = analysis.analyze(score.read_table(project / score.TABLE_PATH), ctx.plan, None)
    assert "score_trigger" not in result["arms"]["strict"]
    assert "Nothing here is a result" in report.render(result)


def test_heldout_is_locked_until_both_freezes_and_runs_once(project):
    ctx = load(project)
    with pytest.raises(runner.RunError, match="frozen, verified stage A"):
        runner.create(ctx, "held1", "heldout", "frontier")
    freeze.write(project, "frozen")
    with pytest.raises(runner.RunError, match="stage B"):
        runner.create(ctx, "held1", "heldout", "frontier")
    assert not (project / runner.LOCK_PATH).exists() and not (project / "runs").exists()

    edit_config(project, ready_for_stage_b)
    ctx = load(project)
    assert stageb.problems(ctx) == []
    stageb.write(ctx, "2000-01-01", {}, runner.now())
    assert stageb.verify(ctx)[0]

    runner.create(ctx, "held1", "heldout", "frontier")
    with pytest.raises(runner.RunError, match="runs once"):
        runner.create(ctx, "held2", "heldout", "frontier")
    made = fake_clients(ctx, "frontier")
    with pytest.raises(runner.RunError, match="cannot be limited"):
        runner.execute(ctx, "held1", made, max_rounds=1, **QUIET)
    assert runner.execute(ctx, "held1", made, **QUIET)["status"] == "complete"
    assert made["F1"].calls == 160 * 7

    assert cli.main(["score", "--run-id", "held1"], root=project) == 0
    frame = score.read_table(project / score.TABLE_PATH)
    result = analysis.analyze(frame, ctx.plan, 5.0)
    assert [c["id"] for c in result["comparisons"]] == ["P1", "P2", "P3"]
    assert {c["status"] for c in result["comparisons"]} == {"confirmatory"}
    assert result["decision"]["rule"] in range(2, 7)
    assert (frame["answer1_strict"] != frame["answer2_strict"]).any() and (frame["answer2_strict"] != frame["answer3_strict"]).any()
    strict = result["arms"]["strict"]
    assert strict["agent"]["usd_per_question"] > strict["once"]["usd_per_question"]
    assert strict["stuff"]["usd_per_question_cached"] < strict["stuff"]["usd_per_question"]
    assert strict["ceiling"]["accuracy"] >= max(strict[n]["accuracy"] for n in ("once", "twice", "always3", "agent"))
    assert 0 <= result["stopping"]["precision_of_enough"] <= 1
    text = report.render(result)
    assert "## Recommendation" in text and "Nothing here is a result" not in text
    assert result["missing_models"] == []
    files.write_json(project / "results/check.json", result)

    local = fake_clients(ctx, "local")
    runner.create(ctx, "held-local", "heldout", "local")
    runner.execute(ctx, "held-local", local, max_minutes=None, **QUIET)
    score.score_run(project, "held-local", ctx.questions)
    both = score.read_table(project / score.TABLE_PATH)
    assert both.groupby("run_id").size().to_dict() == {"held-local": 160, "held1": 480}
    mine = both[both["run_id"] == "held-local"]
    other = analysis.analyze(mine, ctx.plan, None)
    assert "decision" not in other and "usd_per_question" not in other["arms"]["strict"]["once"]
    assert "Optional local run" in report.render(other)
    with pytest.raises(ValueError, match="incomplete"):
        analysis.analyze(mine[mine["round"] < 3], ctx.plan, None)
    with pytest.raises(ValueError, match="one run"):
        analysis.analyze(both, ctx.plan, 5.0)


def test_stage_b_notices_changes(project):
    freeze.write(project, "frozen")
    edit_config(project, ready_for_stage_b)
    ctx = load(project)
    stageb.write(ctx, "2000-01-01", {}, runner.now())
    prompt = project / "prompts/checker.txt"
    prompt.write_text(prompt.read_text() + "more")
    ok, messages = stageb.verify(load(project))
    assert not ok and "CHANGED prompts" in messages
    with pytest.raises(runner.RunError, match="stage B"):
        runner.create(load(project), "held1", "heldout", "frontier")


def test_stage_b_lists_what_is_missing(project):
    blocking = "\n".join(stageb.problems(load(project)))
    assert "L1" not in blocking and "local" not in blocking
    for needle in ("stage A is not frozen", "tau for the frontier", "no model id", "price"):
        assert needle in blocking


def test_command_line(project, capsys, monkeypatch):
    monkeypatch.setattr(tokens, "load_counter", lambda root: FAKE_QWEN)
    assert cli.main(["verify-design"], root=project) == 0
    assert cli.main(["questions", "--audited"], root=project) == 0
    assert cli.main(["run", "status", "--run-id", "none"], root=project) == 1
    assert cli.main(["run", "start", "--run-id", "a", "--split", "dev", "--group", "frontier"], root=project) == 1
    assert not (project / "runs").exists()
    assert "no model id" in capsys.readouterr().err

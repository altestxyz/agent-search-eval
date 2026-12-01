import json

import pytest
from conftest import PRICE, edit_config, fake_clients, load

from ase import analysis, clients, files, questions, report, runner, score


def start(project, run_id="dev1", group="frontier"):
    ctx = load(project)
    runner.create(ctx, run_id, "dev", group)
    return ctx, fake_clients(ctx, group)


def run(ctx, made, run_id="dev1", **kwargs):
    kwargs.setdefault("sleep", lambda s: None)
    return runner.execute(ctx, run_id, made, log=lambda *a: None, **kwargs)


class Failing:
    """Raises the given errors, one per call, then behaves like the wrapped client."""

    def __init__(self, inner, errors, after=0):
        self.inner, self.errors, self.after, self.calls = inner, list(errors), after, 0

    def complete(self, *args, **kwargs):
        self.calls += 1
        if self.calls > self.after and self.errors:
            raise self.errors.pop(0)
        return self.inner.complete(*args, **kwargs)


def test_every_question_gets_every_step_once_and_resume_calls_nothing_again(project):
    ctx, made = start(project)
    assert run(ctx, made, max_rounds=2)["status"] == "paused"
    after_two = {k: c.calls for k, c in made.items()}
    assert after_two == {k: 2 * 10 * 7 for k in made}
    assert run(ctx, made)["status"] == "complete"
    assert {k: c.calls for k, c in made.items()} == {k: 80 * 7 for k in made}
    run(ctx, made)
    assert made["F1"].calls == 80 * 7


def test_rounds_finish_for_all_models(project):
    ctx, made = start(project)
    run(ctx, made)
    records = files.read_jsonl(runner.run_dir(project, "dev1") / "calls.jsonl")
    order = [(r["round"], r["model"]) for r in records]
    assert order == sorted(order)


def test_infrastructure_errors_are_retried_three_times_then_halt_resumably(project):
    ctx, made = start(project)
    made["F1"] = Failing(made["F1"], [clients.InfraError("x")] * 3)
    assert run(ctx, made, max_rounds=1)["status"] == "paused"
    records = files.read_jsonl(runner.run_dir(project, "dev1") / "calls.jsonl")
    assert records[0]["infra_retries"] == 3
    made["F2"] = Failing(made["F2"], [clients.InfraError("x")] * 4)
    with pytest.raises(clients.InfraError):
        run(ctx, made, max_rounds=2)
    assert runner.read_manifest(project, "dev1")["status"] == "interrupted"
    assert run(ctx, made, max_rounds=2)["status"] == "paused"


def test_a_rate_limit_waits_without_using_retries(project):
    ctx, made = start(project)
    waited = []
    made["F1"] = Failing(made["F1"], [clients.RateLimited("slow", 7)] * 5)
    run(ctx, made, max_rounds=1, sleep=waited.append)
    assert waited == [7] * 5
    first = files.read_jsonl(runner.run_dir(project, "dev1") / "calls.jsonl")[0]
    assert (first["rate_limit_waits"], first["infra_retries"], first["latency_s"]) == (5, 0, 1.0)


def test_quota_stops_the_group_at_the_last_complete_round(project):
    edit_config(project, lambda c: c.update(quota_policy="stop"))
    ctx, made = start(project)
    made["F2"] = Failing(made["F2"], [clients.QuotaExhausted("daily quota")], after=105)
    manifest = run(ctx, made)
    assert manifest["status"] == "stopped_quota" and manifest["stop"]["model"] == "F2"
    done = runner.load_calls(project, "dev1")
    assert score.complete_rounds(manifest, done, score.NEEDS["has_main"]) == 1
    frame = score.score_run(project, "dev1", ctx.questions)
    assert frame[frame["has_main"] == 1]["question_id"].nunique() == 10
    with pytest.raises(runner.RunError, match="quota"):
        run(ctx, made)
    assert run(ctx, made, override_quota="checked: not a quota error")["status"] == "complete"


def test_resume_after_reset_policy(project):
    edit_config(project, lambda c: c.update(quota_policy="resume_after_reset"))
    ctx, made = start(project)
    made["F1"] = Failing(made["F1"], [clients.QuotaExhausted("q")], after=5)
    assert run(ctx, made)["status"] == "stopped_quota"
    assert run(ctx, made)["status"] == "complete"


class BadChecker:
    def __init__(self, inner):
        self.inner = inner

    def complete(self, system, user, max_tokens, schema, seed=None):
        reply = self.inner.complete(system, user, max_tokens, schema, seed)
        if "sufficient" in schema["properties"]:
            reply.text = "I think so"
        return reply


def test_a_wrong_checker_format_is_not_retried_and_skips_the_later_steps(project):
    ctx, made = start(project)
    made["F1"] = BadChecker(made["F1"])
    run(ctx, made, max_rounds=1)
    done = runner.load_calls(project, "dev1")
    steps = next(v for (model, _), v in done.items() if model == "F1")
    assert [steps[s]["status"] for s in ("answer2", "stuff")] == ["skipped", "ok"]
    run(ctx, made)
    frame = score.score_run(project, "dev1", ctx.questions)
    bad = frame[frame["model"] == "F1"]
    assert (bad["chk1_ok"] == 0).all() and (bad["suff1"] == 0).all()
    assert (bad[["answer2_strict", "answer3_strict", "answer2_usd", "answer2_sec"]] == 0).all().all()
    assert (bad["answer2_unreadable"] == 1).all()


def test_eight_unreadable_replies_in_a_row_halt_the_run_resumably(project):
    ctx, made = start(project)

    class Garbled(BadChecker):
        def complete(self, *args, **kwargs):
            reply = self.inner.complete(*args, **kwargs)
            reply.text = "garbled"
            return reply

    good = made["F1"]
    made["F1"] = Garbled(good)
    manifest = run(ctx, made)
    assert manifest["status"] == "halted_unreadable"
    assert len(files.read_jsonl(runner.run_dir(project, "dev1") / "calls.jsonl")) < 20
    made["F1"] = good
    assert run(ctx, made)["status"] == "complete"


def test_a_spend_limit_stops_the_run_and_raising_it_resumes(project):
    def priced(config, cap):
        config["limits"]["spend_cap_usd"] = cap
        for model in config["models"].values():
            if model["route"] == "kaggle":
                model["price"] = dict(PRICE)

    edit_config(project, lambda c: priced(c, 0.001))
    ctx, made = start(project)
    assert run(ctx, made)["status"] == "stopped_spend"
    calls = sum(c.calls for c in made.values())
    assert 0 < calls < 100
    edit_config(project, lambda c: priced(c, 1000))
    assert run(load(project), made)["status"] == "complete"


def test_smoke_run_takes_three_questions_per_category_and_needs_only_those_audited(project):
    ctx = load(project)
    chosen = questions.smoke_set(ctx.questions, 3, ctx.config["seeds"]["order"])
    path = project / "gold/questions.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    for q in lines:
        if q["id"] not in chosen:
            q["audit"] = {}
    path.write_text("".join(json.dumps(q) + "\n" for q in lines))
    ctx = load(project)
    made = fake_clients(ctx, "frontier")
    runner.create(ctx, "smoke1", "dev", "frontier", smoke=True)
    assert run(ctx, made, "smoke1")["status"] == "complete"
    assert {k: c.calls for k, c in made.items()} == {k: 15 * 7 for k in made}
    assert runner.smoke_report(ctx, "smoke1") == []
    score.score_run(project, "smoke1", ctx.questions)
    assert (project / score.SMOKE_TABLE_PATH).exists() and not (project / score.TABLE_PATH).exists()


def test_smoke_fails_on_cut_off_replies_and_missing_token_counts(project):
    ctx = load(project)
    made = fake_clients(ctx, "frontier")

    class Cut:
        def __init__(self, inner):
            self.inner = inner

        def complete(self, *args, **kwargs):
            reply = self.inner.complete(*args, **kwargs)
            reply.finish_reason, reply.output_tokens = "length", None
            return reply

    made["F2"] = Cut(made["F2"])
    runner.create(ctx, "smoke1", "dev", "frontier", smoke=True)
    run(ctx, made, "smoke1")
    problems = "\n".join(runner.smoke_report(ctx, "smoke1"))
    assert "cut off" in problems and "token count" in problems and "F1" not in problems


def test_a_run_needs_audited_questions(project):
    path = project / "gold/questions.jsonl"
    path.write_text(path.read_text().replace('"audit": {"by": "test"}', '"audit": {}', 1))
    with pytest.raises(runner.RunError, match="not audited"):
        runner.create(load(project), "dev1", "dev", "frontier")


def test_no_model_can_be_dropped_after_a_quota_stop(project):
    ctx, made = start(project)
    made["F1"] = Failing(made["F1"], [clients.QuotaExhausted("q")])
    run(ctx, made)
    with pytest.raises(runner.RunError, match="not unavailability"):
        runner.drop_model(project, "dev1", "F1", "quota")


def test_a_dropped_model_is_reported_and_left_out(project):
    ctx, made = start(project)
    made["F3"] = Failing(made["F3"], [clients.FatalModelError("gone")])
    with pytest.raises(clients.FatalModelError):
        run(ctx, made)
    runner.drop_model(project, "dev1", "F3", "model withdrawn")
    assert run(ctx, made)["status"] == "complete"
    frame = score.score_run(project, "dev1", ctx.questions)
    assert sorted(frame["model"].unique()) == ["F1", "F2"]
    assert frame["has_main"].all()
    result = analysis.analyze(frame, ctx.plan, None)
    assert result["missing_models"] == ["F3"] and "Dropped or missing models: F3" in report.render(result)


def test_a_changed_setting_blocks_resume(project):
    ctx, made = start(project)
    run(ctx, made, max_rounds=1)
    edit_config(project, lambda c: c["retrieval"].update(evidence_cap=3))
    with pytest.raises(runner.RunError, match="config_hash"):
        run(load(project), made)


def test_a_half_written_last_line_is_dropped_and_redone(project):
    ctx, made = start(project)
    run(ctx, made, max_rounds=1)
    path = runner.run_dir(project, "dev1") / "calls.jsonl"
    path.write_text(path.read_text() + '{"model": "F1", "ste')
    assert run(ctx, made, max_rounds=2)["status"] == "paused"
    assert all(json.loads(line) for line in path.read_text().splitlines())


def test_a_session_time_budget_pauses_cleanly_and_resumes(project):
    ctx, made = start(project)
    ticks = iter(range(0, 10_000, 10))
    assert run(ctx, made, max_minutes=1, clock=lambda: next(ticks))["status"] == "paused"
    assert 0 < sum(c.calls for c in made.values()) < 10
    assert run(ctx, made)["status"] == "complete"
    assert {k: c.calls for k, c in made.items()} == {k: 80 * 7 for k in made}


def test_run_ids_cannot_leave_the_runs_folder(project):
    with pytest.raises(runner.RunError):
        runner.create(load(project), "../x", "dev", "frontier")


def test_the_runs_table_holds_no_text(project):
    ctx, made = start(project)
    run(ctx, made, max_rounds=1)
    score.score_run(project, "dev1", ctx.questions)
    table = (project / score.TABLE_PATH).read_text()
    for private in ("VAL", "What is setting", "follow up", "Setting number"):
        assert private not in table

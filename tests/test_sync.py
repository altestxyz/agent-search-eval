import json
import shutil
import zipfile

import pytest
from conftest import fake_clients, load

from ase import clients, files, runner, score, sync

QUIET = {"sleep": lambda s: None, "log": lambda *a: None}


class Quota:
    def __init__(self, inner, after):
        self.inner, self.after, self.calls = inner, after, 0

    def complete(self, *args, **kwargs):
        self.calls += 1
        if self.calls > self.after:
            raise clients.QuotaExhausted("daily quota")
        return self.inner.complete(*args, **kwargs)


class FakeKaggle:
    """A dataset kept in a folder, with the folder zipping of the real command. A test fixture."""

    def __init__(self, store):
        self.store, self.broken = store, False

    def __call__(self, args):
        verb, folder = args[1], args[args.index("-p") + 1]
        if self.broken:
            return 1, "503 unavailable"
        if verb == "download":
            if not self.store.exists():
                return 1, "404 not found"
            shutil.copytree(self.store, folder, dirs_exist_ok=True)
            return 0, "ok"
        if (verb == "create") == self.store.exists():
            return 1, "wrong verb"
        shutil.rmtree(self.store, ignore_errors=True)
        self.store.mkdir(parents=True)
        for item in sync.pathlib.Path(folder).iterdir():
            if item.is_dir():
                shutil.make_archive(str(self.store / item.name), "zip", item)
        return 0, "ok"


ENV = {"KAGGLE_USERNAME": "someone"}


def calls(project, run_id="dev1"):
    return files.read_jsonl(runner.run_dir(project, run_id) / "calls.jsonl")


def fresh_session(project, name):
    """The same code, corpus and gold in a new machine with no runs."""
    other = project.parent / name
    shutil.copytree(project, other, ignore=shutil.ignore_patterns("runs", "results"))
    return other


def test_a_run_continues_across_sessions_through_the_dataset(project):
    kaggle = FakeKaggle(project.parent / "dataset")
    ctx = load(project)
    with pytest.raises(runner.RunError, match="--first"):
        sync.pull(project, kaggle=kaggle, env=dict(ENV))
    sync.pull(project, first=True, kaggle=kaggle, env=dict(ENV))
    runner.create(ctx, "dev1", "dev", "frontier")
    made = fake_clients(ctx, "frontier")
    made["F2"] = Quota(made["F2"], after=35)
    assert runner.execute(ctx, "dev1", made, **QUIET)["status"] == "stopped_quota"
    first = calls(project)
    sync.push(project, first=True, kaggle=kaggle, env=dict(ENV), stamp="one")

    second = fresh_session(project, "second")
    pulled = sync.pull(second, kaggle=kaggle, env=dict(ENV))
    assert pulled["runs"]["dev1"] == {"status": "stopped_quota", "records": len(first), "calls_made_twice": 0}
    ctx2 = load(second)
    made2 = fake_clients(ctx2, "frontier")
    assert runner.execute(ctx2, "dev1", made2, **QUIET)["status"] == "complete"
    assert sum(c.calls for c in made2.values()) == 80 * 3 * 7 - len(first)
    sync.push(second, kaggle=kaggle, env=dict(ENV), stamp="two")
    assert sorted(p.name for p in kaggle.store.iterdir()) == ["session_one.zip", "session_two.zip"]

    third = fresh_session(project, "third")
    pulled = sync.pull(third, kaggle=kaggle, env=dict(ENV))
    assert pulled["runs"]["dev1"] == {"status": "complete", "records": 80 * 3 * 7, "calls_made_twice": 0}
    frame = score.score_run(third, "dev1", load(third).questions)
    assert frame["has_main"].all()


def test_a_failed_download_never_overwrites_the_dataset(project):
    kaggle = FakeKaggle(project.parent / "dataset")
    ctx = load(project)
    runner.create(ctx, "dev1", "dev", "frontier")
    runner.execute(ctx, "dev1", fake_clients(ctx, "frontier"), max_rounds=1, **QUIET)
    kaggle.broken = True
    with pytest.raises(runner.RunError, match="could lose earlier sessions"):
        sync.push(project, kaggle=kaggle, env=dict(ENV))
    with pytest.raises(runner.RunError, match="push failed"):
        sync.push(project, first=True, kaggle=kaggle, env=dict(ENV))
    with pytest.raises(runner.RunError, match="could not download"):
        sync.pull(project, kaggle=kaggle, env=dict(ENV))


def two_branches(project):
    """Two sessions that both made the same calls, the second one later."""
    ctx = load(project)
    runner.create(ctx, "dev1", "dev", "frontier")
    other = project.parent / "other"
    shutil.copytree(project, other)
    for root, rounds in ((project, 1), (other, 2)):
        here = load(root)
        runner.execute(here, "dev1", fake_clients(here, "frontier"), max_rounds=rounds, **QUIET)
    return other


def rewrite(root, change):
    path = runner.run_dir(root, "dev1") / "calls.jsonl"
    records = calls(root)
    for record in records:
        change(record)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def test_a_call_made_twice_keeps_the_earlier_one_and_what_was_built_on_it(project):
    other = two_branches(project)
    target = {"model": "F1", "question_id": calls(project)[0]["question_id"]}

    def stamp(when, mark):
        def change(record):
            record["at"] = when
            if all(record[k] == v for k, v in target.items()) and record["step"] in ("checker1", "answer2"):
                record["text"] = mark

        return change

    rewrite(project, stamp("2000-01-02T00:00:00+00:00", "later"))
    rewrite(other, stamp("2000-01-01T00:00:00+00:00", "earlier"))
    summary = sync.merge(project, [other])
    assert summary["runs"]["dev1"]["calls_made_twice"] > 0
    stored = runner.load_calls(project, "dev1")[(target["model"], target["question_id"])]
    assert stored["checker1"]["text"] == stored["answer2"]["text"] == "earlier"
    assert len(calls(project)) == len(calls(other))
    assert runner.read_manifest(project, "dev1")["sync"]["conflicts"]


def test_an_answer_built_on_a_discarded_checker_reply_is_discarded():
    def record(step, at, text):
        return {"model": "F1", "question_id": "q1", "step": step, "at": at, "text": text}

    earlier = [record("checker1", "1", "kept")]
    later = [record("checker1", "2", "other"), record("answer2", "3", "built on other"), record("answer1", "3", "independent")]
    kept, conflicts = sync.merge_calls([later, earlier])
    assert sorted((r["step"], r["text"]) for r in kept) == [("answer1", "independent"), ("checker1", "kept")]
    assert sorted(c["step"] for c in conflicts) == ["answer2", "checker1"]
    assert sync.merge_calls([earlier, later]) == (kept, conflicts)


def test_merging_again_changes_nothing_and_keeps_the_record_of_conflicts(project):
    other = two_branches(project)
    rewrite(other, lambda r: r.update(at="2000-01-01T00:00:00+00:00", text="x"))
    sync.merge(project, [other])
    path = runner.run_dir(project, "dev1")
    before = ((path / "calls.jsonl").read_text(), (path / "manifest.json").read_text())
    sync.merge(project, [other])
    sync.merge(project, [path])
    assert ((path / "calls.jsonl").read_text(), (path / "manifest.json").read_text()) == before


def test_sessions_of_different_settings_are_refused_and_nothing_is_written(project):
    other = two_branches(project)
    path = runner.run_dir(other, "dev1") / "manifest.json"
    manifest = files.read_json(path)
    manifest["fingerprint"]["gold_sha256"] = "different"
    files.write_json(path, manifest)
    before = calls(project)
    with pytest.raises(runner.RunError, match="differ in fingerprint"):
        sync.merge(project, [other])
    assert calls(project) == before


def test_zipped_sources_and_half_written_lines_are_read(project):
    other = two_branches(project)
    log = runner.run_dir(other, "dev1") / "calls.jsonl"
    log.write_text(log.read_text() + '{"model": "F')
    box = project.parent / "box"
    box.mkdir()
    with zipfile.ZipFile(box / "session.zip", "w") as archive:
        for name in ("manifest.json", "calls.jsonl"):
            archive.write(runner.run_dir(other, "dev1") / name, f"runs/dev1/{name}")
    target = fresh_session(project, "clean")
    assert sync.merge(target, [box])["runs"]["dev1"]["records"] == 2 * 10 * 3 * 7
    assert sorted(p.name for p in box.iterdir()) == ["session.zip"]


def test_only_the_first_held_out_run_keeps_the_lock(project):
    def entry(run_id, when):
        return {"frontier": {"run_id": run_id, "created_at_utc": when, "stage_b_hash": "h"}}

    files.write_json(project / runner.LOCK_PATH, entry("later", "2000-01-02"))
    box = project.parent / "box"
    files.write_json(box / "heldout_lock.json", entry("first", "2000-01-01"))
    summary = sync.merge(project, [box])
    assert summary["second_heldout_runs"] == [{"group": "frontier", "run_id": "later", "holder": "first"}]
    assert files.read_json(project / runner.LOCK_PATH)["frontier"]["run_id"] == "first"

"""The check of the shortcut, on dev questions only.

Runs the agent arm live and compares it with the derived outcome, and repeats
the search-1 answer twice to measure run-to-run agreement. Nothing here ever
replaces a derived outcome.
"""

from __future__ import annotations

import time

import numpy as np

from ase import files, grading, runner
from ase.questions import run_order

SAMPLE_PER_MODEL = 30


def choose(ready, question_list, count, seed):
    """A seeded sample of the ready dev questions, spread over categories."""
    ready = set(ready)
    return run_order([q for q in question_list if q["id"] in ready], "dev", seed)[:count]


def run(ctx, run_id, clients, sleep=time.sleep, log=print):
    manifest = runner.read_manifest(ctx.root, run_id)
    if manifest["split"] != "dev":
        raise runner.RunError("the equivalence check uses dev runs only")
    current = ctx.fingerprint()
    changed = [key for key in runner.FIXED if current[key] != manifest["fingerprint"][key]]
    if changed:
        raise runner.RunError(f"changed since this run began: {', '.join(changed)}")
    sample_seed = ctx.config["seeds"]["equivalence"]
    derived = runner.load_calls(ctx.root, run_id)
    path = runner.run_dir(ctx.root, run_id) / "equivalence.jsonl"
    files.repair_jsonl(path)
    live = {(r["model"], r["question_id"], r["step"]): r for r in files.read_jsonl(path)}
    questions = {q["id"]: q for q in ctx.questions}
    pipeline = ctx.pipeline
    retries = ctx.plan["limits"]["infrastructure_retries"]
    max_waits = ctx.config["limits"]["rate_limit_waits"]

    def call(model, qid, name, step, done):
        key = (model, qid, name)
        if key not in live:
            request = pipeline.request(step, questions[qid]["question"], done)
            reply = runner.call_with_retries(clients[model], request, ctx.config["seeds"]["model"], retries, max_waits, sleep)[0]
            record = pipeline.record(step, request, reply)
            record.update({"model": model, "question_id": qid, "step": name, "pipeline_step": step, "at": runner.now()})
            files.append_jsonl(path, record)
            live[key] = record
        return live[key]

    summary = {}
    for model in runner.active_models(manifest):
        ready = [
            qid
            for qid in manifest["order"]
            if all(step in derived.get((model, qid), {}) for step in ("answer1", "checker1", "answer2"))
        ]
        sample = choose(ready, ctx.questions, SAMPLE_PER_MODEL, sample_seed)
        rows = []
        for qid in sample:
            stored = derived[(model, qid)]
            gold = questions[qid]["gold"]
            checker = call(model, qid, "checker1", "checker1", {})
            verdict = checker.get("checker")
            live_searches = verdict is None or not verdict["sufficient"]
            if not live_searches:
                live_correct = grading.grade(call(model, qid, "live_answer", "answer1", {})["text"], gold)["strict"]
            elif verdict is None:
                live_correct = 0
            else:
                live_correct = grading.grade(call(model, qid, "live_answer", "answer2", {"checker1": checker})["text"], gold)["strict"]
            old = stored["checker1"].get("checker")
            old_searches = old is None or not old["sufficient"]
            picked = stored["answer2"] if old_searches else stored["answer1"]
            old_correct = 0 if picked["status"] == "skipped" else grading.grade(picked["text"], gold)["strict"]
            answers = [stored["answer1"]["text"]] + [call(model, qid, name, "answer1", {})["text"] for name in ("repeat1", "repeat2")]
            graded = [grading.grade(text, gold)["strict"] for text in answers]
            parsed = [grading.parse_lenient(text) or {} for text in answers]
            keys = {(str(p.get("action")), grading.normalize(p.get("answer") or ""), str(p.get("version"))) for p in parsed}
            rows.append(
                (live_searches == old_searches, live_correct == old_correct, live_correct, old_correct, len(set(graded)) == 1, len(keys) == 1)
            )
        log(f"{model}: {len(rows)} questions checked")
        if rows:
            table = np.array(rows, dtype=float)
            summary[model] = {
                "questions": len(rows),
                "same_search_decision": float(table[:, 0].mean()),
                "same_correctness": float(table[:, 1].mean()),
                "live_strict_accuracy": 100.0 * float(table[:, 2].mean()),
                "derived_strict_accuracy": 100.0 * float(table[:, 3].mean()),
                "search1_same_correctness_3_runs": float(table[:, 4].mean()),
                "search1_same_answer_3_runs": float(table[:, 5].mean()),
            }
    files.write_json(ctx.root / "results" / f"equivalence_{run_id}.json", {"run_id": run_id, "models": summary})
    return summary

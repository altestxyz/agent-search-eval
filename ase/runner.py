"""Runs questions in rounds, stores every call, and applies the stopping rules.

A stored call is never made again, so an interrupted run resumes by run id
without rerunning any question.
"""

from __future__ import annotations

import datetime
import re
import time

from ase import config as settings
from ase import files, freeze, grading, questions, stageb
from ase.clients import InfraError, ModelError, QuotaExhausted, RateLimited
from ase.pipeline import Skip

RUNS_DIR = "runs"
LOCK_PATH = "results/heldout_lock.json"
RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*$")
FIXED = ("design_hash", "config_hash", "corpus_hash", "index_hash", "prompts", "gold_sha256")


class RunError(Exception):
    pass


CUT_OFF = ("length", "max_tokens")


def unreadable(record):
    """A reply that cannot be parsed. A wrong answer is not a technical fault."""
    if record["status"] == "skipped":
        return False
    if record["step"].startswith("checker"):
        return record.get("checker") is None
    return grading.parse_lenient(record.get("text")) is None


def spent(done, prices):
    """List-price spend of the stored calls, in USD. Calls without a price or token count add nothing."""
    total = 0.0
    for (model, _), steps in done.items():
        price = prices.get(model) or {}
        for record in steps.values():
            values = (record.get("input_tokens"), record.get("output_tokens"), price.get("input_per_mtok"), price.get("output_per_mtok"))
            if all(v is not None for v in values):
                total += (values[0] * values[2] + values[1] * values[3]) / 1e6
    return total


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def run_dir(root, run_id):
    if not RUN_ID.match(run_id):
        raise RunError("a run id holds letters, digits, - and _ only")
    return root / RUNS_DIR / run_id


def read_manifest(root, run_id):
    path = run_dir(root, run_id) / "manifest.json"
    if not path.exists():
        raise RunError(f"no run called {run_id}")
    return files.read_json(path)


def save_manifest(root, manifest):
    files.write_json(run_dir(root, manifest["run_id"]) / "manifest.json", manifest)


def load_calls(root, run_id):
    """Stored records as {(model, question_id): {step: record}}."""
    path = run_dir(root, run_id) / "calls.jsonl"
    files.repair_jsonl(path)
    done = {}
    for record in files.read_jsonl(path):
        steps = done.setdefault((record["model"], record["question_id"]), {})
        if record["step"] in steps:
            raise RunError(f"{record['model']} {record['question_id']} {record['step']} is stored twice")
        steps[record["step"]] = record
    return done


def _check_heldout(ctx, run_id, group):
    recorded = files.read_json(ctx.root / freeze.FROZEN_PATH)
    ok, messages = freeze.verify(ctx.root)
    if recorded["status"] != "frozen" or not ok:
        raise RunError("held-out needs a frozen, verified stage A design: " + "; ".join(messages))
    ok, messages = stageb.verify(ctx)
    if not ok:
        raise RunError("held-out needs a verified stage B freeze: " + "; ".join(messages))
    lock = ctx.root / LOCK_PATH
    holders = files.read_json(lock) if lock.exists() else {}
    if group in holders and holders[group]["run_id"] != run_id:
        raise RunError(f"the {group} held-out set runs once and belongs to run {holders[group]['run_id']}: resume that run")


def create(ctx, run_id, split, group, smoke=False):
    directory = run_dir(ctx.root, run_id)
    if directory.exists():
        raise RunError(f"run {run_id} already exists: resume it")
    if split not in ("dev", "heldout"):
        raise RunError("split must be dev or heldout")
    models = settings.group_models(ctx.plan, group)
    if smoke:
        if split != "dev":
            raise RunError("the smoke test uses dev questions only")
        limits = ctx.plan["fail_fast"]
        order = questions.smoke_set(ctx.questions, limits["smoke_questions_per_category"], ctx.config["seeds"]["order"])
        wanted = limits["smoke_questions_per_category"] * len(ctx.plan["categories"])
        if len(order) < wanted:
            raise RunError(f"the smoke test needs {limits['smoke_questions_per_category']} dev questions in every category")
        # Only the smoke questions themselves must be audited.
        chosen = [q for q in ctx.questions if q["id"] in set(order)]
        problems = [p for p in questions.validate(chosen, ctx.plan, complete=False, require_audit=True) if not p.startswith("pair ")]
    else:
        problems = questions.validate(ctx.questions, ctx.plan, complete=split == "heldout", require_audit=True)
        order = questions.run_order(ctx.questions, split, ctx.config["seeds"]["order"])
    if problems:
        raise RunError("question file problems:\n" + "\n".join(problems))
    if not order:
        raise RunError(f"no {split} questions")
    if split == "heldout":
        _check_heldout(ctx, run_id, group)
    manifest = {
        "run_id": run_id,
        "split": split,
        "group": group,
        "smoke": smoke,
        "models": models,
        "model_config": {m: ctx.config["models"][m] for m in models},
        "order": order,
        "round_size": ctx.plan["stopping_rules"]["round_size_questions"],
        "phases": ctx.config["phases"],
        "quota_policy": ctx.config["quota_policy"],
        "fingerprint": ctx.fingerprint(),
        "status": "created",
        "dropped": {},
        "history": [{"at": now(), "event": "created"}],
    }
    if split == "heldout":
        lock = ctx.root / LOCK_PATH
        holders = files.read_json(lock) if lock.exists() else {}
        holders[group] = {"run_id": run_id, "created_at_utc": now(), "stage_b_hash": manifest["fingerprint"]["stage_b_hash"]}
        files.write_json(lock, holders)
    save_manifest(ctx.root, manifest)
    return manifest


def active_models(manifest):
    return [m for m in manifest["models"] if m not in manifest["dropped"]]


def drop_model(root, run_id, model, reason):
    """An unavailable model is reported and dropped. It is never substituted."""
    manifest = read_manifest(root, run_id)
    if manifest["status"] in ("complete", "stopped_quota"):
        raise RunError(f"a model cannot be dropped from a run that is {manifest['status']}: a quota stop is not unavailability")
    if model not in active_models(manifest):
        raise RunError(f"{model} is not an active model of {run_id}")
    if not reason.strip():
        raise RunError("give the reason")
    manifest["dropped"][model] = {"reason": reason, "at": now()}
    manifest["history"].append({"at": now(), "event": f"dropped {model}: {reason}"})
    save_manifest(root, manifest)
    return manifest


def call_with_retries(client, request, seed, retries, max_waits, sleep):
    """Returns (reply, infrastructure retries used, rate-limit waits)."""
    failures = 0
    waits = 0
    while True:
        try:
            reply = client.complete(request.system, request.user, request.max_tokens, request.schema, seed=seed)
            return reply, failures, waits
        except RateLimited as error:
            waits += 1
            if waits > max_waits:
                if error.quota_hint:
                    raise QuotaExhausted(str(error)) from None
                raise InfraError(f"still rate limited after {max_waits} waits: {error}") from None
            sleep(error.retry_after if error.retry_after is not None else min(2**waits, 60))
        except InfraError:
            failures += 1
            if failures > retries:
                raise
            sleep(2**failures)


def smoke_report(ctx, run_id):
    """Technical faults found in a smoke run. An empty list means it passed. Wrong answers do not count."""
    manifest = read_manifest(ctx.root, run_id)
    if not manifest.get("smoke"):
        raise RunError(f"{run_id} is not a smoke run")
    done = load_calls(ctx.root, run_id)
    allowed = ctx.plan["fail_fast"]["smoke_max_unreadable_per_model"]
    problems = []
    if manifest["status"] != "complete":
        problems.append(f"the run is {manifest['status']}, not complete")
    for model in active_models(manifest):
        records = [r for (m, _), steps in done.items() if m == model for r in steps.values()]
        bad = sum(unreadable(r) for r in records)
        if bad > allowed:
            problems.append(f"{model}: {bad} unreadable replies, at most {allowed} allowed")
        cut = sum(r.get("finish_reason") in CUT_OFF for r in records)
        if cut:
            problems.append(f"{model}: {cut} replies were cut off")
        missing = sum(r["status"] != "skipped" and None in (r.get("input_tokens"), r.get("output_tokens")) for r in records)
        if missing:
            problems.append(f"{model}: {missing} replies have no token count")
    return problems


def execute(ctx, run_id, clients, sleep=time.sleep, log=print, max_rounds=None, override_quota=None, max_minutes=None, clock=time.monotonic):
    """Run every missing call in order: phase, then round, then model, then question."""
    manifest = read_manifest(ctx.root, run_id)
    if manifest["status"] == "complete":
        return manifest
    heldout = manifest["split"] == "heldout"
    if heldout and max_rounds is not None:
        raise RunError("a held-out run cannot be limited to some rounds")
    current = ctx.fingerprint()
    fixed = (*FIXED, "stage_b_hash") if heldout else FIXED
    changed = [key for key in fixed if current[key] != manifest["fingerprint"][key]]
    if changed:
        raise RunError(f"changed since this run began: {', '.join(changed)}")
    if heldout:
        _check_heldout(ctx, run_id, manifest["group"])
    if manifest["status"] == "stopped_quota":
        if override_quota:
            manifest["history"].append({"at": now(), "event": f"quota stop overridden: {override_quota}"})
        elif manifest["quota_policy"] == "resume_after_reset":
            manifest["history"].append({"at": now(), "event": "resumed after a quota stop"})
        else:
            raise RunError("this run stopped at a model's quota and the quota policy is 'stop'")

    missing = [m for m in active_models(manifest) if m not in clients]
    if missing:
        raise RunError(f"no client for {', '.join(missing)}")
    done = load_calls(ctx.root, run_id)
    pipeline = ctx.pipeline
    text = {q["id"]: q["question"] for q in ctx.questions}
    blocks = questions.rounds(manifest["order"], manifest["round_size"])
    if max_rounds is not None:
        blocks = blocks[:max_rounds]
    retries = ctx.plan["limits"]["infrastructure_retries"]
    max_waits = ctx.config["limits"]["rate_limit_waits"]
    seed = ctx.config["seeds"]["model"]
    path = run_dir(ctx.root, run_id) / "calls.jsonl"
    stop_after = ctx.plan["fail_fast"]["stop_after_unreadable_in_a_row"]
    cap = ctx.config["limits"]["spend_cap_usd"]
    prices = {m: ctx.config["models"][m].get("price") for m in manifest["models"]}
    if cap is not None:
        unpriced = [m for m in active_models(manifest) if ctx.config["models"][m]["route"] == "kaggle"
                    and None in ((prices[m] or {}).get("input_per_mtok"), (prices[m] or {}).get("output_per_mtok"))]
        if unpriced:
            raise RunError(f"a spend limit needs prices for {', '.join(unpriced)}")
    total = spent(done, prices)
    streak = {}
    deadline = None if max_minutes is None else clock() + 60 * max_minutes
    manifest["status"] = "running"
    manifest.pop("stop", None)
    save_manifest(ctx.root, manifest)

    for phase, steps in enumerate(manifest["phases"]):
        for number, block in enumerate(blocks):
            for model in active_models(manifest):
                for qid in block:
                    stored = done.setdefault((model, qid), {})
                    for step in steps:
                        if step in stored:
                            continue
                        where = {"phase": phase, "round": number, "model": model, "question_id": qid, "step": step}
                        if deadline is not None and clock() >= deadline:
                            manifest["status"] = "paused"
                            manifest["history"].append({"at": now(), "event": "paused: session time budget reached"})
                            save_manifest(ctx.root, manifest)
                            log("time budget reached: resume this run in the next session")
                            return manifest
                        if cap is not None and total >= cap:
                            manifest["status"] = "stopped_spend"
                            manifest["stop"] = {**where, "error": f"spend limit of USD {cap} reached", "at": now()}
                            manifest["history"].append({"at": now(), "event": f"spend limit reached at USD {total:.2f}"})
                            save_manifest(ctx.root, manifest)
                            log(f"spend limit reached: USD {total:.2f}. Raise limits.spend_cap_usd to resume")
                            return manifest
                        try:
                            request = pipeline.request(step, text[qid], stored)
                            reply, failures, waits = call_with_retries(clients[model], request, seed, retries, max_waits, sleep)
                            record = pipeline.record(step, request, reply)
                            record.update({"infra_retries": failures, "rate_limit_waits": waits})
                        except Skip as reason:
                            record = {"step": step, "status": "skipped", "skip_reason": str(reason)}
                        except QuotaExhausted as error:
                            manifest["status"] = "stopped_quota"
                            manifest["stop"] = {**where, "error": str(error), "at": now()}
                            manifest["history"].append({"at": now(), "event": f"quota stop at {model}, round {number + 1}"})
                            save_manifest(ctx.root, manifest)
                            log(f"quota stop: {model}, phase {phase + 1}, round {number + 1}")
                            return manifest
                        except ModelError as error:
                            manifest["status"] = "interrupted"
                            manifest["stop"] = {**where, "error": str(error), "at": now()}
                            save_manifest(ctx.root, manifest)
                            raise
                        record.update({**where, "run_id": run_id, "at": now()})
                        files.append_jsonl(path, record)
                        stored[step] = record
                        total += spent({(model, qid): {step: record}}, prices)
                        if record["status"] != "skipped":
                            streak[model] = streak.get(model, 0) + 1 if unreadable(record) else 0
                        if streak.get(model, 0) >= stop_after:
                            manifest["status"] = "halted_unreadable"
                            manifest["stop"] = {**where, "error": f"{stop_after} unreadable replies in a row", "at": now()}
                            manifest["history"].append({"at": now(), "event": f"halted: {model} unreadable {stop_after} times in a row"})
                            save_manifest(ctx.root, manifest)
                            log(f"halted: {stop_after} unreadable replies in a row from {model}. Fix the cause, then resume")
                            return manifest
            log(f"phase {phase + 1}/{len(manifest['phases'])} round {number + 1}/{len(blocks)} done")

    full = len(blocks) == len(questions.rounds(manifest["order"], manifest["round_size"]))
    manifest["status"] = "complete" if full else "paused"
    manifest["history"].append({"at": now(), "event": manifest["status"]})
    save_manifest(ctx.root, manifest)
    return manifest

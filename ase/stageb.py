"""Stage B: pin everything tuned on dev before the held-out run."""

from __future__ import annotations

import platform

from ase import config as settings
from ase import files, freeze, prompts, questions
from ase.context import STAGE_B_PATH

NOT_HASHED = ("stage_b_hash", "recorded_at_utc", "python")


def problems(ctx, with_local=False):
    """Everything that still blocks the stage B freeze. The optional local run is checked only when asked."""
    out = []
    recorded = files.read_json(ctx.root / freeze.FROZEN_PATH)
    ok, messages = freeze.verify(ctx.root)
    if recorded["status"] != "frozen":
        out.append("stage A is not frozen: run `make freeze-design` after approving plan/PLAN.md")
    if not ok:
        out.extend(f"stage A: {m}" for m in messages)
    for group in ["frontier", *(["local"] if with_local else [])]:
        if settings.tau(ctx.config, group) is None:
            out.append(f"tau for the {group} group is not set")
        for key in settings.group_models(ctx.plan, group):
            model = ctx.config["models"][key]
            if not model.get("id"):
                out.append(f"{key}: no model id")
            price = model.get("price") or {}
            needed = ("input_per_mtok", "output_per_mtok", "cache_read_per_mtok", "cache_write_per_mtok", "date")
            if group == "frontier" and any(price.get(name) in (None, "") for name in needed):
                out.append(f"{key}: price per million tokens (input, output, cache read, cache write) and price date are needed")
    if ctx.counter.name != "qwen" or ctx.manifest["token_counter"] != "qwen":
        out.append("the corpus must be measured with the Qwen tokenizer, not an estimate")
    if ctx.manifest["total_tokens"] > ctx.manifest["token_ceiling"]:
        out.append("the corpus is above the token ceiling")
    if len({doc.version for doc in ctx.documents}) < 2:
        out.append("the corpus holds one version: version-conflict questions need the previous one too")
    out.extend(questions.validate(ctx.questions, ctx.plan, complete=True, require_audit=True, exact_passages=True))
    pipeline = ctx.pipeline
    longest = 0
    for q in ctx.questions:
        request = pipeline.request("stuff", q["question"], {})
        longest = max(longest, ctx.counter.count(request.system) + ctx.counter.count(request.user) + request.max_tokens + 64)
    if with_local and longest > ctx.config["limits"]["local_num_ctx"]:
        out.append(f"the stuffing arm may need {longest} tokens, above the local context window")
    return out


def build(ctx, pin_date, digests):
    record = {
        "stage": "B",
        "design_hash": freeze.compute(ctx.root)[1],
        "model_pin_date": pin_date,
        "model_digests": digests,
        "config": ctx.config,
        "corpus_spec_sha256": files.sha256_file(ctx.root / "config/corpus.json"),
        "corpus_hash": ctx.manifest["corpus_hash"],
        "corpus_tokens": ctx.manifest["total_tokens"],
        "tokenizer_sha256": ctx.counter.sha256,
        "index_hash": ctx.index.hash(),
        "gold_sha256": files.sha256_file(ctx.root / questions.QUESTIONS_PATH),
        "run_order": {split: questions.run_order(ctx.questions, split, ctx.config["seeds"]["order"]) for split in ("dev", "heldout")},
        "prompts": prompts.hashes(ctx.root),
        "code": {f"ase/{p.name}": files.sha256_file(p) for p in sorted((ctx.root / "ase").glob("*.py"))},
    }
    record["stage_b_hash"] = files.hash_object({k: v for k, v in record.items() if k not in NOT_HASHED})
    return record


def write(ctx, pin_date, digests, recorded_at, with_local=False):
    blocking = problems(ctx, with_local)
    if blocking:
        raise ValueError("stage B cannot be frozen:\n" + "\n".join(blocking))
    record = build(ctx, pin_date, digests)
    record.update({"recorded_at_utc": recorded_at, "python": platform.python_version()})
    files.write_json(ctx.root / STAGE_B_PATH, record)
    return record


def verify(ctx):
    path = ctx.root / STAGE_B_PATH
    if not path.exists():
        return False, ["stage B is not frozen"]
    recorded = files.read_json(path)
    current = build(ctx, recorded["model_pin_date"], recorded["model_digests"])
    kept = {k: v for k, v in recorded.items() if k not in NOT_HASHED}
    messages = [f"CHANGED {key}" for key, value in kept.items() if current.get(key) != value]
    if files.hash_object(kept) != recorded["stage_b_hash"]:
        messages.append("the stage B record was edited")
    if messages:
        return False, messages
    return True, [f"OK stage B hash {recorded['stage_b_hash']}"]

"""Turn stored calls into results/runs_table.csv: one row per model and question.

The table holds ids, 0/1 outcomes, tokens, seconds and cost. It holds no corpus
text, no gold answers and no replies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ase import analysis, config, files, grading, questions, runner
from ase.config import STEPS

TABLE_PATH = "results/runs_table.csv"
ANSWER_STEPS = ("answer1", "answer2", "answer3", "stuff", "closed")
SMOKE_TABLE_PATH = "results/smoke_table.csv"
# Steps that start with the same reusable prompt prefix, for the cached cost estimate.
PREFIX = {"answer1": "answer", "answer2": "answer", "answer3": "answer", "checker1": "checker", "checker2": "checker"}
# The steps a question needs, for every model, before it counts.
NEEDS = {"has_main": STEPS}


def complete_rounds(manifest, done, needed):
    """How many rounds, counted from the first, every active model has finished."""
    blocks = questions.rounds(manifest["order"], manifest["round_size"])
    models = runner.active_models(manifest)
    for number, block in enumerate(blocks):
        if any(step not in done.get((m, qid), {}) for m in models for qid in block for step in needed):
            return number
    return len(blocks)


def cached_cost(record, price, writes_here, share):
    """List price when the reusable start of the prompt is cached. An estimate, assuming 100% hits.

    writes_here: how much of this call is the one cache write, as a share of the
    model's calls with this prefix. share: the part of the input that is reusable.
    """
    if record["status"] == "skipped":
        return 0.0
    values = [record.get("input_tokens"), record.get("output_tokens")]
    values += [price.get(k) for k in ("input_per_mtok", "output_per_mtok", "cache_read_per_mtok", "cache_write_per_mtok")]
    if any(v is None for v in values):
        return np.nan
    tokens_in, tokens_out, price_in, price_out, price_read, price_write = values
    prefix = tokens_in * share
    # One write per model and prefix, spread evenly over the calls that share it.
    input_cost = (tokens_in - prefix) * price_in + prefix * ((1 - writes_here) * price_read + writes_here * price_write)
    return (input_cost + tokens_out * price_out) / 1e6


def complete_at(ids, sets):
    """True when some listed set of evidence is entirely among the passage ids."""
    return any(all(any(p == want or p.startswith(f"{want}#") for p in ids) for want in group) for group in sets)


def lost_between(earlier, later, sets):
    """True when a needed passage present earlier is gone later."""
    needed = {want for group in sets for want in group}
    held = {w for w in needed if any(p == w or p.startswith(f"{w}#") for p in earlier)}
    kept = {w for w in needed if any(p == w or p.startswith(f"{w}#") for p in later)}
    return bool(held - kept)


def _cost(record, price):
    if record["status"] == "skipped":
        return 0.0
    values = (record.get("input_tokens"), record.get("output_tokens"), price.get("input_per_mtok"), price.get("output_per_mtok"))
    if any(v is None for v in values):
        return np.nan
    tokens_in, tokens_out, price_in, price_out = values
    return (tokens_in * price_in + tokens_out * price_out) / 1e6


def table(manifest, done, question_list, prices):
    by_id = {q["id"]: q for q in question_list}
    unknown = sorted(set(manifest["order"]) - set(by_id))
    if unknown:
        raise runner.RunError(f"questions of this run are missing from the question file: {', '.join(unknown[:5])}")
    finished = {name: complete_rounds(manifest, done, needed) for name, needed in NEEDS.items()}
    rows = []
    for model in runner.active_models(manifest):
        price = prices.get(model) or {}
        calls = {}
        for qid in manifest["order"]:
            for step, record in done.get((model, qid), {}).items():
                if record["status"] != "skipped":
                    kind = PREFIX.get(step, step)
                    calls[kind] = calls.get(kind, 0) + 1
        for position, qid in enumerate(manifest["order"]):
            stored = done.get((model, qid))
            if not stored:
                continue
            q = by_id[qid]
            number = position // manifest["round_size"]
            row = {
                "run_id": manifest["run_id"],
                "split": manifest["split"],
                "group": manifest["group"],
                "model": model,
                "question_id": qid,
                "category": q["category"],
                "pair_id": q.get("pair_id") or "",
                "round": number,
                "answerable": int(q["gold"]["action"] == "answer"),
                **{name: int(number < count) for name, count in finished.items()},
                "score1": stored.get("answer1", {}).get("score1", np.nan),
            }
            sets = questions.evidence_sets(q["gold"])
            seen = {k: stored.get(f"answer{k}", {}).get("evidence_ids") for k in (1, 2, 3)}
            for k in (1, 2):
                row[f"complete{k}"] = np.nan if seen[k] is None else int(complete_at(seen[k], sets))
            for k in (2, 3):
                earlier = [p for j in range(1, k) for p in (seen[j] or [])]
                row[f"lost{k}"] = np.nan if seen[k] is None else int(lost_between(earlier, seen[k], sets))
            for k in (1, 2):
                record = stored.get(f"checker{k}")
                verdict = (record or {}).get("checker")
                # A wrong format counts as 'not sufficient', so the arms that needed this call move on to an empty answer.
                row[f"chk{k}_ok"] = np.nan if record is None else int(verdict is not None)
                row[f"suff{k}"] = np.nan if record is None else int(bool(verdict) and verdict["sufficient"])
            for step in ANSWER_STEPS:
                record = stored.get(step)
                if record is None:
                    result = dict.fromkeys(analysis.FLAGS, np.nan)
                elif record["status"] == "skipped":
                    result = {**dict.fromkeys(analysis.FLAGS, 0), "unreadable": 1}
                else:
                    result = grading.grade(record["text"], q["gold"])
                for key in analysis.FLAGS:
                    row[f"{step}_{key}"] = result[key]
            for step in STEPS:
                record = stored.get(step)
                skipped = record is not None and record["status"] == "skipped"
                for column, source in (("in", "input_tokens"), ("out", "output_tokens"), ("sec", "latency_s")):
                    value = np.nan if record is None else 0 if skipped else record.get(source)
                    row[f"{step}_{column}"] = np.nan if value is None else value
                row[f"{step}_usd"] = np.nan if record is None else _cost(record, price)
                if record is None:
                    row[f"{step}_usd_cached"] = np.nan
                else:
                    tokens_in = record.get("input_tokens")
                    share = min(1.0, record.get("cacheable_share", 0.0)) if tokens_in else 0.0
                    row[f"{step}_usd_cached"] = cached_cost(record, price, 1.0 / calls.get(PREFIX.get(step, step), 1), share)
            row["design_hash"] = manifest["fingerprint"]["design_hash"]
            row["stage_b_hash"] = manifest["fingerprint"]["stage_b_hash"] or ""
            rows.append(row)
    return pd.DataFrame(rows)


def score_run(root, run_id, question_list):
    """Grade one run and replace its rows in the runs table."""
    manifest = runner.read_manifest(root, run_id)
    gold_now = files.sha256_file(root / questions.QUESTIONS_PATH)
    if manifest["split"] == "heldout" and gold_now != manifest["fingerprint"]["gold_sha256"]:
        raise runner.RunError("the gold file changed since this held-out run began")
    priced = manifest["model_config"] if manifest["split"] == "heldout" else config.load(root)["models"]
    prices = {model: priced[model].get("price") for model in manifest["models"]}
    frame = table(manifest, runner.load_calls(root, run_id), question_list, prices)
    if frame.empty:
        raise runner.RunError(f"{run_id} has no stored calls")
    frame["gold_sha256"] = gold_now
    # Smoke results are kept apart from reported results.
    path = root / (SMOKE_TABLE_PATH if manifest.get("smoke") else TABLE_PATH)
    combined = frame
    if path.exists():
        old = read_table(path)
        combined = pd.concat([old[old["run_id"] != run_id], frame], ignore_index=True)
    combined = combined.sort_values(["run_id", "model", "round", "question_id"], kind="stable")
    files.write_text(path, combined.to_csv(index=False))
    return frame


def read_table(path):
    text_columns = ("run_id", "split", "group", "model", "question_id", "category", "pair_id", "design_hash", "stage_b_hash", "gold_sha256")
    return pd.read_csv(path, dtype={c: str for c in text_columns}, keep_default_na=True, na_values=[""]).fillna(
        {"pair_id": "", "stage_b_hash": ""}
    )

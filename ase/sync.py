"""Combine the runs/ folders of several sessions, and carry them through a private Kaggle dataset.

The pattern follows ai-analyst-eval: pull the dataset, merge by id, run, push a
new session folder. This study does not allow a question to be rerun, so the
merge is stricter. When two sessions made the same call, the earlier one is
kept, answers built on the discarded checker reply are discarded with it, and
every such case is recorded. Sessions that disagree about what a run is are
refused. The dataset holds model replies and must stay private.
"""

from __future__ import annotations

import datetime
import json
import os
import pathlib
import secrets
import shutil
import subprocess
import tempfile
import zipfile

from ase import files, runner
from ase.config import STEPS

MANIFEST_PATH = "results/merge_manifest.json"
DATASET = "ase-runs"
IMMUTABLE = ("run_id", "split", "group", "smoke", "models", "model_config", "order", "round_size", "phases", "quota_policy", "fingerprint")
# The checker replies each step was built on. STEPS lists every parent before its children.
PARENTS = {"answer2": ("checker1",), "checker2": ("checker1",), "answer3": ("checker1", "checker2")}
RUN_FILES = ("manifest.json", "calls.jsonl", "equivalence.jsonl")


def read_log(path):
    """Records of a saved log. A half-written last line is skipped; the source file is not changed."""
    path = pathlib.Path(path)
    if not path.exists():
        return []
    lines = [line for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    records = []
    for number, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if number != len(lines) - 1:
                raise runner.RunError(f"{path} is damaged on line {number + 1}") from None
    return records


def _run_folders(folder):
    for path in sorted(pathlib.Path(folder).rglob("manifest.json")):
        try:
            manifest = files.read_json(path)
        except (OSError, ValueError):
            continue
        if isinstance(manifest, dict) and {"run_id", "fingerprint", "order"} <= set(manifest):
            yield path.parent, manifest


def _unzip_all(folder, scratch):
    """Kaggle may hand folders back as zip files. Unpack them away from the source."""
    for number, archive in enumerate(sorted(pathlib.Path(folder).rglob("*.zip"))):
        try:
            with zipfile.ZipFile(archive) as handle:
                handle.extractall(pathlib.Path(scratch) / f"{number}-{archive.stem}")
        except zipfile.BadZipFile:
            raise runner.RunError(f"{archive} is not a readable zip file") from None


def _canonical(record):
    return files.hash_object(record)


def merge_calls(copies):
    """copies: one list of records per session. Returns (kept records, conflicts)."""
    chains = {}
    for number, records in enumerate(copies):
        for record in records:
            key = (record["model"], record["question_id"])
            chain = chains.setdefault(key, {}).setdefault(number, {})
            chain[record["step"]] = record
    kept, conflicts = [], []
    for (model, qid), sessions in sorted(chains.items()):
        chosen = {}
        for step in STEPS:
            candidates = [chain for chain in sessions.values() if step in chain]
            valid = [c for c in candidates if all(c.get(p) == chosen.get(p) for p in PARENTS.get(step, ()))]
            if valid:
                chosen[step] = min((c[step] for c in valid), key=lambda r: (r["at"], _canonical(r)))
            seen = {_canonical(c[step]) for c in candidates}
            winner = _canonical(chosen[step]) if step in chosen else None
            if seen - {winner}:
                conflicts.append({"model": model, "question_id": qid, "step": step, "kept": winner, "discarded": sorted(seen - {winner})})
        kept.extend(chosen.values())
    return kept, conflicts


def _in_run_order(records, manifest):
    position = {qid: number for number, qid in enumerate(manifest["order"])}
    return sorted(
        records,
        key=lambda r: (r["at"], r.get("phase", 0), r.get("round", 0), r["model"], position.get(r["question_id"], 0), STEPS.index(r["step"])),
    )


def _activity(manifest, records):
    times = [event["at"] for event in manifest.get("history", [])]
    times += [r["at"] for r in records]
    if manifest.get("stop"):
        times.append(manifest["stop"]["at"])
    return (max(times, default=""), len(records))


def merge_run(run_id, sessions):
    """sessions: (where, manifest, calls, equivalence records). Returns (manifest, calls, equivalence, new conflicts)."""
    first_where, first = sessions[0][0], sessions[0][1]
    for where, manifest, _, _ in sessions[1:]:
        differs = [key for key in IMMUTABLE if manifest.get(key) != first.get(key)]
        if differs:
            raise runner.RunError(
                f"run {run_id}: {where} and {first_where} differ in {', '.join(differs)}. "
                "They are not the same run and cannot be merged. Nothing was written."
            )
    calls, found = merge_calls([calls for _, _, calls, _ in sessions])
    latest = max((s for s in sessions), key=lambda s: _activity(s[1], s[2]))[1]
    merged = dict(latest)

    history = {(e["at"], e["event"]) for _, m, _, _ in sessions for e in m.get("history", [])}
    merged["history"] = [{"at": at, "event": event} for at, event in sorted(history)]
    dropped = {}
    for _, manifest, _, _ in sessions:
        for model, why in manifest.get("dropped", {}).items():
            if model not in dropped or why["at"] < dropped[model]["at"]:
                dropped[model] = why
    merged["dropped"] = dropped

    kept = {(r["model"], r["question_id"], r["step"]): _canonical(r) for r in calls}
    discarded = {}
    for conflict in found + [c for _, m, _, _ in sessions for c in m.get("sync", {}).get("conflicts", [])]:
        key = (conflict["model"], conflict["question_id"], conflict["step"])
        discarded.setdefault(key, set()).update(conflict["discarded"])
    conflicts = [
        {"model": m, "question_id": q, "step": s, "kept": kept.get((m, q, s)), "discarded": sorted(hashes - {kept.get((m, q, s))})}
        for (m, q, s), hashes in sorted(discarded.items())
        if hashes - {kept.get((m, q, s))}
    ]
    merged.pop("sync", None)
    if conflicts:
        merged["sync"] = {"conflicts": conflicts}

    active = runner.active_models(merged)
    complete = all((m, q, s) in kept for m in active for q in merged["order"] for s in STEPS)
    if complete:
        merged["status"] = "complete"
        merged.pop("stop", None)
    elif merged["status"] == "complete":
        merged["status"] = "paused"

    extra = {}
    for _, _, _, records in sessions:
        for record in records:
            key = (record["model"], record["question_id"], record["step"])
            if key not in extra or (record["at"], _canonical(record)) < (extra[key]["at"], _canonical(extra[key])):
                extra[key] = record
    equivalence = sorted(extra.values(), key=lambda r: (r["at"], r["model"], r["question_id"], r["step"]))
    return merged, _in_run_order(calls, merged), equivalence, conflicts


def _merge_locks(claims):
    """The first held-out run of a group is the only one. Later ones are reported."""
    holders, extra = {}, []
    for group, entries in sorted(claims.items()):
        by_run = {}
        for entry in entries:
            run_id = entry["run_id"]
            if run_id not in by_run or entry["created_at_utc"] < by_run[run_id]["created_at_utc"]:
                by_run[run_id] = entry
        ranked = sorted(by_run.values(), key=lambda e: (e["created_at_utc"], e["run_id"]))
        holders[group] = ranked[0]
        extra.extend({"group": group, "run_id": e["run_id"], "holder": ranked[0]["run_id"]} for e in ranked[1:])
    return holders, extra


def merge(root, folders=()):
    """Merge this project's runs with every saved run found under the folders.

    Everything is checked before anything is written. Merging twice changes nothing.
    """
    root = pathlib.Path(root)
    folders = [pathlib.Path(f) for f in folders]
    for folder in folders:
        if not folder.is_dir():
            raise runner.RunError(f"{folder} is not a folder")
    with tempfile.TemporaryDirectory() as scratch:
        places = [(root / runner.RUNS_DIR, "this project")]
        locks = [root / runner.LOCK_PATH]
        for number, folder in enumerate(folders):
            unpacked = pathlib.Path(scratch) / str(number)
            unpacked.mkdir()
            _unzip_all(folder, unpacked)
            places += [(folder, str(folder)), (unpacked, str(folder))]
            locks += sorted(folder.rglob("heldout_lock.json")) + sorted(unpacked.rglob("heldout_lock.json"))

        runs, sources, seen = {}, [], set()
        for place, label in places:
            if not place.is_dir():
                continue
            for directory, manifest in _run_folders(place):
                if directory.resolve() in seen:
                    continue
                seen.add(directory.resolve())
                run_id = manifest["run_id"]
                runner.run_dir(root, run_id)
                calls = read_log(directory / "calls.jsonl")
                where = f"{label}: {directory.relative_to(place)}"
                runs.setdefault(run_id, []).append((where, manifest, calls, read_log(directory / "equivalence.jsonl")))
                digest = files.sha256_file(directory / "calls.jsonl") if (directory / "calls.jsonl").exists() else None
                sources.append({"run_id": run_id, "source": where, "records": len(calls), "calls_sha256": digest})

        claims = {}
        for path in locks:
            if path.exists():
                for group, entry in files.read_json(path).items():
                    claims.setdefault(group, []).append(entry)
        merged = {run_id: merge_run(run_id, sessions) for run_id, sessions in sorted(runs.items())}
        for run_id, (manifest, _, _, _) in merged.items():
            if manifest["split"] == "heldout":
                created = min((e["at"] for e in manifest["history"]), default="")
                entry = {"run_id": run_id, "created_at_utc": created, "stage_b_hash": manifest["fingerprint"]["stage_b_hash"]}
                known = [e["run_id"] for e in claims.get(manifest["group"], [])]
                if run_id not in known:
                    claims.setdefault(manifest["group"], []).append(entry)

    holders, second = _merge_locks(claims)
    summary = {"sources": sources, "second_heldout_runs": second, "runs": {}}
    for run_id, (manifest, calls, equivalence, conflicts) in merged.items():
        directory = runner.run_dir(root, run_id)
        files.write_text(directory / "calls.jsonl", "".join(json.dumps(r, sort_keys=True) + "\n" for r in calls))
        if equivalence:
            files.write_text(directory / "equivalence.jsonl", "".join(json.dumps(r, sort_keys=True) + "\n" for r in equivalence))
        runner.save_manifest(root, manifest)
        summary["runs"][run_id] = {"status": manifest["status"], "records": len(calls), "calls_made_twice": len(conflicts)}
    if holders:
        files.write_json(root / runner.LOCK_PATH, holders)
    files.write_json(root / MANIFEST_PATH, summary)
    return summary


def kaggle_command(args):
    try:
        done = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=1800, check=False)
    except FileNotFoundError:
        raise runner.RunError("the kaggle command is not installed: python3 -m pip install kaggle") from None
    return done.returncode, (done.stdout + done.stderr).strip()


def _secrets_into(env):
    """Inside a Kaggle notebook, read the API credentials from Add-ons, Secrets."""
    try:
        from kaggle_secrets import UserSecretsClient

        client = UserSecretsClient()
    except Exception:
        return
    for name in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
        if name not in env:
            try:
                env[name] = client.get_secret(name)
            except Exception:
                pass


def dataset_slug(env=None):
    env = os.environ if env is None else env
    _secrets_into(env)
    owner = env.get("ASE_KAGGLE_USER") or env.get("KAGGLE_USERNAME")
    if not owner:
        raise runner.RunError("set KAGGLE_USERNAME with KAGGLE_KEY or KAGGLE_API_TOKEN (Kaggle: Add-ons, Secrets)")
    return f"{owner}/{env.get('ASE_RUNS_DATASET') or DATASET}"


def _download(slug, destination, kaggle):
    return kaggle(["datasets", "download", "-d", slug, "-p", str(destination), "--unzip"])


def pull(root, first=False, kaggle=kaggle_command, env=None):
    """Bring every earlier session into runs/. A failed download stops unless this is the first session."""
    slug = dataset_slug(env)
    with tempfile.TemporaryDirectory() as folder:
        code, output = _download(slug, folder, kaggle)
        if code != 0:
            if not first:
                raise runner.RunError(
                    f"could not download {slug}: {output[-300:]}\nDo not start a run without the earlier sessions. "
                    "If no session has been saved yet, add --first."
                )
            return {"dataset": slug, "downloaded": False, "runs": {}}
        summary = merge(root, [folder])
    return {"dataset": slug, "downloaded": True, **{k: summary[k] for k in ("runs", "second_heldout_runs")}}


def push(root, first=False, kaggle=kaggle_command, env=None, stamp=None):
    """Save this project's runs as a new session folder in the private dataset."""
    root = pathlib.Path(root)
    slug = dataset_slug(env)
    if not any((root / runner.RUNS_DIR).glob("*/manifest.json")):
        raise runner.RunError("there is no run to push")
    stamp = stamp or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + secrets.token_hex(2)
    with tempfile.TemporaryDirectory() as folder:
        stage = pathlib.Path(folder)
        code, output = _download(slug, stage, kaggle)
        exists = code == 0
        if not exists and not first:
            raise runner.RunError(
                f"could not download {slug}: {output[-300:]}\nPushing now could lose earlier sessions. "
                "If the dataset does not exist yet, add --first."
            )
        for archive in sorted(stage.glob("*.zip")):
            shutil.unpack_archive(str(archive), str(archive.with_suffix("")))
            archive.unlink()
        summary = merge(root, [stage] if exists else [])
        session = stage / f"session_{stamp}"
        for run_id in summary["runs"]:
            target = session / "runs" / run_id
            target.mkdir(parents=True)
            for name in RUN_FILES:
                source = runner.run_dir(root, run_id) / name
                if source.exists():
                    shutil.copy2(source, target / name)
        if (root / runner.LOCK_PATH).exists():
            shutil.copy2(root / runner.LOCK_PATH, session / "heldout_lock.json")
        metadata = {"title": slug.split("/")[1], "id": slug, "licenses": [{"name": "CC0-1.0"}], "isPrivate": True}
        files.write_json(stage / "dataset-metadata.json", metadata)
        verb = ["datasets", "version", "-m", f"session {stamp}"] if exists else ["datasets", "create"]
        code, output = kaggle([*verb, "-p", str(stage), "--dir-mode", "zip"])
        if code != 0 or "error" in output.lower():
            raise runner.RunError(f"push failed, so keep this session's runs/ and results/ folders: {output[-300:]}")
    return {"dataset": slug, "session": session.name, "runs": summary["runs"], "second_heldout_runs": summary["second_heldout_runs"]}

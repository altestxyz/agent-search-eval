"""Small file helpers shared by the pipeline."""

from __future__ import annotations

import json
import os
import pathlib

from ase import freeze


def read_json(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def write_text(path, text):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json(path, obj):
    write_text(path, json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def read_jsonl(path):
    path = pathlib.Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_jsonl(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(obj, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def repair_jsonl(path):
    """Drop a half-written last line left by a crash. Damage anywhere else raises."""
    path = pathlib.Path(path)
    if not path.exists():
        return False
    lines = path.read_text(encoding="utf-8").split("\n")
    kept = [line for line in lines if line.strip()]
    for number, line in enumerate(kept):
        try:
            json.loads(line)
        except json.JSONDecodeError:
            if number != len(kept) - 1:
                raise ValueError(f"{path} is damaged on line {number + 1}") from None
            write_text(path, "".join(good + "\n" for good in kept[:-1]))
            return True
    if kept and lines[-1] != "":
        write_text(path, "".join(good + "\n" for good in kept))
    return False


def sha256_file(path):
    return freeze.sha256_hex(pathlib.Path(path).read_bytes())


def hash_object(obj):
    return freeze.sha256_hex(freeze.canonical_json_bytes(obj))

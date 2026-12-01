"""Canonical hashing for the frozen design.

This module is tooling and is not part of the hash. It hashes content, so that
reformatting, comments and key order cannot change a hash while any real edit
does. A hash shows what the design said. It does not show when it was written:
the timestamp comes from the notebook run history, not from this file.
"""

from __future__ import annotations

import datetime
import hashlib
import io
import json
import pathlib
import platform
import tokenize

DESIGN_FILES = {
    "plan/plan.json": "canonical-json",
    "ase/stats.py": "source-no-comments",
    "ase/arms.py": "source-no-comments",
}

FROZEN_PATH = "plan/frozen_design.json"


def canonical_json_bytes(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def normalize_source(text):
    """Drop full-line comments, blank lines and trailing spaces.

    Inline comments raise ValueError, because they cannot be removed without
    parsing and a frozen file must not depend on them.
    """
    comment_lines = set()
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT:
            before = tok.line[: tok.start[1]]
            if before.strip():
                raise ValueError(f"inline comment on line {tok.start[0]}: put it on its own line")
            comment_lines.add(tok.start[0])
    kept = []
    for number, line in enumerate(text.splitlines(), start=1):
        if number in comment_lines:
            continue
        stripped = line.rstrip()
        if stripped:
            kept.append(stripped)
    return "\n".join(kept) + "\n"


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(root, relpath, method):
    path = pathlib.Path(root) / relpath
    if method == "canonical-json":
        data = canonical_json_bytes(json.loads(path.read_text(encoding="utf-8")))
    elif method == "source-no-comments":
        data = normalize_source(path.read_text(encoding="utf-8")).encode("utf-8")
    else:
        raise ValueError(f"unknown method {method}")
    return sha256_hex(data)


def compute(root):
    files = {}
    for relpath, method in sorted(DESIGN_FILES.items()):
        files[relpath] = {"sha256": file_digest(root, relpath, method), "method": method}
    design_hash = sha256_hex(canonical_json_bytes({p: f["sha256"] for p, f in files.items()}))
    return files, design_hash


def write(root, status):
    if status not in ("proposed", "frozen"):
        raise ValueError("status must be proposed or frozen")
    files, design_hash = compute(root)
    record = {
        "stage": "A",
        "status": status,
        "design_hash": design_hash,
        "files": files,
        "recorded_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "note": "A hash shows content, not date. The date of the freeze comes from the notebook run history.",
    }
    out = pathlib.Path(root) / FROZEN_PATH
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def verify(root):
    """Return (ok, messages). ok is False when any frozen file differs from the record."""
    recorded = json.loads((pathlib.Path(root) / FROZEN_PATH).read_text(encoding="utf-8"))
    files, design_hash = compute(root)
    messages = []
    ok = True
    for relpath, info in recorded["files"].items():
        now = files.get(relpath, {}).get("sha256")
        if now != info["sha256"]:
            ok = False
            messages.append(f"CHANGED {relpath}")
    for relpath in files:
        if relpath not in recorded["files"]:
            ok = False
            messages.append(f"NEW {relpath}")
    if design_hash != recorded["design_hash"]:
        ok = False
        messages.append("design hash differs")
    if ok:
        messages.append(f"OK {recorded['status']} design hash {design_hash}")
    return ok, messages

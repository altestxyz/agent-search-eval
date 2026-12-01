"""Prompt files, the user messages built around them, and the reply schemas."""

from __future__ import annotations

import pathlib

from ase import files
from ase.corpus import render_passage

PROMPT_DIR = "prompts"
NAMES = ("answer", "checker", "closed_book")

_NULLABLE_STRING = {"anyOf": [{"type": "string"}, {"type": "null"}]}

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["answer", "abstain"]},
        "answer": {"type": "string"},
        "version": _NULLABLE_STRING,
        "evidence_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["action", "answer", "version", "evidence_ids"],
    "additionalProperties": False,
}

CHECKER_SCHEMA = {
    "type": "object",
    "properties": {"sufficient": {"type": "boolean"}, "query": {"type": "string"}},
    "required": ["sufficient", "query"],
    "additionalProperties": False,
}


def load(root):
    return {name: (pathlib.Path(root) / PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8").strip() for name in NAMES}


def hashes(root):
    return {f"{PROMPT_DIR}/{name}.txt": files.sha256_file(pathlib.Path(root) / PROMPT_DIR / f"{name}.txt") for name in NAMES}


def format_passages(passages):
    """passages: (id, text) pairs in the order the model should read them."""
    if not passages:
        return "(no passages found)"
    return "\n\n".join(render_passage(passage_id, text) for passage_id, text in passages)


def answer_user(question, passages):
    return f"Passages:\n\n{format_passages(passages)}\n\nQuestion: {question}"


def closed_user(question):
    return f"Question: {question}"


def checker_user(question, passages, queries):
    done = "\n".join(f"- {query}" for query in queries)
    return f"Passages:\n\n{format_passages(passages)}\n\nSearches so far:\n{done}\n\nQuestion: {question}"

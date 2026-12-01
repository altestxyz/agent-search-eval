"""Token counting. Only the real Qwen tokenizer is accepted at stage B."""

from __future__ import annotations

import math
import pathlib
from collections.abc import Callable
from dataclasses import dataclass

from ase import files

TOKENIZER_PATH = "data/tokenizer.json"
ESTIMATE_CHARS_PER_TOKEN = 3.0


@dataclass(frozen=True)
class Counter:
    name: str
    count: Callable[[str], int]
    sha256: str | None = None


def estimate_counter():
    """A rough, deliberately high count for work before the tokenizer is downloaded."""
    return Counter("estimate", lambda text: math.ceil(len(text) / ESTIMATE_CHARS_PER_TOKEN))


def load_counter(root):
    path = pathlib.Path(root) / TOKENIZER_PATH
    if not path.exists():
        return estimate_counter()
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return estimate_counter()
    tokenizer = Tokenizer.from_file(str(path))
    return Counter("qwen", lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids), files.sha256_file(path))

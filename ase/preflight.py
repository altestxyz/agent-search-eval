"""Checks that need no model call. The cheapest step, run first."""

from __future__ import annotations

import importlib.util
import os

from ase import config as settings
from ase import context, corpus, questions, tokens


def check(root, group, client_factory=None):
    """Return a list of problems for one group. An empty list means the check passed."""
    problems = [f"package missing: {name}" for name in ("numpy", "pandas", "tokenizers") if importlib.util.find_spec(name) is None]
    cfg = settings.load(root)
    plan = settings.load_plan(root)
    kaggle = False
    for key in settings.group_models(plan, group):
        model = cfg["models"][key]
        if not model.get("id"):
            problems.append(f"{key}: no model id")
        if model["route"] == "kaggle":
            kaggle = True
            price = model.get("price") or {}
            needed = ("input_per_mtok", "output_per_mtok", "cache_read_per_mtok", "cache_write_per_mtok", "date")
            lacking = [k for k in needed if price.get(k) is None]
            if lacking:
                problems.append(f"{key}: price fields missing: {', '.join(lacking)}")
        elif model.get("id") and client_factory is not None:
            try:
                if not client_factory(key).digest():
                    problems.append(f"{key}: {model['id']} is not downloaded")
            except Exception as error:
                problems.append(f"{key}: Ollama did not answer ({error})")
    if kaggle and not os.environ.get("MODEL_PROXY_ENV_FILE"):
        problems += [f"credential missing: {n}" for n in ("MODEL_PROXY_API_KEY",) if not os.environ.get(n)]
        if not (os.environ.get("MODEL_PROXY_URL") or os.environ.get("MODEL_PROXY_CHAT_URL")):
            problems.append("credential missing: MODEL_PROXY_URL")
    if not (root / corpus.MANIFEST_PATH).exists():
        problems.append("no corpus yet: run corpus build")
    else:
        try:
            manifest, documents, _ = context.build_index(root, cfg, tokens.load_counter(root))
            if len({d.version for d in documents}) < 2:
                problems.append("the corpus holds one version: the previous one is needed too")
            if manifest["total_tokens"] > manifest["token_ceiling"]:
                problems.append("the corpus is above the token ceiling")
        except (ValueError, FileNotFoundError) as error:
            problems.append(str(error))
    path = root / questions.QUESTIONS_PATH
    if not path.exists():
        problems.append(f"no {questions.QUESTIONS_PATH}")
    else:
        problems += questions.validate(questions.load(path), plan, complete=False, exact_passages=True)
    return problems

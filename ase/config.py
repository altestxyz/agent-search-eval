"""Tunable settings. Everything fixed by the design is read from plan/plan.json or the frozen modules."""

from __future__ import annotations

import pathlib

from ase import files
from ase.retrieval import SCORE_STATISTICS

CONFIG_PATH = "config/experiment.json"
PLAN_PATH = "plan/plan.json"
STEPS = ("answer1", "checker1", "answer2", "stuff", "checker2", "answer3", "closed")
REQUIRES = {"answer2": "checker1", "checker2": "checker1", "answer3": "checker2"}


def load(root):
    config = files.read_json(pathlib.Path(root) / CONFIG_PATH)
    check(config)
    return config


def load_plan(root):
    return files.read_json(pathlib.Path(root) / PLAN_PATH)


def check(config):
    phases = config["phases"]
    flat = [step for phase in phases for step in phase]
    if sorted(flat) != sorted(STEPS):
        raise ValueError(f"phases must list each of {', '.join(STEPS)} exactly once")
    for step, needed in REQUIRES.items():
        if flat.index(needed) > flat.index(step):
            raise ValueError(f"{needed} must come before {step}")
    retrieval = config["retrieval"]
    if retrieval["score_statistic"] not in SCORE_STATISTICS:
        raise ValueError(f"score_statistic must be one of {', '.join(SCORE_STATISTICS)}")
    if retrieval["passages_per_search"] < 1 or retrieval["evidence_cap"] < 1:
        raise ValueError("passages_per_search and evidence_cap must be at least 1")
    cap = config["limits"]["spend_cap_usd"]
    if cap is not None and cap <= 0:
        raise ValueError("spend_cap_usd must be positive, or null for none")
    if config["quota_policy"] not in ("stop", "resume_after_reset"):
        raise ValueError("quota_policy must be stop or resume_after_reset")


def group_models(plan, group):
    if group not in plan["groups"]:
        raise ValueError(f"unknown group {group}")
    return list(plan["groups"][group])


def tau(config, group):
    """The score cutoff for a group, or None if it has not been tuned. 'inf' and '-inf' are allowed."""
    value = config["retrieval"]["tau"].get(group)
    return None if value is None else float(value)

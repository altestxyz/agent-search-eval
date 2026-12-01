"""A throwaway project with made-up documents, questions and models. Test fixtures, not results."""

import hashlib
import json
import pathlib
import re
import shutil
import subprocess

import pytest

from ase import context, corpus, files, freeze, questions, tokens
from ase.clients import Reply

REPO = pathlib.Path(__file__).resolve().parent.parent
FAKE_QWEN = tokens.Counter("qwen", lambda text: len(text) // 4 + 1, "made-up")
DOCS = 8
PRICE = {"input_per_mtok": 1.0, "output_per_mtok": 2.0, "cache_read_per_mtok": 0.1, "cache_write_per_mtok": 1.25, "date": "2000-01-01"}


def make_questions(plan):
    out = []
    n = 0
    for category, splits in plan["categories"].items():
        for split, count in splits.items():
            paired = (count // 2) // 2 * 2
            for i in range(count):
                n += 1
                version = "v2" if n % 2 else "v1"
                doc = f"{version}:lib/docs/page{n % DOCS}.md#000"
                gold = {"action": "abstain"} if category == "unanswerable" else {"action": "answer", "facts": [[f"VAL{n}"]], "evidence": [doc]}
                if category == "version_conflict":
                    gold["version"] = version
                q = {"id": f"q{n:03d}", "category": category, "split": split, "question": f"What is setting number {n}?", "gold": gold,
                     "audit": {"by": "test"}}
                if i < paired:
                    q["pair_id"] = f"{category}-{split}-{i // 2}"
                    if category == "unanswerable":
                        q["gold"]["evidence"] = [f"made-up-{n}#000"]
                out.append(q)
    return out


class FakeClient:
    """Replies depend only on the model, the question and the step, so reruns agree."""

    def __init__(self, name, gold_by_text, seconds=1.0):
        self.name = name
        self.gold = gold_by_text
        self.seconds = seconds
        self.calls = 0

    def draw(self, *parts):
        return int(hashlib.sha256("|".join([self.name, *parts]).encode()).hexdigest(), 16) % 100

    def complete(self, system, user, max_tokens, schema, seed=None):
        self.calls += 1
        question = re.findall(r"^Question: (.*)$", user, re.MULTILINE)[-1]
        gold = self.gold[question]
        if "sufficient" in schema["properties"]:
            searches = user.count("\n- ")
            text = json.dumps({"sufficient": self.draw(question, "check", str(searches)) < 55, "query": f"follow up {question} {searches}"})
        else:
            # Different evidence gives a different draw, so the stored answers of one question can differ.
            right = self.draw(question, system, user) < 70
            if gold["action"] == "abstain":
                value = {"action": "abstain", "answer": ""} if right else {"action": "answer", "answer": "guess"}
            else:
                value = {"action": "answer", "answer": gold["facts"][0][0] if right else "wrong"}
            text = json.dumps({**value, "version": gold.get("version"), "evidence_ids": []})
        return Reply(text, len(user) // 4, 20, self.seconds, "stop")


def git(directory, *args):
    command = ["git", "-C", str(directory), "-c", "user.email=test@example.invalid", "-c", "user.name=test",
               "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def make_upstream(base, version):
    repo = base / f"upstream-{version}"
    (repo / "docs").mkdir(parents=True)
    for i in range(DOCS):
        (repo / "docs" / f"page{i}.md").write_text(
            f"# Page {i}\n\nSetting number {i} of {version}.\n\n## Follow\n\nfollow up notes for page {i}.\n", encoding="utf-8"
        )
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "docs")
    git(repo, "tag", version)
    return {"name": "lib", "version": version, "repo": repo.as_uri(), "tag": version, "commit": git(repo, "rev-parse", "HEAD"),
            "include": ["docs/*.md"]}


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    for folder in ("ase", "plan", "prompts", "config"):
        shutil.copytree(REPO / folder, root / folder, ignore=shutil.ignore_patterns("__pycache__", "frozen_stage_b.json"))
    freeze.write(root, "proposed")
    # Fixtures start without hosted model ids, prices or tau, whatever the real config holds,
    # and without a spend limit. Tests that need one set it.
    cfg = files.read_json(root / "config/experiment.json")
    cfg["limits"]["spend_cap_usd"] = None
    cfg["retrieval"]["tau"] = dict.fromkeys(cfg["retrieval"]["tau"])
    for model in [*cfg["models"].values(), cfg["authoring"]["writer"], cfg["authoring"]["auditor"]]:
        if model["route"] == "kaggle":
            model["id"] = None
            model["price"] = dict.fromkeys(model["price"])
    files.write_json(root / "config/experiment.json", cfg)
    spec = files.read_json(root / "config/corpus.json")
    spec["sources"] = [make_upstream(tmp_path, "v1"), make_upstream(tmp_path, "v2")]
    files.write_json(root / "config/corpus.json", spec)
    corpus.build(root, spec, FAKE_QWEN)
    plan = files.read_json(root / "plan/plan.json")
    made = make_questions(plan)
    files.write_text(root / questions.QUESTIONS_PATH, "".join(json.dumps(q) + "\n" for q in made))
    return root


def load(root):
    return context.load(root, FAKE_QWEN)


def fake_clients(ctx, group, **kwargs):
    gold = {q["question"]: q["gold"] for q in ctx.questions}
    return {key: FakeClient(key, gold, **kwargs) for key in ctx.plan["groups"][group]}


def edit_config(root, change):
    config = files.read_json(root / "config/experiment.json")
    change(config)
    files.write_json(root / "config/experiment.json", config)


def ready_for_stage_b(config):
    config["retrieval"]["tau"] = {"frontier": 5.0, "local": "inf"}
    for key, model in config["models"].items():
        model["id"] = model["id"] or f"made-up/{key}"
        if model["route"] == "kaggle":
            model["price"] = dict(PRICE)

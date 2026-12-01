"""Everything a run needs, loaded once and fingerprinted."""

from __future__ import annotations

import pathlib
from dataclasses import dataclass

from ase import chunking, config, corpus, files, freeze, prompts, questions, retrieval, tokens
from ase.pipeline import Pipeline

STAGE_B_PATH = "plan/frozen_stage_b.json"


@dataclass
class Context:
    root: pathlib.Path
    config: dict
    plan: dict
    counter: tokens.Counter
    manifest: dict
    documents: list
    index: retrieval.BM25Index
    prompts: dict
    questions: list

    @property
    def pipeline(self):
        return Pipeline(self.config, self.index, self.documents, self.prompts, self.counter.count)

    def call_settings(self):
        """The settings that change what a model is asked. Cutoffs, caps and prices only change the analysis."""
        retrieval_settings = {k: v for k, v in self.config["retrieval"].items() if k != "tau"}
        return {
            "chunking": self.config["chunking"],
            "retrieval": retrieval_settings,
            "max_output_tokens": self.config["limits"]["max_output_tokens"],
            "local_num_ctx": self.config["limits"]["local_num_ctx"],
            "models": {k: {f: m.get(f) for f in ("id", "route", "options")} for k, m in self.config["models"].items()},
            "phases": self.config["phases"],
            "seeds": self.config["seeds"],
        }

    def fingerprint(self):
        """Hashes of everything that must not change within one run."""
        stage_b = self.root / STAGE_B_PATH
        return {
            "design_hash": freeze.compute(self.root)[1],
            "config_hash": files.hash_object(self.call_settings()),
            "corpus_hash": self.manifest["corpus_hash"],
            "index_hash": self.index.hash(),
            "prompts": prompts.hashes(self.root),
            "gold_sha256": files.sha256_file(self.root / questions.QUESTIONS_PATH),
            "stage_b_hash": files.read_json(stage_b)["stage_b_hash"] if stage_b.exists() else None,
        }


def build_index(root, cfg, counter):
    if not (pathlib.Path(root) / corpus.MANIFEST_PATH).exists():
        raise ValueError("no corpus yet: run `python3 -m ase corpus build` (docs/RUNBOOK.md, step 2)")
    manifest, documents = corpus.load_documents(root)
    if manifest["token_counter"] != counter.name:
        raise ValueError(f"corpus was built with the {manifest['token_counter']} counter, now {counter.name}: rebuild the corpus")
    passages = chunking.chunk_corpus(documents, cfg["chunking"]["max_tokens"], counter.count)
    index = retrieval.BM25Index(passages, cfg["retrieval"]["k1"], cfg["retrieval"]["b"])
    return manifest, documents, index


def load(root, counter=None):
    root = pathlib.Path(root)
    cfg = config.load(root)
    counter = counter or tokens.load_counter(root)
    manifest, documents, index = build_index(root, cfg, counter)
    if not (root / questions.QUESTIONS_PATH).exists():
        raise ValueError(f"no {questions.QUESTIONS_PATH} yet (docs/QUESTIONS.md)")
    return Context(
        root=root,
        config=cfg,
        plan=config.load_plan(root),
        counter=counter,
        manifest=manifest,
        documents=documents,
        index=index,
        prompts=prompts.load(root),
        questions=questions.load(root / questions.QUESTIONS_PATH),
    )

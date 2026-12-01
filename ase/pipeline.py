"""The stored path of one question through one model.

search 1, answer 1, checker 1, search 2, answer 2, checker 2, search 3, answer 3,
plus the stuffed and closed-book answers. Arms are derived later (ase/arms.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ase import grading, prompts, retrieval

CHECKER_STEPS = ("checker1", "checker2")


@dataclass
class Request:
    system: str
    user: str
    max_tokens: int
    schema: dict
    meta: dict = field(default_factory=dict)


class Skip(Exception):
    """A step that cannot run because an earlier checker reply had the wrong format."""


class Pipeline:
    def __init__(self, config, index, documents, prompt_texts, count):
        self.count = count
        self.config = config
        self.index = index
        self.documents = documents
        self.prompts = prompt_texts

    def share(self, system, reused, user):
        """The part of the input that repeats from call to call: the instructions, and the documents for all docs."""
        total = self.count(system) + self.count(user)
        return round((self.count(system) + (self.count(reused) if reused else 0)) / total, 6) if total else 0.0

    def search(self, query):
        return self.index.search(query, self.config["retrieval"]["passages_per_search"])

    def evidence(self, question, done, depth):
        """Queries, search results and the capped passages after `depth` searches."""
        queries = [question]
        for step in CHECKER_STEPS[: depth - 1]:
            verdict = done[step].get("checker")
            if not verdict:
                raise Skip(f"no follow-up query: {step} gave none")
            queries.append(verdict["query"])
        searches = [self.search(query) for query in queries]
        ids = retrieval.merge_evidence([[pid for pid, _ in s] for s in searches], self.config["retrieval"]["evidence_cap"])
        passages = []
        for pid in ids:
            chunk = self.index.by_id[pid]
            passages.append((pid, f"Section: {chunk.heading}\n{chunk.text}" if chunk.heading else chunk.text))
        return queries, searches, ids, passages

    def request(self, step, question, done):
        """question: the question text. done: records of this model and question so far, by step."""
        answer_tokens = self.config["limits"]["max_output_tokens"]["answer"]
        checker_tokens = self.config["limits"]["max_output_tokens"]["checker"]
        if step == "closed":
            return Request(self.prompts["closed_book"], prompts.closed_user(question), answer_tokens, prompts.ANSWER_SCHEMA,
                           {"cacheable_share": self.share(self.prompts["closed_book"], "", prompts.closed_user(question))})
        if step == "stuff":
            user = prompts.answer_user(question, [(doc.id, doc.text) for doc in self.documents])
            documents = user[: user.rindex("Question: ")]
            meta = {"cacheable_share": self.share(self.prompts["answer"], documents, user)}
            return Request(self.prompts["answer"], user, answer_tokens, prompts.ANSWER_SCHEMA, meta)

        depth = {"answer1": 1, "checker1": 1, "answer2": 2, "checker2": 2, "answer3": 3}[step]
        queries, searches, ids, passages = self.evidence(question, done, depth)
        meta = {"queries": queries, "search_results": [[[pid, round(score, 6)] for pid, score in s] for s in searches], "evidence_ids": ids}
        if step == "answer1":
            meta["score1"] = retrieval.score_statistic(searches[0], self.config["retrieval"]["score_statistic"], question)
        if step in CHECKER_STEPS:
            user = prompts.checker_user(question, passages, queries)
            meta["cacheable_share"] = self.share(self.prompts["checker"], "", user)
            return Request(self.prompts["checker"], user, checker_tokens, prompts.CHECKER_SCHEMA, meta)
        user = prompts.answer_user(question, passages)
        meta["cacheable_share"] = self.share(self.prompts["answer"], "", user)
        return Request(self.prompts["answer"], user, answer_tokens, prompts.ANSWER_SCHEMA, meta)

    @staticmethod
    def record(step, request, reply):
        out = {
            "step": step,
            "status": "ok",
            "text": reply.text,
            "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens,
            "latency_s": reply.latency_s,
            "finish_reason": reply.finish_reason,
            **request.meta,
        }
        for key in ("model_reported", "cached_input_tokens"):
            if getattr(reply, key) is not None:
                out[key] = getattr(reply, key)
        if step in CHECKER_STEPS:
            out["checker"] = grading.parse_checker(reply.text)
        return out

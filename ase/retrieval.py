"""BM25 retrieval over passages, the score statistic, and how searches are combined."""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from ase import files

TERM = re.compile(r"[A-Za-z0-9]+(?:[_.\-][A-Za-z0-9]+)*")
SPLIT = re.compile(r"[_.\-]")
SCORE_STATISTICS = ("top1", "mean_topk", "margin", "top1_per_term")


def terms(text):
    """Lower-case terms. A compound such as ctx-size or llama_decode also yields its parts."""
    out = []
    for match in TERM.findall(text):
        low = match.lower()
        out.append(low)
        parts = SPLIT.split(low)
        if len(parts) > 1:
            out.extend(parts)
    return out


class BM25Index:
    def __init__(self, chunks, k1, b):
        if not chunks:
            raise ValueError("no passages to index")
        self.chunks = list(chunks)
        self.by_id = {chunk.id: chunk for chunk in self.chunks}
        if len(self.by_id) != len(self.chunks):
            raise ValueError("passage ids are not unique")
        self.k1 = float(k1)
        self.b = float(b)
        counts = [Counter(terms(f"{c.doc_id} {c.heading}\n{c.text}")) for c in self.chunks]
        self.lengths = np.array([sum(c.values()) for c in counts], dtype=float)
        self.average = float(self.lengths.mean())
        postings = {}
        for number, count in enumerate(counts):
            for term, tf in count.items():
                postings.setdefault(term, []).append((number, tf))
        self.postings = {
            term: (np.array([n for n, _ in items]), np.array([tf for _, tf in items], dtype=float)) for term, items in postings.items()
        }

    def search(self, query, k):
        """Top k passages with a positive score as (id, score). Ties keep corpus order."""
        scores = np.zeros(len(self.chunks))
        n = len(self.chunks)
        for term in sorted(set(terms(query))):
            if term not in self.postings:
                continue
            numbers, tf = self.postings[term]
            idf = math.log(1.0 + (n - numbers.size + 0.5) / (numbers.size + 0.5))
            norm = self.k1 * (1.0 - self.b + self.b * self.lengths[numbers] / self.average)
            scores[numbers] += idf * tf * (self.k1 + 1.0) / (tf + norm)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[i].id, float(scores[i])) for i in order if scores[i] > 0.0]

    def hash(self):
        return files.hash_object(
            {
                "k1": self.k1,
                "b": self.b,
                "term_pattern": TERM.pattern,
                "passages": [[c.id, c.heading, files.hash_object(c.text)] for c in self.chunks],
            }
        )


def score_statistic(results, name, query):
    """One number for how strong a search's evidence looks. Higher means stronger."""
    if name not in SCORE_STATISTICS:
        raise ValueError(f"unknown score statistic {name}")
    scores = [score for _, score in results]
    if not scores:
        return 0.0
    if name == "top1":
        return scores[0]
    if name == "mean_topk":
        return sum(scores) / len(scores)
    if name == "margin":
        return scores[0] - (scores[1] if len(scores) > 1 else 0.0)
    return scores[0] / max(1, len(set(terms(query))))


def merge_evidence(searches, cap):
    """Combine ranked id lists by turns (rank 1 of each search, then rank 2), without repeats."""
    merged = []
    for rank in range(max((len(s) for s in searches), default=0)):
        for results in searches:
            if rank < len(results) and results[rank] not in merged:
                merged.append(results[rank])
                if len(merged) == cap:
                    return merged
    return merged

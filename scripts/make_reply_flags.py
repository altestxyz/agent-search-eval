"""How results/reply_flags.csv was computed. It needs private files, so it does not run on a fresh clone.

Usage:  python3 scripts/make_reply_flags.py /path/to/a/private/working/copy out.csv

Reads data/ (documents and tokenizer), gold/questions.jsonl and runs/held-frontier/calls.jsonl from the
working copy, and results/runs_table.csv plus ase/ from this repository. Writes only out.csv, which holds
question ids, model codes and numbers:
  question_words    number of words in the question
  complete3         1 if every needed passage was present after the third search
  coverage_top*     share of the question's search terms found in the first 1, 3 or 6 passages
                    (plain counts terms; weighted counts rare terms for more)
Token counts use a small built-in copy of the tokenizer rules, so only numpy is needed.
The script replays all 480 first searches and stops if any result differs from the stored one.
"""

from __future__ import annotations

import csv
import json
import math
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ase import chunking, files, questions, retrieval, score  # noqa: E402

WORD = re.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|(?:(?![\r\n])[\W_])?[^\W\d_]+|\d| ?(?:(?!\s)[\W_])+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def token_counter(tokenizer_path):
    """Count tokens from a byte-pair tokenizer file."""
    data = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    merges = {(tuple(x.split(" ")) if isinstance(x, str) else tuple(x)): i for i, x in enumerate(data["model"]["merges"])}
    plain = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    shown = plain[:]
    extra = 0
    for byte in range(256):
        if byte not in plain:
            plain.append(byte)
            shown.append(256 + extra)
            extra += 1
    table = {byte: chr(code) for byte, code in zip(plain, shown)}
    cache = {}

    def pieces(word):
        if word not in cache:
            parts = list(word)
            while len(parts) > 1:
                rank, i = min((merges.get((parts[i], parts[i + 1]), math.inf), i) for i in range(len(parts) - 1))
                if rank == math.inf:
                    break
                parts[i : i + 2] = [parts[i] + parts[i + 1]]
            cache[word] = len(parts)
        return cache[word]

    return lambda text: sum(pieces("".join(table[b] for b in match.encode())) for match in WORD.findall(text))


def main(private, out):
    count = token_counter(private / "data" / "tokenizer.json")
    manifest = files.read_json(private / "data" / "corpus_manifest.json")
    chunks = []
    for entry in manifest["documents"]:
        text = (private / entry["file"]).read_text(encoding="utf-8")
        chunks += chunking.chunk_document(entry["id"], entry["version"], text, 350, count)
    index = retrieval.BM25Index(chunks, 1.2, 0.75)
    words = {c.id: set(retrieval.terms(f"{c.doc_id} {c.heading}\n{c.text}")) for c in chunks}

    gold_path = private / "gold" / "questions.jsonl"
    asked = {q["id"]: q for q in files.read_jsonl(gold_path)}
    stored = {}
    for record in files.read_jsonl(private / "runs" / "held-frontier" / "calls.jsonl"):
        stored.setdefault((record["model"], record["question_id"]), {})[record["step"]] = record
    with open(ROOT / "results" / "runs_table.csv", newline="") as handle:
        replies = [r for r in csv.DictReader(handle) if r["has_main"] == "1"]
    if replies[0]["gold_sha256"] != files.sha256_file(gold_path):
        raise SystemExit("the question file differs from the one behind runs_table.csv")

    def idf(term):
        n = len(index.postings[term][0]) if term in index.postings else 0
        return math.log(1 + (len(index.chunks) - n + 0.5) / (n + 0.5))

    rows = []
    for reply in replies:
        key = (reply["model"], reply["question_id"])
        first = stored[key]["answer1"]
        query, results = first["queries"][0], first["search_results"][0]
        if [(p, round(s, 6)) for p, s in index.search(query, 6)] != [tuple(x) for x in results]:
            raise SystemExit(f"search replay differs for {key}")
        sets = questions.evidence_sets(asked[key[1]]["gold"])
        complete = [int(score.complete_at(stored[key][f"answer{k}"]["evidence_ids"], sets)) for k in (1, 2, 3)]
        if any(int(float(reply[f"complete{k}"])) != complete[k - 1] for k in (1, 2)):
            raise SystemExit(f"stored passage flags differ for {key}")
        terms = set(retrieval.terms(query))
        row = {"question_id": key[1], "model": key[0], "question_words": len(asked[key[1]]["question"].split()), "complete3": complete[2]}
        for k in (1, 3, 6):
            found = terms & set().union(*[words[p] for p, _ in results[:k]])
            row[f"coverage_top{k}_plain"] = f"{len(found) / len(terms):.9f}"
            row[f"coverage_top{k}_weighted"] = f"{sum(idf(t) for t in sorted(found)) / sum(idf(t) for t in sorted(terms)):.9f}"
        rows.append(row)

    with open(out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["model"], r["question_id"])))
    print(f"{len(rows)} rows written; all first searches and stored passage flags match")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))

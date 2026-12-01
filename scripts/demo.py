"""Watch the search, check and search-again loop on a made-up document. No keys, no network, no model.

Usage:  python3 scripts/demo.py

The search, the merge of two searches, the prompts and the grading are the study's own code in ase/.
The "model" is a short script written for this demo, so the run shows how the loop works and says
nothing about how well any model performs. The document and the question are invented, and the demo
reads three passages per search because the document is tiny (the study read six).
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ase import chunking, files, grading, prompts, retrieval  # noqa: E402

PASSAGES_PER_SEARCH = 3

DOCUMENT = """# Lantern chat tool

## Installing

Download the program and run the installer. You can remove the program later from your system settings.

## Closing

To close the program, press Ctrl and C. The program finishes its current reply before it stops.

## Earlier releases

Earlier releases of the program kept settings in another folder. You can copy that folder by hand after an upgrade.

## The chat window

The chat window shows each reply as it arrives. Make the window wider to read long lines.

## Memory use

The program can need a lot of memory. Close other programs if replies arrive slowly.

## Conversation history

The `--keep-history FILE` switch saves every conversation to disk and loads that file at the next startup.

## Fonts

Choose a font and a text size on the display page.
"""

QUESTION = "How can I make the program remember my earlier chats after I close it?"
GOLD = {"action": "answer", "facts": [["--keep-history"]], "evidence": ["lantern.md#005"]}
FOLLOW_UP = "switch that saves conversation history to disk"
MARKER = "--keep-history"


def stand_in_check(passages):
    """Scripted stand-in for the model's check: enough only when a passage names the needed switch."""
    enough = any(MARKER in text for _, text in passages)
    return {"sufficient": enough, "query": FOLLOW_UP}


def stand_in_answer(passages):
    """Scripted stand-in for the model's answer."""
    for passage_id, text in passages:
        if MARKER in text:
            return {"action": "answer", "answer": MARKER, "version": None, "evidence_ids": [passage_id]}
    return {"action": "abstain", "answer": "", "version": None, "evidence_ids": []}


def main():
    settings = files.read_json(ROOT / "config" / "experiment.json")["retrieval"]
    chunks = chunking.chunk_document("lantern.md", "demo", DOCUMENT, 350, lambda text: len(text) // 4 + 1)
    index = retrieval.BM25Index(chunks, settings["k1"], settings["b"])

    def read(ids):
        return [(i, f"Section: {index.by_id[i].heading}\n{index.by_id[i].text}") for i in ids]

    print(f"Made-up document: {len(chunks)} passages")
    print(f"Question: {QUESTION}\n")

    queries, searches = [QUESTION], []
    for number in (1, 2, 3):
        results = index.search(queries[-1], PASSAGES_PER_SEARCH)
        searches.append([passage_id for passage_id, _ in results])
        passages = read(retrieval.merge_evidence(searches, PASSAGES_PER_SEARCH))
        print(f"Search {number}: {queries[-1]}")
        for passage_id, text in passages:
            print(f"  read {passage_id}  {text.splitlines()[0].removeprefix('Section: ')}")
        if number == 1:
            first = stand_in_answer(passages)
            print(f"  Single search would stop here and reply: {first['action']}")
        if number == 3:
            break
        request = prompts.checker_user(QUESTION, passages, queries)
        verdict = grading.parse_checker(json.dumps(stand_in_check(passages)))
        print(f"  Check ({len(request)} characters sent to the model): {'enough' if verdict['sufficient'] else 'not enough'}\n")
        if verdict["sufficient"]:
            break
        queries.append(verdict["query"])

    reply = stand_in_answer(passages)
    print(f"Agent reply after {len(searches)} search(es): {json.dumps(reply)}")
    for name, value in (("Single search", first), ("Agent", reply)):
        result = grading.grade(json.dumps(value), GOLD)
        print(f"{name} graded by script: {'correct' if result['strict'] else 'not correct'}")


if __name__ == "__main__":
    main()

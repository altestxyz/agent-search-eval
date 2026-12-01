# Question file

`gold/questions.jsonl`, one JSON object per line. It holds the gold answers, so it is never published.

```json
{"id": "q001", "category": "version_conflict", "split": "dev", "pair_id": "p01",
 "question": "<question text>",
 "gold": {"action": "answer", "facts": [["<accepted wording>", "<another wording>"]],
          "version": "v1.0.0", "evidence": ["v1.0.0:llama.cpp/<path>#000"]},
 "written_by": "<writer model>", "audit": {"by": "<auditor>, resolved by author", "date": "YYYY-MM-DD"}}
```

(Shown wrapped. Keep each object on one line.)

| Field | Rule |
| --- | --- |
| `id` | Unique. Letters, digits, `-` and `_`. It appears in the published runs table, so it must not hint at the answer |
| `category` | `first_search_sufficient`, `needs_reformulation`, `multi_hop`, `version_conflict` or `unanswerable` |
| `split` | `dev` or `heldout`. Counts per category are in `plan/plan.json` |
| `pair_id` | Optional. A look-alike pair has two members, one split and different evidence. At least 30 percent of questions are paired |
| `gold.action` | `abstain` for unanswerable questions, `answer` for all others |
| `gold.facts` | One list per required fact, each holding every accepted wording of that fact |
| `gold.version` | Required for version conflicts. The reply's `version` must then match (a leading `v` is ignored) |
| `gold.evidence` | Exact passage ids (`...#003`), all of those needed. Used for the stopping measures, retrieval checks and the pair check, not for grading |
| `gold.other_evidence` | Optional. A list of other passage sets that are each enough |
| `written_by` | The writer model. The auditor must differ |
| `audit.by` | Who checked the key. Filled by `audit stamp` or by hand |

Passage ids depend on the chunking. Changing `chunking.max_tokens` after writing means checking every evidence id again.

## How an answer is graded

- A fact counts only as a whole token: `-c` is not found in `--ctx-size`, and `1.0` is not found in `1.0.1`. Case and backticks are ignored.
- **Strict** also requires that nothing but the facts (and `and`, spaces, punctuation) is in `answer`. List every harmless variant, such as a unit (`"512"`, `"512 tokens"`).
- **Lenient** accepts extra words. It does not penalise a reply that lists both the right and a wrong value, which matters for version conflicts.

## Independence

The writer and the auditor are different models. Either may share a family with a tested model (Claude as fallback writer, Gemini as auditor); the results say so and call the keys model-audited.

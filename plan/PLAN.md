# Test plan, design stage A (version A2)

Status: **proposed**. It becomes frozen when the author approves it and runs `make freeze-design`. If this file and `plan.json` disagree, `plan.json` is the plan.
Nothing here contains a result. The author agreed the decision rules, eligibility limits and settings on 2026-11-26.

## Question and outcome

For a small documentation set, which should a product build: **All docs** (every document in the prompt), **Search once**, or an **Agent** that decides whether to search again, up to 3 searches?
The outcome is one recommendation with what it gives up in accuracy, trust, waiting time and cost. "No firm winner" is a valid result. The assumed user problem is a confident wrong answer the user cannot spot. That is a hypothesis, not user research.
What this can claim: which strategy did best end to end on this document set, search method, question mix and set of models. It does not isolate the value of the checker, the search depth or retrieval.

## Corpus and setup

- Part of the llama.cpp v1.0.0 docs (commit `b1b770d`, MIT) plus a previous version, up to about 29,000 Qwen tokens. Subset not chosen, size not measured.
- BM25 (k1 1.2, b 0.75), passages up to 350 tokens. Starting values.
- The first search uses the original question. No AI rewrite in P0.
- Every passage is labelled with its document and version. A search returns 6 passages and an answer sees at most 6; later searches are mixed in by turns.
- The checker is the answering model. It sees passages, past queries and the question, no answer, and returns enough yes or no and always a new query.
- Hosted requests use provider default temperature and no seed unless set per model. Local requests use temperature 0 and a seed.

## Stages

- **P0:** the three main strategies and side results on Claude Opus 5.5, Gemini 4 Argon and GPT-5.6 Terra through the Kaggle proxy. Pooled results average the models per question.
- **P1 (optional):** Qwen3.5 9B on Ollama, thinking off. Qwen2.5-Coder 14B only if the 9B fails the smoke test, by copying its settings from `L2` to `L1` in the config. Never in the headline, rules or average. Not run or incomplete: not mentioned. Completed: reported whatever the result, with accuracy and local waiting time only. Model and prompts are fixed before held-out results are seen, and whether to run never depends on them.

## Strategies

| Strategy | Final answer | Role |
| --- | --- | --- |
| All docs | all-docs answer | main, always tested, not assumed correct |
| Search once | answer 1 | main |
| Agent | answer at the first "enough", else answer 3 | main |
| Random | the agent's mix of 1, 2 and 3 searches by chance (expected value) | first side result |
| Always 2, always 3 | answer 2, answer 3 | side |
| Score rule | second search when search 1's top score is under a dev-tuned cutoff | exploratory |
| Best case | correct if any of the **three search answers** is correct (uses the key) | side |
| No docs | no-docs answer | prior knowledge |

Every question runs once per model through all three searches (7 calls), and each strategy picks among stored answers (`ase/arms.py`).

## Questions

240 questions, 80 dev (practice) and 160 held-out (test).

| Category | Dev | Held-out |
| --- | --- | --- |
| First search sufficient | 20 | 40 |
| Needs rewording | 16 | 34 |
| Multi-step | 17 | 33 |
| Old vs new version | 17 | 33 |
| Unanswerable | 10 | 20 |

At least 30 percent are look-alike pairs, both in the same split. Evidence names exact passages; a key may list other passage sets that are also enough.

- **Writer:** a non-frontier model first, tried on 10 practice questions. If 3 or more are bad (wrong fact, version or answerability, or ambiguous), Claude writes. One writer produces the final set; if it changes, trial questions are rewritten.
- **Auditor:** Gemini audits all 240 before any tested model runs on them, answering before it sees the key. It is never the writer.
- **Author:** resolves every disagreement, re-audits changed questions, and spot checks about 20 agreed ones (4 per category), answering first.
- Keys are reported as model-audited. Shared model families between writer, auditor and tested models are stated with the results.

## Grading (script, no AI judge)

- **Strict (headline):** one JSON object with exactly `action`, `answer`, `version`, `evidence_ids` (one code fence ignored); right action; every required fact in an accepted wording; nothing in `answer` except those wordings, "and", spaces and punctuation; right version where the key names one. An abstention has an empty answer.
- **Lenient:** right action, facts and version; extra text tolerated.
- An unreadable reply is wrong. Declining an unanswerable question is correct.

## Measures

Accuracy (drives the decision); answer precision, shown with the share declined and unreadable; precision and recall of declining; **confident wrong rate** (answered, but wrong facts or version, or answered an unanswerable question, judged leniently); rescues and regressions against Search once; cost per question without caching (decides) and a cached estimate; median and 95th percentile wait.
The checker: **precision of "enough"** (main stopping measure) and recall, over the first two checks on answerable questions; **the share of those stops whose answer was right**, because passages being present does not show the answer succeeds; unanswerable questions separately. Needed passages pushed out by a later search are counted.
Results per model and per category are descriptive. Cost and waiting count only the calls a product would make: Agent stopping at 1 is 1 check and 1 answer, at 2 or 3 it is 2 checks and 1 answer; Always 2 is 1 check and 1 answer.

## Statistics

Paired bootstrap over questions, look-alike pairs resampled together, 10,000 resamples, 95 percent interval, seed 20261124.
**Gain supported:** at least 5 points and the interval above zero. **Not supported:** top below 5. **Within margin:** bottom above -5. **Behind:** top below -5. Otherwise inconclusive. Under 100 test questions is exploratory.
Power is low: about 20 to 49 percent for a true 5-point gain at 160 questions (earlier simulation without pair resampling), and a true gain of exactly 5 passes at most about half the time at any sample size.

## Decision rules (agreed 2026-11-26)

Comparisons: Agent minus Search once (gain), Agent minus All docs (margin), Search once minus All docs (margin). Rules 3 and 4 also read a margin test in reverse.
Eligibility: Agent costs at most 2.5 times Search once and waits at most 3 times (95th percentile, per model then averaged). All docs waits at most 3 times, with no fixed cost multiple; the multiple is stated with any recommendation.
Apply in order and stop at the first match.

| # | Condition | Result |
| --- | --- | --- |
| 1 | Fewer than 100 test questions | No recommendation |
| 2 | Agent eligible, supported gain over Once, within margin of All docs, cheaper than All docs | Agent |
| 3 | Once behind All docs, All docs eligible, and Agent not eligible or All docs within margin of Agent | All docs |
| 4 | Once within margin of All docs; All docs eligible, cheaper than Once and within margin of Once | All docs |
| 5 | Once within margin of All docs | Search once |
| 6 | Anything else | No firm winner |

- Rule 4 cannot fire on uncached cost unless All docs sends fewer tokens than one search. It is there for the cached estimate.
- Known edge: an Agent dearer than All docs is never picked.
- If All docs or Agent wins with a higher confident wrong rate than Search once, a warning shows both rates. The winner stands.

## Cost

Uncached cost decides. The cached estimate assumes, for each model and prompt prefix, one cache write and 100 percent hits afterwards (a best case). The reusable prefix is the instructions, plus the documents for All docs; its size is estimated with the local tokenizer, and provider minimum sizes and lifetimes are ignored. The same rules are applied to it and a different result is stated. It says nothing about waiting time. All costs are list-price equivalents with a price date.

## Fail-fast checks

Technical faults only, never wrong answers. Stops are resumable and stored calls are kept.

1. `preflight` (no calls): packages, credentials, ids, prices, local model, documents, questions.
2. `check-model`: one call per model; fails on unreadable reply, missing token count or cut-off.
3. `tune retrieval` (no calls): is the evidence in search 1, by category? "First search sufficient" should mostly pass and "needs rewording" mostly fail.
4. Smoke run: 3 dev questions per category. Fails on an error, a cut-off reply, a missing token count, or more than 2 unreadable replies for a model. Results kept apart. Then `budget` projects cost.
5. During runs: 8 unreadable replies in a row from a model, or the spend limit, stops the run.
6. After the first practice round: the cost projection must fit the quota.

Spend limit: USD 130 per run at list price. A run stops there and can resume if the limit is raised.

## Stopping rules

Rounds of 10 in a fixed order spread over categories; every model finishes a round before the next starts. A quota stop pauses the group and the same run resumes. A run ended early is analysed on complete rounds only; ending it is decided and recorded before any held-out result is scored. The held-out set runs once. An unavailable model is reported and dropped, never substituted. Infrastructure errors are retried 3 times; unreadable replies are not retried. A fix after the freeze is a dated deviation.

## Freeze

Practice may change the retriever, passages, prompts, score cutoff and output limits, not the decision rules or eligibility limits. Stage A (this plan, `arms.py`, `stats.py`) is then frozen, and stage B pins models, prices, corpus, questions, gold hash, prompts, code and seeds before the held-out run. Later changes are exploratory.

## Limits known in advance

One corpus, one search method, low power; models may already know llama.cpp; 29,000 tokens is small next to hosted context windows, so nothing carries to large document sets; strict grading depends on complete keys; writer, auditor and tested models may share mistakes; extra searches can push good passages out; hosted waits are measured through a shared proxy.

## Dated deviations

- **2026-11-28, approved by the author before the held-out run resumed.** Gemini 4 Argon returned a reply with no message and 0 output tokens for held-out `q0115`, first answer, in two sessions and one diagnostic request, which the frozen code treats as a server fault and stops on. Rule from now on: a reply from this model with one choice, no message, 0 output tokens and a prompt token count is stored as an empty answer (finish reason `no_message_deviation`), so it is unreadable, counts as wrong and is not retried. Applied by a wrapper outside the frozen files; code, questions, keys, grading, decision rules and stored calls are unchanged. Interim scores at 11 of 16 rounds had been viewed before this decision. The write-up reports the number of such replies and, if a verdict is close to its bar, the result with and without the affected questions.

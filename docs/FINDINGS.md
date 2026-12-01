# Additional results and method detail

This page holds the detail that was moved out of the blog post to keep it short. "Single search" answers after one search. The "agent" (agentic RAG) checks the passages and can search up to three times. "Correct" means strict script grading.

Unless a line says otherwise, `python3 scripts/verify_post.py` recomputes the numbers from the files in this repository. The results below are exploratory unless they are one of the three planned comparisons. "Built after the test" marks rules that were designed once the results were known.

- [A cheaper trigger: the keyword-score rule](#a-cheaper-trigger-the-keyword-score-rule)
- [Two rules built after the test](#two-rules-built-after-the-test)
- [Reworded questions](#reworded-questions)
- [Multi-fact questions](#multi-fact-questions)
- [The frozen plan: verdicts and recommendation](#the-frozen-plan-verdicts-and-recommendation)
- [How the run was done](#how-the-run-was-done)
- [Prices and waits](#prices-and-waits)
- [Before you use this pattern](#before-you-use-this-pattern)

## A cheaper trigger: the keyword-score rule

A score rule decides whether to search again without asking a model. It searches a second time only if the top passage of the first search scores under 28.26. It reads that score and nothing else: not the question, the passage text or an answer. The cutoff was fixed on 10 practice questions before the test, and the rule searches at most twice. Its second search reuses the query from the agent's check, so the two setups differ in when and how often they search.

| 480 replies | Agent | Score rule |
| --- | ---: | ---: |
| Correct | 393 | 371 |
| Missed answers (answerable question, "no answer") | 22 | 38 |
| Confidently wrong replies | 6 | 12 |
| Stopped after one search with evidence missing (of 114) | 5 | 15 |
| Searched again although evidence was present (of 306) | 0 | 102 |
| Correct on multi-fact questions (of 99) | 71 | 56 |
| Model calls | 1,129 | 741 |
| List price, USD | 10.51 | 6.94 |
| Median wait, seconds | 5.32 | 3.88 |
| 95th percentile (P95) wait, seconds | 9.49 | 6.70 |

- The agent's lead of 22 correct replies has a 95 percent interval from about 10 to 36.
- The agent cost 51 percent more.
- The rule searched again on 96 of 102 reworded replies but on only 15 of 99 multi-fact replies.
- Raw keyword scores tend to rise with question length. Across the 160 questions the correlation is 0.54.
- **One example.** The two-fact question traced in Figure 6 of the post (`q0194`) had a first-search score of 43.42, above the cutoff. The rule stopped after one search and all three models failed. The agent's check asked for another search, and all three models then answered correctly.
- **Random control.** Spreading the agent's mix of one, two and three searches across replies by chance gives about 344 correct replies, against 393.

## Two rules built after the test

The agent's lead depends on how well the cheaper rule is tuned. Both rules below choose each question's cutoff from the other questions (leave one question out). Both were built after the results were known, so they need testing on new questions.

| Setup | Correct | List price, USD | Second searches | Extra searches with evidence present (of 306) | Early stops with evidence missing (of 114) | Agent's lead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Retuned score rule | 383 | 8.64 | 459 | 288 | 3 | 10 (about 2 to 19) |
| Word-coverage rule, best of six | 385 | 8.28 | 417 | 249 | 0 | 8 |
| Always search twice | 385 | 8.83 | 480 | 306 | 0 | 8 |
| Agent | 393 | 10.51 | 169 | 0 | 5 | none |

- The word-coverage rule searches again if the first three passages hold too small a share of the query's terms. Picking the best of six variants favors it.
- The retuned score rule searched twice on 459 of 480 replies, so it behaved almost like always searching twice. Always searching twice scored 2 more correct replies than that rule for $0.19 more, which makes the fixed second search the simpler choice on this data.
- The agent stayed ahead of both rules on each of the three models, by 1 to 5 correct replies.

Run `python3 scripts/coverage_rule.py` to see all six coverage variants. It reads `results/reply_flags.csv`, which was computed from files that are not published (see `scripts/make_reply_flags.py`).

## Reworded questions

The category was planned before the test: questions that can be answered, but whose wording differs from the passage, so that a keyword search should miss it. It models users who don't know the terms their documents use.

**How the 34 test questions were made.** As first written, one search still found the evidence for 23 of the 34. Before the test run, Claude reworded 19 of those until one search missed, and kept 4 that could not be made to miss fairly. The rewording check used search results only, never model answers. Rewording this way can tilt the comparison toward a setup that searches again. These counts are not checked by the script.

| 102 reworded replies | Single search | Agent |
| --- | ---: | ---: |
| Correct | 17 | 71 |
| Every needed passage available | 12 after the first search | 76 when the agent stopped |
| Missed answers | 81 | 18 |
| Confidently wrong replies | 1 | 2 |

- The gain is 52.9 points (16.7 to 69.6 percent). A 95 percent interval computed after the test runs from about 41 to 65 points.
- All 5 of the agent's early stops with evidence missing were on reworded questions.
- A second search does not always recover the passage. On one question (`q0172`) no search retrieved it for any model. Two models searched three times and declined, and the third stopped after one search with a confidently wrong reply.

**Without the reworded questions** (computed after the test): single search got 303 and the agent 322 of 378 replies right (80.2 and 85.2 percent). That is a lead of 5.0 points, with a 95 percent interval from 1.8 to 8.9 points.

## Multi-fact questions

Each answer needs several facts from the documents.

| 99 multi-fact replies | Single search | Agent |
| --- | ---: | ---: |
| Correct | 53 | 71 |
| Every needed passage available | 78 after the first search | 96 when the agent stopped |
| Missed answers | 14 | 2 |
| Confidently wrong replies | 7 | 0 |

The gain is 18.2 points (53.5 to 71.7 percent), with a 95 percent interval from 6.7 to 30.4 points.

## The frozen plan: verdicts and recommendation

The plan was fixed before the test and names three main comparisons, in points of strict accuracy with 95 percent intervals. A gain is "supported" at 5 points or more with the interval above zero. A setup is "behind" when the top of its interval is under -5.

| Id | Comparison | Difference | Verdict |
| --- | --- | --- | --- |
| P1 | Agent minus single search | +15.2 (10.2 to 20.3) | Supported |
| P2 | Agent minus all documents | -4.4 (-7.6 to -1.3) | Inconclusive against a 5-point margin |
| P3 | Single search minus all documents | -19.6 (-25.9 to -13.6) | Behind |

**Recommendation under the plan's decision rules: send all documents** (rule 3).

| Eligibility test | Limit | Agent | All documents |
| --- | --- | ---: | ---: |
| Price per question, times single search | Agent at most 2.5; none for all documents | 2.29 | 12.45 |
| P95 wait, times single search | At most 3 | 2.46 | 1.04 |

Rule 3 applies because single search is behind all documents, all documents is eligible, and all documents is within the 5-point margin of the agent. The best-case caching estimate gives the same recommendation. So if all your documents fit in one prompt, test sending all of them first.

**Statistical power was low.** The plan estimated only about a 20 to 49 percent chance of confirming a true 5-point gain with 160 questions.

**Departures from the plan.**

- The author viewed interim results after 11 of 16 rounds. The run then finished with unchanged questions, grading and decision rules.
- Gemini 4 Argon returned the same empty reply to one question in repeated attempts, and it was scored as wrong. Without that question, the three verdicts and the recommendation stay the same.

## How the run was done

Lines marked (not checked) come from private files or study notes, so `verify_post.py` cannot recompute them.

- **Replay.** Each model ran each question one time through all three searches. Every setup picks from those stored replies, so none ran as a live product.
- **Size and cost.** The held-out run made 3,360 calls costing $80.93 at list price, with provider default settings, through the Kaggle model proxy.
- **Statistics.** Intervals come from a paired bootstrap over questions with 10,000 resamples. Look-alike pairs are resampled together. The 480 replies come from 160 questions and three models, so they are not independent, and intervals are not corrected for multiple comparisons.
- **Per model.** The agent's gains over single search were 24 correct replies for Claude Opus 5.5, 31 for Gemini 4 Argon and 18 for GPT-5.6 Terra, each of 160.
- **Prior knowledge.** Without any documents, the models scored 17.7 percent, counting correct declines on unanswerable questions. On the 111 questions that no model answered without documents, the agent led by 15.6 points (9.5 to 22.1).
- **Writing and auditing (not checked).** Claude Sonnet 5 wrote the questions. Gemini 3 Flash Preview audited all 240 answer keys before any tested model saw them. The first audit disputed 7 questions: 4 keys were kept and 3 questions reworded.
- **Spot check (not checked).** The author checked 20 questions using excerpts that Claude chose: 11 keys matched, 3 differed, 2 partly matched, 3 stayed unsure and 1 was skipped.
- **Question limits (not checked).** "Unanswerable" refers to the selected document sections. A few look-alike pairs are weak or reuse practice facts.
- **Practice (not checked).** Tuning stopped after 10 of 80 practice questions, and the search settings kept their starting values.

## Prices and waits

- Prices are list prices recorded on November 26, 2026. Gemini 4 Argon uses its price from December 1, 2026, which is twice the introductory price in force during the run (the introductory comparison is not checked by the script).
- The caching estimate assumes one cache write and then full cache hits, which is a best case that was not measured live. It puts all documents at $4.32 and the agent at $9.86 for 480 replies. The Gemini cache-write price in it is an assumption.
- Waits were measured through a shared model service, so yours can differ.
- The post and the table above report each setup's percentile per model, then average the three. By model, the agent's P95 wait ran from 4.17 to 16.90 seconds.
- Pooled across all 480 replies, P95 was 14.7 seconds for the agent and 6.1 for single search. The agent's pooled median was 3.9 seconds.

## Before you use this pattern

These points are judgment from one small test, not measured results.

- **Private data.** The test used public documents. It did not check access rules for the new queries an agent writes.
- **Data flow.** Every check and every answer sends retrieved passages to the model, so your data rules must cover both calls.
- **Failure behaviour.** No check follows the third search, so a missing passage can still produce a wrong answer.
- **Your question mix.** The gain depends on how often users' words differ from your documents, and how often answers need several facts.

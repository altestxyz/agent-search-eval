# agent-search-eval

> Should a question-answering agent search again when one search isn't enough? The code, the frozen test plan and one row of results per model and question, for three models on 160 questions about llama.cpp documentation.

On this test, an agent that checks its search results and can search again (agentic RAG) answered 393 of 480 replies correctly, against 320 for a single search: 81.9 against 66.7 percent. It cost 2.3 times as much at list price and had 2.5 times the slow-case (P95) wait.

Read two things with that number:

- **Sending every document scored higher.** It got 86.2 percent at 12.45 times the single-search price, and the frozen plan's decision rules recommend it for a corpus this small.
- **The gain is largest on questions worded differently from the documents.** On those 34 questions, correct replies rose from 17 to 71 of 102. On the other 126 questions, the agent led by 5.0 points (computed after the test).

More results and method detail are in [`docs/FINDINGS.md`](docs/FINDINGS.md). This follows an earlier study of what the model reads: [Better context made small AI agents up to 10 points more accurate](https://medium.com/@al-ai/better-context-made-small-ai-agents-up-to-10-points-more-accurate-6ffd9e794c33).

![Accuracy rose 15.2 points, from 66.7 to 81.9 percent, with gains on answerable, reworded and multi-fact questions](docs/figures/0-hero.png)

## Reproduce the results

You need Python 3.10 or later, Git and `make`. No API key and no model call is needed.

```
git clone --branch v1.0 --depth 1 https://github.com/altestxyz/agent-search-eval.git
cd agent-search-eval
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e ".[dev,tokens]"   # this package, test tools and the tokenizer library
make test                                   # offline tests
make verify-design                          # the design files still match their saved fingerprint
python3 scripts/verify_post.py              # recomputes the numbers in the blog post and findings
```

To watch the search, check and search-again loop on a made-up document, with a scripted stand-in for the model:

```
python3 scripts/demo.py
```

`requirements-lock.txt` lists the package versions the checks were last run with. To use them, run `python3 -m pip install -r requirements-lock.txt` before the install line.

To regenerate the report from the saved results:

```
python3 -m ase analyze --run-id held-frontier
```

This rewrites `results/report_held-frontier.md` and `results/analysis_held-frontier.json`. The numbers match. `git diff` can show last-decimal differences in the JSON file and one missing field, `calls_made_twice`, which needs the private run folder.

To download the same documents and search them yourself (needs access to GitHub and Hugging Face):

```
python3 -m ase corpus fetch
python3 -m ase corpus build
python3 -m ase search "how do I set the server port"
```

## What the study found

160 held-out questions, each answered by three models, so 480 replies per setup. Correct means strict script grading: the right action, facts and software version, with nothing extra in the answer.

| Setup | Correct | Correct, percent | USD per question | Median wait | 95th percentile wait |
| --- | ---: | ---: | ---: | ---: | ---: |
| All documents in the prompt | 414 | 86.2 | 0.1188 | 2.74 s | 4.02 s |
| **Agent (up to three searches)** | **393** | **81.9** | **0.0219** | **5.32 s** | **9.49 s** |
| Always three searches | 391 | 81.5 | 0.0273 | 7.19 s | 11.27 s |
| Always two searches | 385 | 80.2 | 0.0184 | 4.70 s | 7.06 s |
| Keyword-score rule (exploratory) | 371 | 77.3 | 0.0145 | 3.88 s | 6.70 s |
| Single search | 320 | 66.7 | 0.0095 | 2.35 s | 3.85 s |

Prices are list prices without prompt caching. Gemini 4 Argon uses its price from December 1, 2026, which is twice the introductory price in force during the run. A best-case caching estimate makes all documents the cheaper of the top two (0.0090 against 0.0205 USD); it was not measured live. Waits are the average of the three models' own percentiles, measured through a shared model service.

The three planned comparisons, in points of strict accuracy with 95 percent intervals:

| Id | Comparison | Difference | Verdict |
| --- | --- | --- | --- |
| P1 | Agent minus single search | +15.2 (10.2 to 20.3) | Supported |
| P2 | Agent minus all documents | -4.4 (-7.6 to -1.3) | Inconclusive against a 5-point margin |
| P3 | Single search minus all documents | -19.6 (-25.9 to -13.6) | Behind |

Also worth knowing:

- Replies that wrongly said "no answer" fell from 98 with a single search to 22 with the agent. This comparison was not one of the planned three.
- Two cheaper rules built after the test came close to the agent: a retuned score rule (383 correct) and a word-coverage rule (385 correct for 8.28 USD against the agent's 10.51). Both need testing on new questions. See [the comparison](docs/FINDINGS.md#two-rules-built-after-the-test), or run `python3 scripts/coverage_rule.py`.
- The full report is in [`results/report_held-frontier.md`](results/report_held-frontier.md).

![Six setups ordered by price per question, with correct answers, missed answers, model calls and wait](docs/figures/1-what-each-extra-cent-buys.png)

## What this can't tell you

- It covers one small documentation set (30 files or file sections, 28,637 tokens), keyword search only and at most three searches. Meaning-based and hybrid search were not tested.
- Setups are chosen from stored replies (every question ran through all three searches once per model). The agent was not run as a live product.
- The 480 replies come from 160 questions and three models, so they are not 480 independent questions. Intervals are not corrected for multiple comparisons.
- AI models wrote the questions and audited the answer keys, and related models took the test. The author's spot check of the keys was small: 20 questions, with 11 matching, 3 differing, 2 partly matching, 3 unsure and 1 skipped.
- It is not a ranking of model vendors. Models ran with provider default settings.

## How the study works

1. A BM25 keyword search returns the top six of 149 passages (up to 350 tokens each).
2. The answering model judges whether those passages are enough, and writes a new query.
3. If they are not enough, the new query runs and the results are merged into at most six passages.
4. The model answers or says "no answer" after one, two or three searches.
5. A script grades each reply. No model judges an answer.

| Setting | Value |
| --- | --- |
| Documents | llama.cpp v1.0.0 (commit `b1b770d`) and v0.5.0 (commit `7fe450e`) |
| Questions | 160 held-out and 80 practice, in five categories |
| Tested models | `anthropic/claude-opus-5-5@default`, `google/gemini-4-argon`, `openai/gpt-5.6-terra` |
| Question writer and key auditor | `anthropic/claude-sonnet-5@default`, `google/gemini-3-flash-preview` |
| Run dates | November 27 to 29, 2026 (UTC) |
| Held-out cost | 3,360 calls, 80.93 USD at list price |
| Design hash | `7dcf4419a06ac5c01beca24896f471176341da5f638e0f478b047b8297a538cf` |
| Stage B hash | `fc0996b87a90a14fcb4e37e1dee570a4f889a7926c2ea45d78938179681de92c` |

**Reworded questions.** One search already found the evidence for 23 of the 34 held-out questions in this category as first written. Before the test run, Claude reworded 19 of them until one search missed, checked against search results only and never against model answers. The other 4 could not be made to miss fairly and were kept. This choice can favor setups that search again.

The plan is in [`plan/PLAN.md`](plan/PLAN.md), and every command is in [`docs/RUNBOOK.md`](docs/RUNBOOK.md).

## Layout

| Path | What it holds |
| --- | --- |
| `ase/` | the pipeline: corpus, retrieval, model clients, runner, grading, statistics and report |
| `config/` | pinned document sources, models and list prices |
| `prompts/` | the three prompt files |
| `plan/` | the test plan and the frozen design files |
| `results/` | results table, per-reply numbers for the late rules, report, analysis, merge manifest and held-out lock |
| `scripts/` | `verify_post.py` (checks the numbers), `demo.py` (offline walk-through), `coverage_rule.py` (rules built after the test), `make_reply_flags.py` (needs private files), `run_with_deviation.py` (see below) |
| `docs/` | findings and method detail, runbook, question file format and figures |
| `notebooks/` | the Kaggle session notebook |
| `tests/` | offline tests |
| `.github/` | automated checks that run on every push and pull request |

## Try it on your own documents

You can check what one keyword search finds in your own documents without any model call. Work in a separate copy of this repository, because editing the settings changes the study's design.

1. In `config/corpus.json`, replace `sources` with your Git repository (a web address, or `file:///` and the folder path), a tag, `"commit": null` and an `include` list of file patterns. Raise `token_ceiling` if your documents are larger.
2. Run `python3 -m ase corpus fetch`. It stops and prints the commit of your tag. Put that value in `commit`, then run it again.
3. Run `python3 -m ase corpus build`.
4. Run `python3 -m ase search "<a question in your users' words>"`. If the passage you need is missing, a second search has something to fix.

## Run your own test

Calling models costs money and needs your own question file, because this study's questions are not published. [`docs/QUESTIONS.md`](docs/QUESTIONS.md) describes the format and [`docs/RUNBOOK.md`](docs/RUNBOOK.md) gives the steps. Copy `.env.example` to `.env` for credentials, and never commit that file. `results/heldout_lock.json` records this study's held-out run and blocks a second one, so start your own study in a separate copy.

The runbook and notebook also describe an optional local run with Ollama. It was not part of the reported results. Install Ollama yourself from its official instructions.

## Clean up

Run `deactivate`, then delete the cloned folder. It holds the virtual environment, the downloaded documents and tokenizer, and any run folders. If you added credentials, revoke keys you no longer need. If you synced runs to a private Kaggle dataset, delete it there.

## Not published

The repository leaves out the test questions, answer keys, raw model replies, document text, run folders and credentials. You can recompute the headline numbers from `results/`, but you cannot re-grade the replies. `results/reply_flags.csv` holds numbers derived from the private files (question length, passage completeness after the third search and word-coverage shares), so you can check what follows from them but not the values. The quoted example questions and queries and the question writing, rewording, audit and spot-check counts also need the private files.

## Deviations and known issues

- **2026-11-27 (local time), interim look.** The author viewed interim results after 11 of 16 rounds. The run then finished with the same questions, grading and decision rules.
- **2026-11-28, empty reply.** Gemini 4 Argon returned the same empty reply to one question in repeated attempts. From then on it counted as wrong, applied by `scripts/run_with_deviation.py` outside the frozen files. Without that question, the three verdicts and the recommendation stay the same (`python3 scripts/verify_post.py`). Details are in [`plan/PLAN.md`](plan/PLAN.md).
- **One practice key.** The key for practice question `q0011` accepts only one of two valid spellings of a command-line flag. Practice questions are not part of the reported results.
- **Edits after the run.** Temporary folder paths in `results/merge_manifest.json` were replaced with a neutral label (checksums unchanged). The notebook now clones a tagged version and no longer runs a remote install script. The frozen code, configuration and plan are unchanged (`make verify-design`).
- **Unpinned tokenizer.** `config/corpus.json` downloads the tokenizer from the `main` revision on Hugging Face. If that file changes, `corpus build` can produce different passage boundaries.

## Data, attribution and licence

- Code: MIT, see [`LICENSE`](LICENSE). Results, figures, documentation and plan: CC BY 4.0, see [`LICENSE-DATA.md`](LICENSE-DATA.md).
- llama.cpp documentation: <https://github.com/ggml-org/llama.cpp>, MIT licence. Downloaded from the official repository and not redistributed here.
- Token counts use the tokenizer of Qwen2.5-Coder-7B-Instruct (Apache 2.0), downloaded from Hugging Face and not redistributed here.
- Frontier models were called through the Kaggle model proxy. Each provider's terms apply to your own use.
- Claude helped plan the study and write the code. Treat the code as model-generated and review it before you rely on it.
- The software and results are provided as is, with no warranty.
- This is independent work. It is not affiliated with or endorsed by the llama.cpp authors, Kaggle, Anthropic, Google, OpenAI or the Qwen team. Model names identify what was tested.

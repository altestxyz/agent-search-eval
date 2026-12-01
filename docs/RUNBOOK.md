# Runbook

All commands run from the repository root. Steps marked **author** are decisions or checks the pipeline does not make.

## 0. Set up

```
make install        # includes the Qwen tokenizer library
make test
make verify-design      # after any plan edit: python3 -m ase freeze-design (records a proposed hash)
```

## 1. Order of work

Corpus (2), writer trial and questions (3), smoke test and practice (4), approve and freeze the design (5), stage B (6), held-out (7), results (8). The design stays proposed until practice has taught what it will.

## 2. Corpus, checkpoint 3

```
python3 -m ase corpus fetch        # needs GitHub and Hugging Face
python3 -m ase corpus measure      # writes data/measure.csv
```

**Author:** choose the files (`include`, fnmatch patterns, where `*` also crosses folders) and add the previous version as a second entry in `config/corpus.json`. `fetch` prints the commit of a new tag so that you can check it and pin it. Then:

To take only part of a large file, list it in `include` and add `"sections": {"<path>": ["<Heading> > <Subheading>"]}` to that source. Each entry is the full heading trail; subsections are kept only if listed.

```
python3 -m ase corpus build        # refuses a corpus above the token ceiling
python3 -m ase search "some query"
```

## 3. Questions

Set `authoring.writer` and `authoring.auditor` in `config/experiment.json` (model id, route, prices). Writer calls use quota.

Add `--pairs` (even count, not for `unanswerable`) to ask for look-alike pairs; a question is kept only if its whole pair is valid. The final set needs the planned share of pairs.

**Writer trial (10 practice questions, 2 per category):**

```
python3 -m ase write --split dev --category multi_hop --count 2      # repeat for each category
python3 -m ase tune retrieval                                        # no calls
```

**Author:** read all 10. If 3 or more are bad (wrong fact, version or answerability, or ambiguous), stop using that writer, delete the trial lines and use Claude. A hand-written or chat-written `gold/questions.jsonl` is also accepted ([QUESTIONS.md](QUESTIONS.md)); set `written_by`. One writer for the final set.

**Audit**, after writing and before any tested model sees a question:

```
python3 -m ase audit estimate                  # before spending
python3 -m ase audit run --limit 10            # resumable; then without --limit
python3 -m ase audit review                    # gold/audit_review.md
```

**Author:** do the spot check first (answer before opening keys), then resolve each disputed question by editing `gold/questions.jsonl`. Run `audit run` again for changed questions, then:

```
python3 -m ase audit stamp --by "gemini, resolved by author" --date YYYY-MM-DD --resolved q0012 q0040
python3 -m ase questions --audited
```

`stamp` fills `audit.by` only for agreed questions and the ids you name as resolved. Keep a private backup of `gold/`: git ignores it.

## 4. Smoke test and practice

Put model ids and list prices (input, output, cache read, cache write, date) in the config. Set `limits.spend_cap_usd`. For the proxy set `MODEL_PROXY_URL` and `MODEL_PROXY_API_KEY` (or `MODEL_PROXY_ENV_FILE`).

```
python3 -m ase preflight
python3 -m ase check-model --model F1                     # each model; non-zero exit means fix it
python3 -m ase run start --run-id smoke-1 --split dev --group frontier --smoke
python3 -m ase smoke-check --run-id smoke-1
python3 -m ase score --run-id smoke-1                     # results/smoke_table.csv, never reported
python3 -m ase budget --run-id smoke-1 --smoke --questions 160
```

The smoke test needs 3 audited dev questions in every category, 105 calls per model. Then practice:

```
python3 -m ase run start --run-id dev-1 --split dev --group frontier --max-rounds 1
python3 -m ase score --run-id dev-1
python3 -m ase budget --run-id dev-1 --questions 160      # must fit the quota
python3 -m ase run resume --run-id dev-1
python3 -m ase score --run-id dev-1
python3 -m ase tune latency --run-id dev-1
python3 -m ase tune tau --run-id dev-1
python3 -m ase analyze --run-id dev-1
```

Changing prompts, chunking, retrieval, output limits or model settings needs a new run id. Setting tau, prices or the spend limit does not: score again.

**Optional local run (P1):** on a Kaggle GPU start `ollama serve`, `ollama pull qwen3.5:9b`, then the same steps with `--group local`. Some Ollama versions have been reported to ignore the JSON format for Qwen3.5 when thinking is off; the smoke test shows whether replies are readable.

## Several sessions (Kaggle)

Free quota runs out within a day, so one run takes several sessions. The same run id continues; nothing already stored is asked again. `notebooks/kaggle_run.ipynb` does the steps below.

```
python3 -m ase sync pull            # earlier sessions from the private dataset into runs/
python3 -m ase run resume --run-id dev-1
python3 -m ase sync push            # save this session as a new folder in the dataset
```

- The very first session has no dataset yet: add `--first` to `pull` and to `push`. At any other time a failed download stops the command.
- Credentials: `KAGGLE_USERNAME` with `KAGGLE_KEY` or `KAGGLE_API_TOKEN`. The dataset is `<user>/ase-runs`; change it with `ASE_RUNS_DATASET` or `ASE_KAGGLE_USER`. It holds model replies: keep it private.
- Run one session at a time. Pull before every session, and above all before `run start`.
- Saved folders can also be merged without the Kaggle command: `python3 -m ase merge /kaggle/input` (or any folders that hold saved `runs/`).
- Records are merged by model, question and step. If two sessions made the same call, the earlier one is kept, answers built on a discarded checker reply are dropped, and the report says how many. Sessions that disagree about the run (models, order, settings, hashes) are refused. Of two held-out runs in one group, only the first counts.
- Every session needs the same code, corpus, config and gold file, or `resume` refuses. After stage B the code includes `plan/frozen_stage_b.json`.
- `run resume --max-minutes 480` pauses cleanly before a session time limit, so there is still time to push.

## 5. Approve the design (author)

Settle [OPEN_POINTS.md](OPEN_POINTS.md), then `make freeze-design` where the notebook history will date it.

## 6. Stage B

```
python3 -m ase freeze-b --pin-date YYYY-MM-DD --check              # add --with-local to include P1
python3 -m ase freeze-b --pin-date YYYY-MM-DD
python3 -m ase verify-b
```

It pins models, prices, corpus, index, question order, gold hash, prompts, code, settings and seeds. Any later change blocks the held-out run: record it as a deviation in `plan/PLAN.md` and decide before freezing again. Set the local model before this step even if P1 runs later.

## 7. Held-out, once

```
python3 -m ase run start --run-id held-frontier --split heldout --group frontier
python3 -m ase run status --run-id held-frontier
python3 -m ase run resume --run-id held-frontier
```

- **Push after every session.** `results/heldout_lock.json` refuses a second held-out run. On a new machine pull first.
- Exit code 2: stopped for quota, the spend limit or unreadable replies. Read the message and `runs/<id>/manifest.json`, then resume.
- An unavailable model: `python3 -m ase run drop --run-id held-frontier --model F2 --reason "..."`.

## 8. Results

Only when the status is `complete`, or after you have recorded in `plan/PLAN.md` why it ended early.

```
python3 -m ase score --run-id held-frontier
python3 -m ase analyze --run-id held-frontier
```

`results/runs_table.csv` holds ids, outcomes, tokens, seconds and cost, and no text.

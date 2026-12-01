import argparse
import json
import pathlib
import sys
import time

from ase import freeze


def build_parser():
    parser = argparse.ArgumentParser(prog="ase")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("freeze-design", help="hash the design files and write plan/frozen_design.json")
    p.add_argument("--status", choices=["proposed", "frozen"], default="proposed")
    sub.add_parser("verify-design", help="check the design files against plan/frozen_design.json")

    p = sub.add_parser("corpus", help="fetch, measure and build the corpus")
    p.add_argument("action", choices=["fetch", "measure", "build"])
    p.add_argument("--allow-over", action="store_true", help="build above the token ceiling, for exploring only")

    p = sub.add_parser("questions", help="check the private question file")
    p.add_argument("--partial", action="store_true", help="do not require the planned counts yet")
    p.add_argument("--audited", action="store_true", help="require the author's audit on every question")

    p = sub.add_parser("search", help="show what one query retrieves")
    p.add_argument("query")

    p = sub.add_parser("preflight", help="checks that need no model call")
    p.add_argument("--group", choices=["frontier", "local"], default="frontier")

    p = sub.add_parser("write", help="ask the writer model for draft questions (appended unaudited)")
    p.add_argument("--split", choices=["dev", "heldout"], required=True)
    p.add_argument("--category", required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--pairs", action="store_true", help="ask for look-alike pairs; the count must be even")

    p = sub.add_parser("audit", help="model audit of the answer keys, and the author's review")
    p.add_argument("action", choices=["estimate", "run", "review", "stamp"])
    p.add_argument("--limit", type=int, help="run: audit at most this many questions")
    p.add_argument("--by", help='stamp: for example "gemini, resolved by author"')
    p.add_argument("--date", help="stamp: YYYY-MM-DD")
    p.add_argument("--resolved", nargs="*", default=[], help="stamp: disputed ids you have resolved")

    p = sub.add_parser("smoke-check", help="did the smoke run pass")
    p.add_argument("--run-id", required=True)

    p = sub.add_parser("check-model", help="send one trivial request through a model's route")
    p.add_argument("--model", required=True)

    p = sub.add_parser("run", help="start, resume or inspect a run")
    p.add_argument("action", choices=["start", "resume", "status", "drop"])
    p.add_argument("--run-id", required=True)
    p.add_argument("--split", choices=["dev", "heldout"])
    p.add_argument("--group", choices=["frontier", "local"])
    p.add_argument("--smoke", action="store_true", help="start: the small technical test on a few dev questions per category")
    p.add_argument("--max-rounds", type=int, help="dev only: stop after this many rounds")
    p.add_argument("--max-minutes", type=float, help="pause cleanly after this long, so the session can still be saved")
    p.add_argument("--override-quota-stop", metavar="REASON", help="continue after a quota stop, recording why")
    p.add_argument("--model", help="drop: the unavailable model")
    p.add_argument("--reason", help="drop: why it is unavailable")

    p = sub.add_parser("merge", help="combine saved runs/ folders of several sessions by call id")
    p.add_argument("folders", nargs="+", help="folders that hold saved runs, for example /kaggle/input")

    p = sub.add_parser("sync", help="carry runs between sessions through a private Kaggle dataset")
    p.add_argument("action", choices=["pull", "push"])
    p.add_argument("--first", action="store_true", help="no session has been saved yet")

    p = sub.add_parser("score", help="grade a run into results/runs_table.csv")
    p.add_argument("--run-id", required=True)

    p = sub.add_parser("tune", help="dev-only tuning aids")
    p.add_argument("what", choices=["tau", "latency", "retrieval"])
    p.add_argument("--run-id", help="tau and latency: a scored dev run")
    p.add_argument("--k", type=int, nargs="+", default=[1, 3, 6, 10], help="retrieval: depths to report")

    p = sub.add_parser("budget", help="list-price cost estimate from a scored run")
    p.add_argument("--run-id", required=True)
    p.add_argument("--smoke", action="store_true", help="the run is a smoke run")
    p.add_argument("--questions", type=int, default=160)

    p = sub.add_parser("equivalence", help="live agent check and search-1 repeats on 30 dev questions per model")
    p.add_argument("--run-id", required=True)

    p = sub.add_parser("freeze-b", help="pin everything tuned on dev")
    p.add_argument("--pin-date", required=True, help="the date model ids were pinned, YYYY-MM-DD")
    p.add_argument("--check", action="store_true", help="only list what still blocks the freeze")
    p.add_argument("--with-local", action="store_true", help="also check and pin the optional local model")
    p.add_argument("--skip-digests", action="store_true", help="do not ask a running Ollama for the local model digests")
    sub.add_parser("verify-b", help="check the current files against plan/frozen_stage_b.json")

    p = sub.add_parser("analyze", help="arms, comparisons and report for a scored run")
    p.add_argument("--run-id", required=True)
    return parser


def _clients(ctx, keys):
    from ase.clients import make_client

    return {key: make_client(ctx.config["models"][key], ctx.config, ctx.counter) for key in keys}


def _run_rows(root, run_id, smoke=False):
    from ase import score

    path = score.SMOKE_TABLE_PATH if smoke else score.TABLE_PATH
    if not (root / path).exists():
        raise ValueError(f"no {path} yet: score a run first")
    frame = score.read_table(root / path)
    frame = frame[frame["run_id"] == run_id]
    if frame.empty:
        raise ValueError(f"{run_id} is not in {path}: score it first")
    return frame


def runner_manifest_is_smoke(root, run_id):
    from ase import runner

    return bool(runner.read_manifest(root, run_id).get("smoke"))


def _authoring(args, root):
    from ase import authoring, config, context, questions, tokens, tune
    from ase.clients import make_client

    cfg = config.load(root)
    plan = config.load_plan(root)
    counter = tokens.load_counter(root)
    if args.cmd == "audit" and args.action == "review":
        print(json.dumps(authoring.review(root, plan, cfg["seeds"]["order"]), indent=2))
        print(f"worklist: {authoring.REVIEW_PATH}")
        return 0
    if args.cmd == "audit" and args.action == "stamp":
        if not args.by or not args.date:
            raise ValueError("stamp needs --by and --date")
        stamped, waiting = authoring.stamp(root, args.by, args.date, args.resolved)
        print(f"{stamped} stamped, {len(waiting)} still open: {', '.join(waiting[:20])}")
        return 0
    manifest, _, index = context.build_index(root, cfg, counter)
    if args.cmd == "audit" and args.action == "estimate":
        total = sum(sum(c.values()) for c in plan["categories"].values())
        print(json.dumps(tune.audit_estimate(total, manifest["total_tokens"], cfg["authoring"]["auditor"]["price"]), indent=2))
        return 0
    role = "writer" if args.cmd == "write" else "auditor"
    model = cfg["authoring"][role]
    if model.get("id") and model["id"] == cfg["authoring"]["auditor" if role == "writer" else "writer"].get("id"):
        raise ValueError("the writer and the auditor must be different models")
    client = make_client(model, cfg, counter)
    if args.cmd == "write":
        good, bad = authoring.write_questions(
            root, cfg, plan, index, client, args.split, args.category, args.count, time.sleep,
            pairs=args.pairs,
        )
        print(f"{len(good)} added to {questions.QUESTIONS_PATH}, {len(bad)} rejected to {authoring.REJECTED_PATH}")
        return 0
    count = authoring.audit(root, cfg, index, client, model["id"], time.sleep, limit=args.limit)
    print(f"audited {count} questions")
    return 0


def _dispatch(args, root):
    from ase import config, context, corpus, files, questions, tokens

    if args.cmd == "corpus":
        spec = corpus.load_spec(root)
        if args.action == "fetch":
            for source in spec["sources"]:
                print(source["name"], source["version"], corpus.fetch_source(root, source))
            print("tokenizer", corpus.fetch_tokenizer(root, spec))
            return 0
        counter = tokens.load_counter(root)
        if counter.name != "qwen":
            print("warning: counting with an estimate, not the Qwen tokenizer", file=sys.stderr)
        if args.action == "measure":
            import pandas as pd

            rows = corpus.measure(root, spec, counter)
            if not rows:
                raise ValueError("no sources fetched yet")
            frame = pd.DataFrame(rows).sort_values(["version", "source", "path"])
            files.write_text(root / corpus.MEASURE_PATH, frame.to_csv(index=False))
            print(frame.groupby(["version", "source"])["tokens"].agg(["count", "sum"]).to_string())
            print(f"per file: {corpus.MEASURE_PATH}")
            return 0
        manifest = corpus.build(root, spec, counter, args.allow_over)
        print(f"{len(manifest['documents'])} documents, {manifest['total_tokens']} tokens ({counter.name}), hash {manifest['corpus_hash']}")
        return 0

    if args.cmd == "questions":
        found = questions.load(root / questions.QUESTIONS_PATH)
        problems = questions.validate(found, config.load_plan(root), complete=not args.partial, require_audit=args.audited)
        print("\n".join(problems) if problems else f"OK {len(found)} questions")
        return 1 if problems else 0

    if args.cmd == "search":
        cfg = config.load(root)
        _, _, index = context.build_index(root, cfg, tokens.load_counter(root))
        for pid, value in index.search(args.query, cfg["retrieval"]["passages_per_search"]):
            print(f"{value:8.3f}  {pid}  {index.by_id[pid].heading}")
        return 0

    if args.cmd == "preflight":
        from ase import preflight
        from ase.clients import make_client

        cfg = config.load(root)
        factory = lambda key: make_client(cfg["models"][key], cfg, tokens.load_counter(root))
        problems = preflight.check(root, args.group, factory)
        print("\n".join(problems) if problems else "preflight passed")
        return 1 if problems else 0

    if args.cmd in ("write", "audit"):
        return _authoring(args, root)

    if args.cmd == "smoke-check":
        from ase import runner

        problems = runner.smoke_report(context.load(root), args.run_id)
        print("\n".join(problems) if problems else "smoke test passed (technical checks only)")
        return 1 if problems else 0

    if args.cmd == "check-model":
        from ase import grading, prompts
        from ase.clients import make_client

        cfg = config.load(root)
        client = make_client(cfg["models"][args.model], cfg, tokens.load_counter(root))
        reply = client.complete(
            "Reply with one JSON object and nothing else.",
            'Return {"sufficient": true, "query": "ping"}',
            cfg["limits"]["max_output_tokens"]["checker"],
            prompts.CHECKER_SCHEMA,
        )
        print(f"input {reply.input_tokens} output {reply.output_tokens} seconds {reply.latency_s:.2f} finish {reply.finish_reason}")
        readable = grading.parse_checker(reply.text) is not None
        counted = reply.input_tokens is not None and reply.output_tokens is not None
        print(f"format ok: {readable}; token counts present: {counted}; model reported: {reply.model_reported}")
        print(reply.text[:500])
        return 0 if readable and counted and reply.finish_reason not in ("length", "max_tokens") else 1

    if args.cmd == "run":
        from ase import runner, score

        if args.action == "status":
            manifest = runner.read_manifest(root, args.run_id)
            done = runner.load_calls(root, args.run_id)
            summary = {k: manifest.get(k) for k in ("run_id", "split", "group", "status", "stop", "dropped")}
            summary["rounds_complete"] = {name: score.complete_rounds(manifest, done, needed) for name, needed in score.NEEDS.items()}
            summary["rounds_total"] = len(questions.rounds(manifest["order"], manifest["round_size"]))
            print(json.dumps(summary, indent=2))
            return 0
        if args.action == "drop":
            if not args.model or not args.reason:
                raise ValueError("drop needs --model and --reason")
            runner.drop_model(root, args.run_id, args.model, args.reason)
            print(f"dropped {args.model}")
            return 0
        ctx = context.load(root)
        if args.action == "start":
            if not args.split or not args.group:
                raise ValueError("start needs --split and --group")
            clients = _clients(ctx, config.group_models(ctx.plan, args.group))
            runner.create(ctx, args.run_id, args.split, args.group, smoke=args.smoke)
        else:
            manifest = runner.read_manifest(root, args.run_id)
            clients = _clients(ctx, runner.active_models(manifest))
        manifest = runner.execute(ctx, args.run_id, clients, max_rounds=args.max_rounds, override_quota=args.override_quota_stop,
                                  max_minutes=args.max_minutes)
        print(f"{args.run_id}: {manifest['status']}")
        return 0 if manifest["status"] in ("complete", "paused") else 2

    if args.cmd in ("merge", "sync"):
        from ase import sync

        if args.cmd == "merge":
            summary = sync.merge(root, args.folders)
        else:
            summary = getattr(sync, args.action)(root, first=args.first)
        print(json.dumps({k: v for k, v in summary.items() if k != "sources"}, indent=2))
        if summary.get("second_heldout_runs"):
            print("warning: a second held-out run exists. Only the first one counts.", file=sys.stderr)
        if any(run["calls_made_twice"] for run in summary["runs"].values()):
            print("warning: some calls were made in two sessions. The earlier call was kept.", file=sys.stderr)
        return 0

    if args.cmd == "score":
        from ase import score

        frame = score.score_run(root, args.run_id, questions.load(root / questions.QUESTIONS_PATH))
        finished = frame[frame["has_main"] == 1]["question_id"].nunique()
        smoke = runner_manifest_is_smoke(root, args.run_id)
        table = score.SMOKE_TABLE_PATH if smoke else score.TABLE_PATH
        print(f"{len(frame)} rows, {finished} questions finished by every model, in {table}")
        return 0

    if args.cmd == "tune":
        from ase import tune

        if args.what == "retrieval":
            cfg = config.load(root)
            _, _, index = context.build_index(root, cfg, tokens.load_counter(root))
            recall = tune.retrieval_recall(questions.load(root / questions.QUESTIONS_PATH), index, args.k)
            print("search 1, share of answerable dev questions with all evidence in the top k, by category:")
            print(json.dumps(recall, indent=2))
            return 0
        if not args.run_id:
            raise ValueError("--run-id is needed")
        cfg = config.load(root)
        frame = _run_rows(root, args.run_id)
        if args.what == "latency":
            print(json.dumps(tune.latency(frame), indent=2))
            return 0
        best, net, triggered, pairs = tune.tau(frame)
        group = frame["group"].iloc[0]
        print(f'{group}: tau = "{best}" (net {net:+.0f}, second search on {triggered} of {pairs} model-question pairs)')
        print(f"put it in config/experiment.json under retrieval.tau.{group}")
        return 0

    if args.cmd == "budget":
        from ase import tune

        out = tune.budget(_run_rows(root, args.run_id, args.smoke), args.questions)
        print(json.dumps(out, indent=2))
        if any(v["usd_for_planned"] is None for v in out.values()):
            print("no total: set the prices in config/experiment.json and score the run again")
            return 1
        total = sum(v["usd_for_planned"] for v in out.values())
        print(f"list-price total for {args.questions} questions, steps measured so far: ${total:.2f}")
        return 0

    if args.cmd == "equivalence":
        from ase import equivalence, runner

        ctx = context.load(root)
        manifest = runner.read_manifest(root, args.run_id)
        summary = equivalence.run(ctx, args.run_id, _clients(ctx, runner.active_models(manifest)))
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd in ("freeze-b", "verify-b"):
        from ase import runner, stageb

        ctx = context.load(root)
        if args.cmd == "verify-b":
            ok, messages = stageb.verify(ctx)
            print("\n".join(messages))
            return 0 if ok else 1
        if (root / context.STAGE_B_PATH).exists() and (root / runner.LOCK_PATH).exists():
            raise ValueError("a held-out run has started: stage B cannot be rewritten")
        blocking = stageb.problems(ctx, args.with_local)
        if args.check or blocking:
            print("\n".join(blocking) if blocking else "nothing blocks the stage B freeze")
            return 1 if blocking else 0
        digests = {}
        for key, model in ctx.config["models"].items():
            if model["route"] == "ollama" and args.with_local and key in ctx.plan["groups"]["local"] and not args.skip_digests:
                digests[key] = _clients(ctx, [key])[key].digest()
                if not digests[key]:
                    raise ValueError(f"{key}: Ollama does not list {model['id']}: pull it first")
        record = stageb.write(ctx, args.pin_date, digests, runner.now(), args.with_local)
        print(f"stage B hash {record['stage_b_hash']}")
        return 0

    from ase import analysis, report, runner

    frame = _run_rows(root, args.run_id)
    cfg = config.load(root)
    if frame["split"].iloc[0] == "heldout":
        stage_b = files.read_json(root / context.STAGE_B_PATH)
        if set(frame["stage_b_hash"]) != {stage_b["stage_b_hash"]}:
            raise ValueError("these rows were not produced under the current stage B record")
        cfg = stage_b["config"]
        holder = files.read_json(root / runner.LOCK_PATH).get(frame["group"].iloc[0], {}).get("run_id")
        if holder != args.run_id:
            raise ValueError(f"the held-out run of this group is {holder}: {args.run_id} does not count")
    result = analysis.analyze(frame, config.load_plan(root), config.tau(cfg, frame["group"].iloc[0]))
    if (runner.run_dir(root, args.run_id) / "manifest.json").exists():
        conflicts = runner.read_manifest(root, args.run_id).get("sync", {}).get("conflicts", [])
        result["calls_made_twice"] = len(conflicts)
    files.write_json(root / "results" / f"analysis_{args.run_id}.json", result)
    files.write_text(root / "results" / f"report_{args.run_id}.md", report.render(result))
    print(f"results/report_{args.run_id}.md")
    return 0


def main(argv=None, root=None):
    args = build_parser().parse_args(argv)
    root = pathlib.Path(root or pathlib.Path(__file__).resolve().parent.parent)

    if args.cmd == "freeze-design":
        record = freeze.write(root, args.status)
        print(f"{record['status']} design hash {record['design_hash']}")
        return 0
    if args.cmd == "verify-design":
        ok, messages = freeze.verify(root)
        print("\n".join(messages))
        return 0 if ok else 1

    from ase.clients import ModelError
    from ase.runner import RunError

    try:
        return _dispatch(args, root)
    except (ValueError, FileNotFoundError, RunError, ModelError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

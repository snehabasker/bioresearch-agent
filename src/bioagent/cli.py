"""bioagent download | build | build-evalset | ask | evaluate"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from bioagent import data

REPO = Path(__file__).resolve().parents[2]
CASES = REPO / "eval" / "cases.jsonl"
DEV_CASES = REPO / "eval" / "dev_cases.jsonl"
RESULTS = REPO / "results"


def load_runtime():
    from bioagent.ddi import DDIGraph
    from bioagent.literature import Literature, load_scifact_corpus
    from bioagent.tools import Toolbox

    t0 = time.perf_counter()
    graph = DDIGraph.load(data.processed_dir())
    lit = Literature(load_scifact_corpus(data.raw_dir()), cache=data.processed_dir() / "scifact_minilm.npy")
    print(f"loaded graph + literature in {time.perf_counter() - t0:.0f}s", file=sys.stderr)
    return graph, Toolbox(graph, lit)


def make_agent(toolbox, revise: bool = True, judge: bool = True):
    from bioagent.agent import Agent
    from bioagent.llm import OllamaChat

    llm = OllamaChat()
    return Agent(llm, toolbox, revise=revise, judge=llm if judge else None), llm


def cmd_ask(args) -> None:
    _, toolbox = load_runtime()
    agent, _ = make_agent(toolbox, revise=not args.no_revise, judge=not args.no_judge)
    run = agent.run(args.question)
    for c in run.evidence.calls:
        print(f"[tool] {c.name}({json.dumps(c.args, ensure_ascii=False)})", file=sys.stderr)
    for i, d in enumerate(run.drafts):
        for f in d.failures:
            print(f"[check, draft {i + 1}] FAIL {f.target}: {f.reason}", file=sys.stderr)
    print(json.dumps(run.final, indent=2, ensure_ascii=False))
    if run.error:
        print(f"error: {run.error}", file=sys.stderr)


def cmd_evaluate(args) -> None:
    from bioagent.agent import PROMPT_VERSION
    from bioagent.evalset import read_cases
    from bioagent.evaluate import score_run, summarize

    cases = read_cases(Path(args.cases))
    if args.only:
        cases = [c for c in cases if c["id"] in set(args.only.split(","))]
    cases = cases[: args.limit] if args.limit else cases
    graph, toolbox = load_runtime()
    agent, llm = make_agent(toolbox, revise=True, judge=not args.no_judge)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    scored, traces = [], []
    for i, case in enumerate(cases, 1):
        run = agent.run(case["question"])
        s = score_run(case, run, graph)
        scored.append(s)
        traces.append({"id": case["id"], "question": case["question"], "gold": case["gold"],
                       "tool_calls": [{"name": c.name, "args": c.args} for c in run.evidence.calls],
                       "retrieved": sorted(run.evidence.papers),
                       "drafts": [{"answer": d.answer, "findings": [asdict(f) for f in d.findings]}
                                  for d in run.drafts], "error": run.error})
        first, final = s["first"], s["final"]
        print(f"{i:2}/{len(cases)} {case['id']} {case['kind']:13} tools={'ok' if final['tool_exact'] else 'X '} "
              f"first={'ok' if first['correct'] else 'X '} final={'ok' if final['correct'] else 'X '} "
              f"rounds={s['rounds']} {s['seconds']:.0f}s", flush=True)
    summary = summarize(scored)
    summary.update({"model": llm.name, "prompt_version": PROMPT_VERSION, "judge": not args.no_judge,
                    "tokens": llm.tokens, "cases": str(Path(args.cases).name)})
    (out_dir / "eval_report.json").write_text(json.dumps({"summary": summary, "questions": scored},
                                                         indent=2, ensure_ascii=False), encoding="utf-8")
    with open(out_dir / "traces.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for t in traces:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items()}, indent=2))


def cmd_build_evalset(args) -> None:
    from bioagent.ddi import DDIGraph
    from bioagent.evalset import build_cases, load_claims, read_cases, write_cases

    graph = DDIGraph.load(data.processed_dir())
    # test: SciFact dev claims (held out from biomed-rag's tuning), seed 7 -> eval/cases.jsonl
    # dev:  SciFact train claims, another seed -> eval/dev_cases.jsonl, the only set prompts are tuned on
    claims_split, seed, out = ("dev", 7, CASES) if args.split == "test" else ("train", 11, DEV_CASES)
    cases = build_cases(graph, load_claims(data.raw_dir(), claims_split), seed=args.seed or seed,
                        unknown_drugs=slice(0, 2) if args.split == "test" else slice(2, 4))
    if args.split == "dev":
        test_questions = {c["question"] for c in read_cases(CASES)} if CASES.exists() else set()
        overlap = [c["id"] for c in cases if c["question"] in test_questions]
        if overlap:
            raise SystemExit(f"dev set repeats test questions: {overlap}")
    args.out = args.out or str(out)
    write_cases(cases, Path(args.out))
    counts: dict[str, int] = {}
    for c in cases:
        counts[c["kind"]] = counts.get(c["kind"], 0) + 1
    print(f"wrote {len(cases)} cases to {args.out}: {counts}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="bioagent")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="fetch Decagon, SciFact, NCBI gene info into $BIOAGENT_DATA/raw")
    sub.add_parser("build", help="build the processed graph and name tables")
    b = sub.add_parser("build-evalset", help="generate eval questions with known answers")
    b.add_argument("--split", choices=["test", "dev"], default="test")
    b.add_argument("--seed", type=int, default=0, help="override the split's seed")
    b.add_argument("--out", default="")
    a = sub.add_parser("ask", help="answer one question")
    a.add_argument("question")
    a.add_argument("--no-revise", action="store_true")
    a.add_argument("--no-judge", action="store_true")
    e = sub.add_parser("evaluate", help="run the agent on the eval set and score it")
    e.add_argument("--cases", default=str(CASES))
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--only", default="", help="comma-separated case ids")
    e.add_argument("--no-judge", action="store_true")
    e.add_argument("--out", default=str(RESULTS))
    args = p.parse_args(argv)
    if args.cmd == "download":
        print(data.download())
    elif args.cmd == "build":
        print(json.dumps(data.build(), indent=2))
    elif args.cmd == "build-evalset":
        cmd_build_evalset(args)
    elif args.cmd == "ask":
        cmd_ask(args)
    elif args.cmd == "evaluate":
        cmd_evaluate(args)


if __name__ == "__main__":
    main()

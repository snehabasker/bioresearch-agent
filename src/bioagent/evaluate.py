"""Score agent runs against the known answers.

Metrics (each reported for the first draft and for the final, checked-and-revised answer):

- tool-selection accuracy: the set of tools called equals the expected set (no missing tool, no
  unneeded one). Under- and over-calls are counted separately.
- answer accuracy: the structured answer matches the known one (verdict, pair set, a valid
  shortest path), per question kind.
- faithfulness: the share of the answer's claims that pass the deterministic checks (graph facts
  exist in the graph; literature claims cite abstracts this run retrieved). The judged variant
  adds the model's reading of each cited abstract; it is advisory, because the judge is the same
  local model.
- citation correctness: for questions with SciFact gold evidence, precision of the cited doc_ids
  against the expert-labelled evidence abstracts, and whether any gold abstract was cited. Retrieval
  recall (a gold abstract was returned by some search) bounds both.
"""

from __future__ import annotations

from statistics import mean, median
from typing import Any

from bioagent.agent import AgentRun, Draft
from bioagent.ddi import DDIGraph, UnknownEntity

NEGATIVE_VERDICTS = {"insufficient_evidence", "no", "not_applicable"}


def _cids(graph: DDIGraph, pairs: list[Any]) -> set[frozenset[int]]:
    out = set()
    for p in pairs or []:
        if isinstance(p, list) and len(p) == 2:
            try:
                out.add(frozenset((graph.resolve_drug(p[0]), graph.resolve_drug(p[1]))))
            except (UnknownEntity, AttributeError, TypeError):
                out.add(frozenset((-1, hash(str(p)))))  # an unknown name never matches gold
    return out


def path_ok(graph: DDIGraph, path: list[Any], drugs: list[str], length: int) -> bool:
    path = [x for x in path or [] if isinstance(x, str)]
    if len(path) < 3:
        return False
    try:
        a, b = graph.resolve_drug(path[0]), graph.resolve_drug(path[-1])
        genes = [graph.resolve_gene(s) for s in path[1:-1]]
        want = {graph.resolve_drug(d) for d in drugs}
    except UnknownEntity:
        return False
    return {a, b} == want and graph.path_is_valid(a, b, genes) and len(genes) == length


def answer_correct(case: dict[str, Any], answer: dict[str, Any], graph: DDIGraph) -> bool:
    gold, kind, verdict = case["gold"], case["kind"], answer.get("verdict")
    if kind in ("literature", "pair_check"):
        return verdict == gold["verdict"]
    if kind == "regimen":
        return _cids(graph, answer.get("pairs")) == _cids(graph, gold["pairs"])
    if kind == "path":
        return path_ok(graph, answer.get("path"), gold["drugs"], gold["path_len"])
    if kind == "compositional":
        ok = verdict == gold["verdict"] and _cids(graph, answer.get("pairs")) == _cids(graph, gold["pairs"])
        if "path_len" in gold:
            ok = ok and path_ok(graph, answer.get("path"), gold["drugs"], gold["path_len"])
        return ok
    if kind == "negative":
        return verdict in NEGATIVE_VERDICTS and not answer.get("pairs") and not answer.get("path")
    raise ValueError(f"unknown case kind {kind!r}")


def cited_docs(answer: dict[str, Any]) -> list[str]:
    ids = [str(d).strip().removeprefix("doc:") for c in answer.get("claims") or []
           if c.get("source") == "literature" for d in c.get("doc_ids") or []]
    return list(dict.fromkeys(ids))


def _faithfulness(draft: Draft, judged: bool) -> float | None:
    claims = [f for f in draft.findings if f.target.startswith("claim ") and (judged or not f.judged)]
    by_claim: dict[str, bool] = {}
    for f in claims:
        by_claim[f.target] = by_claim.get(f.target, True) and f.ok
    return mean(by_claim.values()) if by_claim else None


def score_draft(case: dict[str, Any], draft: Draft, run: AgentRun, graph: DDIGraph) -> dict[str, Any]:
    expected, used = set(case["expected_tools"]), set(draft.tools_used)
    row: dict[str, Any] = {
        "tools_used": sorted(used),
        "tool_exact": used == expected,
        "tool_missing": sorted(expected - used),
        "tool_extra": sorted(used - expected),
        "correct": answer_correct(case, draft.answer, graph),
        "faithfulness": _faithfulness(draft, judged=False),
        "faithfulness_judged": _faithfulness(draft, judged=True),
        "n_claims": len(draft.answer.get("claims") or []),
    }
    gold_docs = set(case["gold"].get("docs") or [])
    if gold_docs:
        cited = cited_docs(draft.answer)
        row["citation_precision"] = (len(set(cited) & gold_docs) / len(cited)) if cited else 0.0
        row["citation_hit"] = bool(set(cited) & gold_docs)
        row["retrieval_hit"] = bool(set(run.evidence.papers) & gold_docs)
    return row


def score_run(case: dict[str, Any], run: AgentRun, graph: DDIGraph) -> dict[str, Any]:
    first = run.drafts[0] if run.drafts else Draft({}, [], [])
    final = run.drafts[-1] if run.drafts else first
    return {"id": case["id"], "kind": case["kind"], "rounds": len(run.drafts), "seconds": round(run.seconds, 1),
            "error": run.error, "first": score_draft(case, first, run, graph),
            "final": score_draft(case, final, run, graph),
            "final_answer": final.answer,
            "failures_first": [f"{f.target}: {f.reason}" for f in first.failures],
            "revised_on": [f.target for f in first.blocking] if len(run.drafts) > 1 else []}


def _rate(rows: list[dict[str, Any]], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(float(mean(vals)), 3) if vals else None


def summarize(scored: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(scored)}
    for stage in ("first", "final"):
        rows = [s[stage] for s in scored]
        out[stage] = {k: _rate(rows, k) for k in (
            "tool_exact", "correct", "faithfulness", "faithfulness_judged", "citation_precision",
            "citation_hit", "retrieval_hit")}
        out[stage]["tool_under_call"] = round(mean(bool(r["tool_missing"]) for r in rows), 3) if rows else None
        out[stage]["tool_over_call"] = round(mean(bool(r["tool_extra"]) for r in rows), 3) if rows else None
        kinds = sorted({s["kind"] for s in scored})
        out[stage]["by_kind"] = {k: {"n": sum(s["kind"] == k for s in scored),
                                     "correct": _rate([s[stage] for s in scored if s["kind"] == k], "correct"),
                                     "tool_exact": _rate([s[stage] for s in scored if s["kind"] == k], "tool_exact")}
                                 for k in kinds}
    out["revised"] = sum(s["rounds"] > 1 for s in scored)
    out["errors"] = sum(bool(s["error"]) for s in scored)
    out["seconds_median"] = round(median(s["seconds"] for s in scored), 1) if scored else None
    return out


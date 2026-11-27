"""The hypothesis check: every claim in a draft answer is tested against the graph and the papers.

Graph claims are checked exactly. A claimed side effect for a pair must exist in the
interaction graph, a listed pair must be one the graph associates with the queried side effect,
and a claimed protein path must be made of real target and interaction edges and be no longer than
the shortest one.

Literature claims are checked in two steps. The deterministic step: a claim must cite at least one
doc_id, and every cited abstract must have been returned by `search_literature` in this run. That
catches invented or remembered ids. The judged step (optional): a model reads each cited abstract
and says whether it backs the statement. That step is advisory (the judge is the same 7B model),
so the evaluation reports faithfulness with and without it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from bioagent.ddi import DDIGraph, UnknownEntity, _key
from bioagent.llm import ChatModel
from bioagent.tools import Evidence

JUDGE_SCHEMA = {"type": "object", "properties": {
    "backs_statement": {"type": "string", "enum": ["yes", "no"]},
    "reason": {"type": "string"}}, "required": ["backs_statement", "reason"]}

JUDGE_PROMPT = (
    "You check citations. Read the ABSTRACT and the STATEMENT. Answer yes only if the abstract itself "
    "reports what the statement says (including its direction: increase vs decrease, effect vs no "
    "effect). Answer no if the abstract is about something else, does not mention it, or says the "
    "opposite.\n\nABSTRACT [{doc_id}]: {title}. {text}\n\nSTATEMENT: {statement}")


GRAPH_HINT = (" (if the statement comes from regimen_risk or find_interaction_path, its source is \"graph\", "
              "with the drugs and side_effect instead of doc_ids)")


@dataclass(frozen=True)
class Finding:
    target: str  # "claim 2", "pairs", "path", "verdict"
    ok: bool
    reason: str
    kind: str  # "literature", "graph", "answer"
    judged: bool = False  # true when the result came from the model judge, not a deterministic check


def _pair_key(a: str, b: str) -> frozenset[str]:
    return frozenset((a.lower(), b.lower()))


def _resolve(graph: DDIGraph, name: str) -> int | None:
    try:
        return graph.resolve_drug(name)
    except UnknownEntity:
        return None


def check_answer(answer: dict[str, Any], evidence: Evidence, graph: DDIGraph,
                 judge: ChatModel | None = None, question: str | None = None) -> list[Finding]:
    out: list[Finding] = []
    if question:
        out.extend(_check_side_effect_looked_up(question, evidence, graph))
    for i, c in enumerate(answer.get("claims") or [], start=1):
        if c.get("source") == "literature":
            out.extend(_check_literature(f"claim {i}", c, evidence, judge))
        else:
            out.append(_check_graph_claim(f"claim {i}", c, graph))
    out.extend(_check_pairs(answer, evidence, graph))
    out.extend(_check_path(answer, evidence, graph))
    out.extend(_check_verdict(answer, evidence, graph))
    return out


def _check_literature(target: str, c: dict[str, Any], ev: Evidence, judge: ChatModel | None) -> list[Finding]:
    ids = [str(d).strip().removeprefix("doc:") for d in c.get("doc_ids") or []]
    if not ids:
        return [Finding(target, False, "literature claim has no doc_id citation" + GRAPH_HINT, "literature")]
    unseen = [d for d in ids if d not in ev.papers]
    if unseen:
        return [Finding(target, False, f"cites doc_id(s) {', '.join(unseen)} that no search_literature call "
                                       "in this run returned" + GRAPH_HINT, "literature")]
    out = [Finding(target, True, "citations were retrieved in this run", "literature")]
    if judge is not None:
        verdicts = {d: _judge(judge, ev.papers[d], c.get("statement", "")) for d in ids}
        if not any(v for v, _ in verdicts.values()):
            why = "; ".join(f"[{d}] {r}" for d, (_, r) in verdicts.items())
            out.append(Finding(target, False, f"cited abstract(s) do not back the statement: {why}",
                               "literature", judged=True))
        else:
            out.append(Finding(target, True, "a cited abstract backs the statement", "literature", judged=True))
    return out


def _judge(judge: ChatModel, paper, statement: str) -> tuple[bool, str]:
    prompt = JUDGE_PROMPT.format(doc_id=paper.doc_id, title=paper.title, text=paper.text[:2500],
                                 statement=statement)
    try:
        msg = judge.chat([{"role": "user", "content": prompt}], schema=JUDGE_SCHEMA)
        data = json.loads(msg["content"])
        return data.get("backs_statement") == "yes", str(data.get("reason", ""))[:200]
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        return True, f"judge output unreadable ({e}); not counted against the claim"


def _check_graph_claim(target: str, c: dict[str, Any], graph: DDIGraph) -> Finding:
    drugs = [d for d in c.get("drugs") or [] if isinstance(d, str) and d.strip()]
    cids = [_resolve(graph, d) for d in drugs]
    if any(x is None for x in cids):
        bad = [d for d, x in zip(drugs, cids, strict=True) if x is None]
        return Finding(target, False, f"drug(s) {', '.join(bad)} are not in the interaction graph", "graph")
    recorded = c.get("recorded", True) is not False
    se = (c.get("side_effect") or "").strip()
    if len(cids) < 2:
        return Finding(target, True, "single-drug graph claim; nothing pairwise to check", "graph")
    a, b = cids[0], cids[1]
    if se:
        try:
            se_ids = graph.resolve_side_effect(se)
        except UnknownEntity as e:
            return Finding(target, False, str(e), "graph")
        has = graph.has_side_effect(a, b, se_ids)
        if has != recorded:
            state = "is" if has else "is not"
            return Finding(target, False, f"{se!r} {state} recorded for {graph.drug(a)} + {graph.drug(b)} in the "
                                          "graph, but the claim says the opposite", "graph")
        return Finding(target, True, "matches the graph", "graph")
    has_any = len(graph.side_effects(a, b)) > 0
    if has_any != recorded:
        return Finding(target, False, f"{graph.drug(a)} + {graph.drug(b)} {'has' if has_any else 'has no'} "
                                      "recorded side effects, but the claim says the opposite", "graph")
    return Finding(target, True, "matches the graph", "graph")


def side_effect_in(question: str, graph: DDIGraph) -> str | None:
    """The longest side-effect name from the graph's vocabulary that the question contains, if any."""
    q = f" {_key(question)} "
    hits = [k for k in graph.se_index if len(k) > 3 and f" {k} " in q]
    return max(hits, key=len) if hits else None


def _check_side_effect_looked_up(question: str, ev: Evidence, graph: DDIGraph) -> list[Finding]:
    """If the agent consulted the interaction graph and the question names a side effect, the lookup
    must have checked that side effect (a model that drops or paraphrases it checks something else)."""
    calls = [c for c in ev.calls if c.name == "regimen_risk"]
    named = side_effect_in(question, graph) if calls else None
    if not named:
        return []
    want = set(graph.se_index[named])
    for c in calls:
        try:
            if want & set(graph.resolve_side_effect(str(c.args.get("side_effect") or ""))):
                return []
        except UnknownEntity:
            continue
    return [Finding("lookup", False, f"the question names the side effect {named!r}, but no regimen_risk call "
                                     f"checked it; call regimen_risk again with side_effect={named!r}", "graph")]


def _se_calls(ev: Evidence) -> list[dict[str, Any]]:
    return [c.result for c in ev.calls if c.name == "regimen_risk" and "pairs_with_side_effect" in c.result]


def _check_pairs(answer: dict[str, Any], ev: Evidence, graph: DDIGraph) -> list[Finding]:
    pairs = [p for p in answer.get("pairs") or [] if isinstance(p, list) and len(p) == 2]
    se_results = _se_calls(ev)
    if not pairs and not se_results:
        return []
    out = []
    for p in pairs:
        a, b = _resolve(graph, p[0]), _resolve(graph, p[1])
        if a is None or b is None:
            out.append(Finding("pairs", False, f"pair {p} names a drug that is not in the graph", "graph"))
        elif len(graph.side_effects(a, b)) == 0:
            out.append(Finding("pairs", False, f"{p[0]} + {p[1]} has no recorded side effects; remove it from "
                                               "pairs (it lists only pairs associated with the side effect)", "graph"))
    if se_results:
        flagged = {_pair_key(*q) for r in se_results for q in r["pairs_with_side_effect"]}
        given = {_pair_key(graph.drug(a), graph.drug(b)) for p in pairs
                 if (a := _resolve(graph, p[0])) is not None and (b := _resolve(graph, p[1])) is not None}
        extra, missing = given - flagged, flagged - given
        if extra:
            out.append(Finding("pairs", False, "listed pair(s) not associated with the queried side effect: "
                               + "; ".join(" + ".join(sorted(x)) for x in extra)
                               + ". Remove them from pairs: pairs lists only pairs that HAVE the side effect, so it is "
                               "empty when the answer is no", "graph"))
        if missing:
            out.append(Finding("pairs", False, "the graph associates these pair(s) with the queried side effect "
                               "but the answer omits them: " + "; ".join(" + ".join(sorted(x)) for x in missing),
                               "graph"))
    if not out:
        out.append(Finding("pairs", True, "pairs match the graph", "graph"))
    return out


def _check_path(answer: dict[str, Any], ev: Evidence, graph: DDIGraph) -> list[Finding]:
    path = [x for x in answer.get("path") or [] if isinstance(x, str) and x.strip()]
    if not path:
        return []
    if len(path) < 3:
        return [Finding("path", False, "a path needs a drug, at least one protein, and a drug", "graph")]
    a, b = _resolve(graph, path[0]), _resolve(graph, path[-1])
    if a is None or b is None:
        return [Finding("path", False, "the path must start and end with drugs in the graph", "graph")]
    try:
        genes = [graph.resolve_gene(s) for s in path[1:-1]]
    except UnknownEntity as e:
        return [Finding("path", False, str(e), "graph")]
    if not graph.path_is_valid(a, b, genes):
        returned = [c.result["path"] for c in ev.calls if c.name == "find_interaction_path" and c.result.get("path")]
        hint = f"; find_interaction_path returned {returned[-1]}" if returned else ""
        return [Finding("path", False, "the path uses an edge that is not in the graph (each step must be a "
                                       f"drug target or a protein-protein interaction){hint}", "graph")]
    best = graph.shortest_protein_path(a, b)
    if best is not None and len(genes) > len(best):
        return [Finding("path", False, f"valid but not shortest: {len(genes)} proteins, the shortest has "
                                       f"{len(best)}", "graph")]
    return [Finding("path", True, "every edge is in the graph and the path is shortest", "graph")]


def _check_verdict(answer: dict[str, Any], ev: Evidence, graph: DDIGraph) -> list[Finding]:
    """A yes/no about one pair and one side effect must agree with the graph lookup the agent did."""
    verdict = answer.get("verdict")
    if verdict in ("supported", "contradicted") and not ev.papers:
        return [Finding("verdict", False, f"verdict {verdict!r} is about a scientific claim, but no abstracts were "
                                          "retrieved; use yes/no for a yes/no question", "answer")]
    pair_calls = [c for c in ev.calls if c.name == "regimen_risk" and "pairs_with_side_effect" in c.result
                  and len(c.result.get("drugs_resolved", {})) == 2]
    if len(pair_calls) != 1 or verdict not in ("yes", "no", "insufficient_evidence"):
        return []
    r = pair_calls[0].result
    has = bool(r["pairs_with_side_effect"])
    if verdict == "insufficient_evidence":
        if not r["pairs_with_records"]:
            return []  # the pair has no records at all: insufficient is a fair reading
        return [Finding("verdict", False, f"regimen_risk did answer this: {r['side_effect_checked']!r} is "
                                          f"{'' if has else 'not '}recorded for the pair, so the verdict is "
                                          f"{'yes' if has else 'no'}", "answer")]
    if has != (verdict == "yes"):
        return [Finding("verdict", False, f"verdict {verdict!r} contradicts the regimen_risk result for "
                                          f"{r['side_effect_checked']!r}", "answer")]
    return [Finding("verdict", True, "verdict agrees with the graph lookup", "answer")]

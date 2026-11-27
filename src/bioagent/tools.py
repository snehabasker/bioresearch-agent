"""The agent's tools, their JSON schemas, and the evidence log the verifier reads.

Every call is recorded with its arguments and result. The verifier only accepts a literature
citation for an abstract that a `search_literature` call in the same run actually returned, so
the model cannot cite a document id it invented or remembered.

Tool descriptions are part of the prompt: changing one means bumping `agent.PROMPT_VERSION`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from bioagent.ddi import DDIGraph, UnknownEntity
from bioagent.literature import Literature, Paper

TOOL_SPECS: list[dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "search_literature",
        "description": (
            "Search a corpus of 5,183 biomedical research abstracts (PubMed, SciFact). Returns the most "
            "relevant abstracts with their doc_id, title and text. Use it for questions about what "
            "studies found, or whether a scientific claim is supported or contradicted. Cite results "
            "by doc_id."),
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "A focused natural-language search query or claim."},
            "k": {"type": "integer", "description": "How many abstracts to return (1-8, default 5)."},
        }, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "regimen_risk",
        "description": (
            "Look up recorded drug-drug interaction side effects for a set of drugs taken together "
            "(TWOSIDES / Decagon polypharmacy graph, 645 drugs, from FDA adverse event reports). For "
            "every pair of drugs it reports how many side effects are associated with the combination, "
            "its most distinctive ones (rare across other pairs), and, if side_effect is given, whether "
            "that pair is associated with it. Use it for questions about combining drugs, "
            "polypharmacy, or whether a combination is linked to an adverse event."),
        "parameters": {"type": "object", "properties": {
            "drugs": {"type": "array", "items": {"type": "string"}, "description": "Two or more drug names."},
            "side_effect": {"type": "string", "description": "Optional side effect to check, e.g. 'hypotension'."},
        }, "required": ["drugs"]}}},
    {"type": "function", "function": {
        "name": "find_interaction_path",
        "description": (
            "Find the shortest mechanistic route between two drugs in the protein network: drug A -> "
            "one of its protein targets -> interacting proteins -> a target of drug B. Returns the "
            "proteins on the path (gene symbols) and any targets the drugs share. Use it for questions "
            "about how or through which proteins two drugs could be linked."),
        "parameters": {"type": "object", "properties": {
            "drug_a": {"type": "string"}, "drug_b": {"type": "string"},
        }, "required": ["drug_a", "drug_b"]}}},
]

TOOL_NAMES = frozenset(t["function"]["name"] for t in TOOL_SPECS)


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    result: dict[str, Any]


@dataclass
class Evidence:
    """What the run's tools returned; the verifier checks claims against this."""
    papers: dict[str, Paper] = field(default_factory=dict)
    calls: list[ToolCall] = field(default_factory=list)

    @property
    def tools_used(self) -> list[str]:
        return list(dict.fromkeys(c.name for c in self.calls if c.name in TOOL_NAMES))


class Toolbox:
    def __init__(self, graph: DDIGraph, literature: Literature, max_side_effects: int = 12,
                 snippet_chars: int = 900):
        self.graph = graph
        self.literature = literature
        self.max_side_effects = max_side_effects
        self.snippet_chars = snippet_chars

    def run(self, name: str, args: dict[str, Any], evidence: Evidence) -> str:
        """Execute one tool call and return its JSON result. Errors become results the model can
        read and react to (an unknown drug name, a missing argument) instead of exceptions."""
        try:
            if name == "search_literature":
                result = self.search_literature(evidence=evidence, **_only(args, "query", "k"))
            elif name == "regimen_risk":
                result = self.regimen_risk(**_only(args, "drugs", "side_effect"))
            elif name == "find_interaction_path":
                result = self.find_interaction_path(**_only(args, "drug_a", "drug_b"))
            else:
                result = {"error": f"unknown tool {name!r}; available: {sorted(TOOL_NAMES)}"}
        except (TypeError, ValueError) as e:
            result = {"error": f"bad arguments for {name}: {e}"}
        evidence.calls.append(ToolCall(name, args, result))
        return json.dumps(result, ensure_ascii=False)

    # ---- tools -----------------------------------------------------------------------------------
    def search_literature(self, query: str, evidence: Evidence, k: int | str = 5) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        k = max(1, min(8, int(k)))
        papers = self.literature.search(query, k=k)
        for p in papers:
            evidence.papers[p.doc_id] = p
        return {"query": query, "results": [
            {"doc_id": p.doc_id, "title": p.title, "text": _clip(p.text, self.snippet_chars)} for p in papers]}

    def regimen_risk(self, drugs: list[str] | str, side_effect: str | None = None) -> dict[str, Any]:
        if isinstance(drugs, str):
            drugs = [d.strip() for d in drugs.split(",")]
        g = self.graph
        resolved: dict[str, int] = {}
        unknown = []
        for d in drugs:
            try:
                resolved[d] = g.resolve_drug(d)
            except UnknownEntity as e:
                unknown.append(str(e))
        se_ids, se_note = None, None
        if side_effect:
            try:
                se_ids = g.resolve_side_effect(side_effect)
            except UnknownEntity as e:
                se_note = str(e)
        cids = list(dict.fromkeys(resolved.values()))
        pairs, no_record = [], []
        for i, a in enumerate(cids):
            for b in cids[i + 1:]:
                ses = g.side_effects(a, b)
                if len(ses) == 0:
                    no_record.append([g.drug(a), g.drug(b)])
                    continue
                row: dict[str, Any] = {
                    "drug_a": g.drug(a), "drug_b": g.drug(b), "n_side_effects": int(len(ses)),
                    "most_distinctive": [g.se(x) for x in g.distinctive(a, b, self.max_side_effects)],
                }
                if se_ids is not None:
                    row["has_side_effect"] = g.has_side_effect(a, b, se_ids)
                pairs.append(row)
        pairs.sort(key=lambda r: -r["n_side_effects"])
        out: dict[str, Any] = {
            "drugs_resolved": {k: g.drug(v) for k, v in resolved.items()},
            "pairs_with_records": pairs,
            "pairs_without_records": no_record,
            "note": ("Associations from FDA adverse event reports (TWOSIDES); they are statistical signals, "
                     "not proof of causation. A pair without records means no association was reported, "
                     "not that the combination is safe."),
        }
        if side_effect:
            out["side_effect_checked"] = g.se(se_ids[0]) if se_ids else side_effect
            out["pairs_with_side_effect"] = [[r["drug_a"], r["drug_b"]] for r in pairs if r.get("has_side_effect")]
        if unknown or se_note:
            out["errors"] = unknown + ([se_note] if se_note else [])
        if len(cids) < 2:
            out["errors"] = out.get("errors", []) + ["need at least two known drugs to form a pair"]
        return out

    def find_interaction_path(self, drug_a: str, drug_b: str) -> dict[str, Any]:
        g = self.graph
        try:
            a, b = g.resolve_drug(drug_a), g.resolve_drug(drug_b)
        except UnknownEntity as e:
            return {"error": str(e)}
        out: dict[str, Any] = {"drug_a": g.drug(a), "drug_b": g.drug(b)}
        ta, tb = g.targets.get(a, frozenset()), g.targets.get(b, frozenset())
        out["n_targets"] = {g.drug(a): len(ta), g.drug(b): len(tb)}
        if not ta or not tb:
            out["path"] = None
            out["error"] = "no known protein targets for " + " and ".join(
                g.drug(x) for x, t in ((a, ta), (b, tb)) if not t)
            return out
        out["shared_targets"] = sorted(g.gene(x) for x in ta & tb)[:20]
        genes = g.shortest_protein_path(a, b)
        if genes is None:
            out["path"] = None
            out["error"] = "no route within 6 proteins"
            return out
        out["path"] = [g.drug(a)] + [g.gene(x) for x in genes] + [g.drug(b)]
        out["n_proteins_on_path"] = len(genes)
        out["note"] = ("Edges are known drug targets and protein-protein interactions; a short path is a "
                       "mechanistic hypothesis, not evidence of a clinical interaction.")
        return out


def _only(args: dict[str, Any], *names: str) -> dict[str, Any]:
    return {k: v for k, v in args.items() if k in names and v is not None}


def _clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n].rsplit(" ", 1)[0] + " ..."

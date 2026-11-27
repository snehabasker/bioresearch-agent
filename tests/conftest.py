from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from bioagent.ddi import DDIGraph
from bioagent.literature import Paper
from bioagent.tools import Toolbox

#   Aspirin(1) -- Omeprazole(2): nausea, hypotension     targets: Aspirin {PTGS2}, Omeprazole {ABCB1}
#   Aspirin(1) -- Simvastatin(3): nausea                           Simvastatin {PTGS2, HMGCR}
#   Omeprazole(2) -- Simvastatin(3): nausea, rhabdomyolysis        Lonelyzine {LONE1} (isolated)
#   Simvastatin(3) -- Notargetol(5): hypotension                   Notargetol: none
#   Lonelyzine(4): no recorded pairs
#   PPI: PTGS2 - HUB1 - ABCB1, HMGCR - ABCB1


def make_graph() -> DDIGraph:
    s = lambda *x: np.array(sorted(x), dtype=np.int16)  # noqa: E731
    return DDIGraph(
        drug_names={1: "Aspirin", 2: "Omeprazole", 3: "Simvastatin", 4: "Lonelyzine", 5: "Notargetol"},
        se_names={0: "nausea", 1: "hypotension", 2: "rhabdomyolysis"},
        gene_symbols={10: "PTGS2", 11: "HUB1", 20: "ABCB1", 30: "HMGCR", 40: "LONE1"},
        pair_se={(1, 2): s(0, 1), (1, 3): s(0), (2, 3): s(0, 2), (3, 5): s(1)},
        targets={1: frozenset({10}), 2: frozenset({20}), 3: frozenset({10, 30}), 4: frozenset({40})},
        ppi={10: frozenset({11}), 11: frozenset({10, 20}), 20: frozenset({11, 30}), 30: frozenset({20})},
    )


class FakeLiterature:
    def __init__(self, papers: list[Paper] | None = None):
        self.papers = papers or [
            Paper("101", "Aspirin and colorectal cancer", "Daily aspirin reduced colorectal cancer incidence.", 3.0),
            Paper("102", "Statins and LDL", "Statin therapy lowered LDL cholesterol.", 2.0),
            Paper("103", "Vitamin D and falls", "Vitamin D did not reduce falls in older adults.", 1.0),
        ]
        self.queries: list[str] = []

    def search(self, query: str, k: int = 5) -> list[Paper]:
        self.queries.append(query)
        words = set(query.lower().split())
        ranked = sorted(self.papers, key=lambda p: -len(words & set((p.title + " " + p.text).lower().split())))
        return ranked[:k]

    def get(self, doc_id):
        return next((p for p in self.papers if p.doc_id == doc_id), None)


class ScriptedLLM:
    """Plays back a fixed list of assistant messages; records what it was sent."""

    name = "scripted"

    def __init__(self, script: list[dict[str, Any]]):
        self.script = list(script)
        self.sent: list[dict[str, Any]] = []

    def chat(self, messages, tools=None, schema=None):
        self.sent.append({"messages": list(messages), "tools": tools, "schema": schema})
        if not self.script:
            raise AssertionError("ScriptedLLM ran out of messages")
        return self.script.pop(0)


def tool_call(name: str, **args) -> dict[str, Any]:
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}


def say(text: str = "ready") -> dict[str, Any]:
    return {"role": "assistant", "content": text, "tool_calls": []}


def answer(**fields) -> dict[str, Any]:
    base = {"verdict": "not_applicable", "answer": "", "pairs": [], "path": [], "claims": []}
    return {"role": "assistant", "content": json.dumps({**base, **fields}), "tool_calls": []}


@pytest.fixture
def graph() -> DDIGraph:
    return make_graph()


@pytest.fixture
def toolbox(graph) -> Toolbox:
    return Toolbox(graph, FakeLiterature())

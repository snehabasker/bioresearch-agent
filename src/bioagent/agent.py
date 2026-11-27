"""The agent: gather evidence with tools, draft a structured answer, check it, revise.

    question ─► tool loop ─► draft (JSON) ─► check against graph + papers ─┬─ all pass ─► answer
                   ▲                                                       │
                   └──────── failures fed back as a user message ◄─────────┘  (at most 2 revisions)

The draft is structured (verdict, pairs, path, claims with sources), so the check can test each
claim and the evaluation can score answers without a model in the loop. Each run keeps every
draft, which lets the evaluation compare the first draft with the revised answer on the same
questions (the ablation for the check-and-revise loop).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from bioagent.check import Finding, check_answer
from bioagent.llm import ChatModel, LLMError
from bioagent.tools import TOOL_SPECS, Evidence, Toolbox

PROMPT_VERSION = "2026-11-27.4"

SYSTEM = """You are a biomedical research assistant. You answer research questions using tools, never \
from memory.

Tools:
- search_literature: abstracts of research papers. Use it for what studies found, and to decide whether a \
scientific claim is supported or contradicted. Search with the claim itself.
- regimen_risk: recorded drug-drug interaction side effects (FDA adverse event reports). Use it for \
questions about taking drugs together. Pass every drug named in the question, and the side effect if one \
is named, copied exactly as the question writes it (e.g. "drug toxicity NOS", not "NOS").
- find_interaction_path: protein-network route between two drugs. Use it for how or through which \
proteins two drugs are connected.

Rules:
- Call only the tools the question needs. A question about a claim needs search_literature; a question \
about drug combinations needs regimen_risk; a question about proteins linking drugs needs \
find_interaction_path. Some questions need two tools.
- Every statement in your answer must come from a tool result. Cite abstracts by their doc_id.
- If the tools return nothing relevant, or a drug is unknown, say the evidence is insufficient. Do not guess.
When you have enough evidence, stop calling tools and say you are ready to answer."""

FINALIZE = """Now write your final answer as JSON with these fields:
- verdict: "supported" or "contradicted" (for a scientific claim); "yes" or "no" (for a yes/no question, \
including whether a side effect is recorded for a drug pair); "insufficient_evidence" if the tools did not \
give an answer; otherwise "not_applicable". If the question has two parts, the verdict is for the first.
- answer: two to four sentences answering the question.
- pairs: the drug pairs (each [drug, drug], names as the tool returned them) that your answer says are \
associated with the side effect asked about. Empty if no pair has it, or if the question is not about that.
- path: the protein route as [drug, protein, ..., drug] exactly as find_interaction_path returned it. \
Empty if the question is not about a route.
- claims: each factual statement in the answer. A statement from search_literature has source \
"literature" and the doc_ids of the abstracts that say it. A statement from regimen_risk or \
find_interaction_path has source "graph", with the drugs, the side_effect if any, and recorded=true/false \
(no doc_ids).
Use only what the tools returned."""

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["supported", "contradicted", "yes", "no",
                                               "insufficient_evidence", "not_applicable"]},
        "answer": {"type": "string"},
        "pairs": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
        "path": {"type": "array", "items": {"type": "string"}},
        "claims": {"type": "array", "items": {"type": "object", "properties": {
            "statement": {"type": "string"},
            "source": {"type": "string", "enum": ["literature", "graph"]},
            "doc_ids": {"type": "array", "items": {"type": "string"}},
            "drugs": {"type": "array", "items": {"type": "string"}},
            "side_effect": {"type": "string"},
            "recorded": {"type": "boolean"}},
            "required": ["statement", "source"]}},
    },
    "required": ["verdict", "answer", "pairs", "path", "claims"],
}

FALLBACK = {"verdict": "insufficient_evidence", "answer": "", "pairs": [], "path": [], "claims": []}


def feedback_message(failures: list[Finding]) -> str:
    lines = "\n".join(f"- {f.target}: {f.reason}" for f in failures)
    return ("Your draft answer failed these checks against the interaction graph and the retrieved papers:\n"
            f"{lines}\n\nRevise it. You may call tools again to gather evidence. Correct or remove any "
            "claim you cannot support with a tool result.")


def normalize_verdict(answer: dict[str, Any], evidence: Evidence) -> dict[str, Any]:
    """'supported' / 'contradicted' describe a scientific claim. Without any retrieved abstract they can
    only mean the yes/no of a graph question, which the small model often labels this way."""
    if not evidence.papers and answer.get("verdict") in ("supported", "contradicted"):
        return {**answer, "verdict": "yes" if answer["verdict"] == "supported" else "no"}
    return answer


@dataclass
class Draft:
    answer: dict[str, Any]
    findings: list[Finding]
    tools_used: list[str]

    @property
    def failures(self) -> list[Finding]:
        return [f for f in self.findings if not f.ok]

    @property
    def blocking(self) -> list[Finding]:
        """Failures that trigger a revision: the deterministic ones. The judge's are advisory (on the dev
        set, revisions it triggered flipped correct verdicts: a drug named by its code in the abstract)."""
        return [f for f in self.failures if not f.judged]


@dataclass
class AgentRun:
    question: str
    drafts: list[Draft] = field(default_factory=list)
    evidence: Evidence = field(default_factory=Evidence)
    seconds: float = 0.0
    error: str | None = None

    @property
    def final(self) -> dict[str, Any]:
        return self.drafts[-1].answer if self.drafts else dict(FALLBACK)


class Agent:
    def __init__(self, llm: ChatModel, toolbox: Toolbox, max_steps: int = 6, max_revisions: int = 2,
                 judge: ChatModel | None = None, revise: bool = True):
        self.llm = llm
        self.toolbox = toolbox
        self.max_steps = max_steps
        self.max_revisions = max_revisions if revise else 0
        self.judge = judge

    def run(self, question: str) -> AgentRun:
        t0 = time.perf_counter()
        run = AgentRun(question)
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM},
                                          {"role": "user", "content": question}]
        try:
            for _ in range(self.max_revisions + 1):
                self._tool_loop(messages, run.evidence)
                answer = self._draft(messages)
                answer = normalize_verdict(answer, run.evidence)
                findings = check_answer(answer, run.evidence, self.toolbox.graph, judge=self.judge,
                                        question=question)
                draft = Draft(answer, findings, run.evidence.tools_used)
                run.drafts.append(draft)
                if not draft.blocking:
                    break
                messages.append({"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)})
                messages.append({"role": "user", "content": feedback_message(draft.blocking)})
        except LLMError as e:
            run.error = str(e)
        run.seconds = time.perf_counter() - t0
        return run

    def _tool_loop(self, messages: list[dict[str, Any]], evidence: Evidence) -> None:
        for _ in range(self.max_steps):
            msg = self.llm.chat(messages, tools=TOOL_SPECS)
            messages.append(msg)
            if not msg.get("tool_calls"):
                return
            for call in msg["tool_calls"]:
                fn = call["function"]
                args = fn.get("arguments") if isinstance(fn.get("arguments"), dict) else {}
                result = self.toolbox.run(fn.get("name", ""), args, evidence)
                messages.append({"role": "tool", "tool_name": fn.get("name", ""), "content": result})

    def _draft(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        convo = messages + [{"role": "user", "content": FINALIZE}]
        for _ in range(2):
            msg = self.llm.chat(convo, schema=ANSWER_SCHEMA)
            try:
                data = json.loads(msg["content"])
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                return {**FALLBACK, **data}
        return dict(FALLBACK, answer="(the model did not return a valid structured answer)")

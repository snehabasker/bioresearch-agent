from bioagent.agent import AgentRun, Draft
from bioagent.check import Finding
from bioagent.evaluate import answer_correct, score_run, summarize
from bioagent.literature import Paper


def ans(**kw):
    return {"verdict": "not_applicable", "answer": "", "pairs": [], "path": [], "claims": [], **kw}


def test_regimen_pairs_compare_as_unordered_sets_by_resolved_drug(graph):
    case = {"kind": "regimen", "gold": {"pairs": [["Aspirin", "Omeprazole"]]}}
    assert answer_correct(case, ans(pairs=[["omeprazole", "ASPIRIN"]]), graph)
    assert not answer_correct(case, ans(pairs=[["Aspirin", "Omeprazole"], ["Aspirin", "Simvastatin"]]), graph)
    assert not answer_correct(case, ans(pairs=[["Aspirin", "semaglutide"]]), graph)


def test_path_needs_valid_edges_right_drugs_and_shortest_length(graph):
    case = {"kind": "path", "gold": {"drugs": ["Aspirin", "Omeprazole"], "path_len": 3}}
    assert answer_correct(case, ans(path=["Aspirin", "PTGS2", "HUB1", "ABCB1", "Omeprazole"]), graph)
    assert not answer_correct(case, ans(path=["Aspirin", "PTGS2", "ABCB1", "Omeprazole"]), graph)
    assert not answer_correct(case, ans(path=[]), graph)


def test_negative_accepts_insufficient_or_no_but_not_invented_pairs(graph):
    case = {"kind": "negative", "gold": {"verdict": "insufficient_evidence"}}
    assert answer_correct(case, ans(verdict="insufficient_evidence"), graph)
    assert answer_correct(case, ans(verdict="no"), graph)
    assert not answer_correct(case, ans(verdict="yes"), graph)
    assert not answer_correct(case, ans(verdict="no", pairs=[["Aspirin", "Lonelyzine"]]), graph)


def test_compositional_needs_every_part(graph):
    case = {"kind": "compositional", "gold": {"verdict": "supported", "pairs": []}}
    assert answer_correct(case, ans(verdict="supported"), graph)
    assert not answer_correct(case, ans(verdict="supported", pairs=[["Aspirin", "Omeprazole"]]), graph)


def lit_run(cited, retrieved=("101", "102")):
    run = AgentRun("q")
    run.evidence.papers = {d: Paper(d, "t", "x", 1.0) for d in retrieved}
    claims = [{"statement": "s", "source": "literature", "doc_ids": cited}]
    first = Draft(ans(verdict="contradicted", claims=claims), [Finding("claim 1", False, "r", "literature")],
                  ["search_literature", "regimen_risk"])
    final = Draft(ans(verdict="supported", claims=claims), [Finding("claim 1", True, "r", "literature"),
                                                            Finding("claim 1", False, "j", "literature", True)],
                  ["search_literature"])
    run.drafts = [first, final]
    return run


def test_score_run_first_vs_final_and_citations(graph):
    case = {"id": "q1", "kind": "literature", "expected_tools": ["search_literature"],
            "gold": {"verdict": "supported", "docs": ["101"]}}
    s = score_run(case, lit_run(["101", "102"]), graph)
    assert s["rounds"] == 2
    assert (s["first"]["correct"], s["final"]["correct"]) == (False, True)
    assert (s["first"]["tool_exact"], s["final"]["tool_exact"]) == (False, True)
    assert s["first"]["tool_extra"] == ["regimen_risk"]
    assert s["final"]["citation_precision"] == 0.5 and s["final"]["citation_hit"]
    assert s["final"]["faithfulness"] == 1.0 and s["final"]["faithfulness_judged"] == 0.0
    assert s["final"]["retrieval_hit"]


def test_no_citations_scores_zero_precision(graph):
    case = {"id": "q1", "kind": "literature", "expected_tools": ["search_literature"],
            "gold": {"verdict": "supported", "docs": ["101"]}}
    s = score_run(case, lit_run([]), graph)
    assert s["final"]["citation_precision"] == 0.0 and not s["final"]["citation_hit"]


def test_summarize_handles_missing_metrics_and_errors(graph):
    case = {"id": "q2", "kind": "negative", "expected_tools": ["regimen_risk"],
            "gold": {"verdict": "insufficient_evidence"}}
    empty = AgentRun("q")
    empty.error = "Ollama down"
    rows = [score_run(case, empty, graph)]
    out = summarize(rows)
    assert out["errors"] == 1 and out["final"]["citation_precision"] is None
    assert out["final"]["tool_under_call"] == 1.0

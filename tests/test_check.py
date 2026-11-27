import json

from bioagent.check import check_answer
from bioagent.tools import Evidence

from .conftest import ScriptedLLM


def evidence_with_search(toolbox, query="aspirin colorectal cancer"):
    ev = Evidence()
    toolbox.run("search_literature", {"query": query, "k": 1}, ev)
    return ev


def base(**kw):
    return {"verdict": "not_applicable", "answer": "", "pairs": [], "path": [], "claims": [], **kw}


def failures(findings):
    return [f for f in findings if not f.ok]


def test_literature_claim_must_cite_a_retrieved_doc(toolbox, graph):
    ev = evidence_with_search(toolbox)
    ok = base(claims=[{"statement": "aspirin reduced colorectal cancer", "source": "literature", "doc_ids": ["101"]}])
    assert not failures(check_answer(ok, ev, graph))
    invented = base(claims=[{"statement": "x", "source": "literature", "doc_ids": ["999"]}])
    [f] = failures(check_answer(invented, ev, graph))
    assert "999" in f.reason
    uncited = base(claims=[{"statement": "x", "source": "literature", "doc_ids": []}])
    assert "no doc_id" in failures(check_answer(uncited, ev, graph))[0].reason


def test_doc_prefix_is_accepted(toolbox, graph):
    ev = evidence_with_search(toolbox)
    a = base(claims=[{"statement": "s", "source": "literature", "doc_ids": ["doc:101"]}])
    assert not failures(check_answer(a, ev, graph))


def test_judge_rejects_unsupported_statement(toolbox, graph):
    ev = evidence_with_search(toolbox)
    judge = ScriptedLLM([{"role": "assistant", "tool_calls": [],
                          "content": json.dumps({"backs_statement": "no", "reason": "opposite direction"})}])
    a = base(claims=[{"statement": "aspirin increased cancer", "source": "literature", "doc_ids": ["101"]}])
    [f] = failures(check_answer(a, ev, graph, judge=judge))
    assert f.judged and "opposite direction" in f.reason


def test_unreadable_judge_output_does_not_fail_the_claim(toolbox, graph):
    ev = evidence_with_search(toolbox)
    judge = ScriptedLLM([{"role": "assistant", "tool_calls": [], "content": "not json"}])
    a = base(claims=[{"statement": "s", "source": "literature", "doc_ids": ["101"]}])
    assert not failures(check_answer(a, ev, graph, judge=judge))


def test_graph_claims_checked_both_ways(graph):
    ev = Evidence()
    true_pos = {"statement": "s", "source": "graph", "drugs": ["Aspirin", "Omeprazole"], "side_effect": "hypotension"}
    false_pos = {"statement": "s", "source": "graph", "drugs": ["Aspirin", "Simvastatin"], "side_effect": "hypotension"}
    true_neg = {**false_pos, "recorded": False}
    no_record = {"statement": "s", "source": "graph", "drugs": ["Aspirin", "Lonelyzine"], "recorded": False}
    unknown = {"statement": "s", "source": "graph", "drugs": ["Aspirin", "semaglutide"]}
    found = check_answer(base(claims=[true_pos, false_pos, true_neg, no_record, unknown]), ev, graph)
    assert [f.ok for f in found] == [True, False, True, True, False]


def test_pairs_must_match_the_side_effect_lookup(toolbox, graph):
    ev = Evidence()
    toolbox.run("regimen_risk", {"drugs": ["Aspirin", "Omeprazole", "Simvastatin"], "side_effect": "hypotension"}, ev)
    assert not failures(check_answer(base(pairs=[["Omeprazole", "Aspirin"]]), ev, graph))
    extra = failures(check_answer(base(pairs=[["Aspirin", "Omeprazole"], ["Aspirin", "Simvastatin"]]), ev, graph))
    assert any("not associated" in f.reason and "Remove them" in f.reason for f in extra)
    missing = failures(check_answer(base(pairs=[]), ev, graph))
    assert any("omits" in f.reason for f in missing)


def test_path_must_be_real_and_shortest(graph):
    ev = Evidence()
    good = base(path=["Aspirin", "PTGS2", "HUB1", "ABCB1", "Omeprazole"])
    assert not failures(check_answer(good, ev, graph))
    fake = base(path=["Aspirin", "PTGS2", "ABCB1", "Omeprazole"])
    assert "edge that is not in the graph" in failures(check_answer(fake, ev, graph))[0].reason
    unknown_gene = base(path=["Aspirin", "MADEUP1", "Omeprazole"])
    assert failures(check_answer(unknown_gene, ev, graph))


def test_longer_than_shortest_path_fails(graph):
    # valid edges, but Simvastatin also targets HMGCR, which interacts with ABCB1 directly
    detour = base(path=["Simvastatin", "PTGS2", "HUB1", "ABCB1", "Omeprazole"])
    shortest = graph.shortest_protein_path(3, 2)
    assert len(shortest) == 2  # HMGCR - ABCB1
    [f] = failures(check_answer(detour, Evidence(), graph))
    assert "not shortest" in f.reason


def test_yes_no_verdict_must_agree_with_lookup(toolbox, graph):
    ev = Evidence()
    toolbox.run("regimen_risk", {"drugs": ["Aspirin", "Simvastatin"], "side_effect": "hypotension"}, ev)
    [f] = failures(check_answer(base(verdict="yes", pairs=[]), ev, graph))
    assert f.target == "verdict"
    assert not failures(check_answer(base(verdict="no"), ev, graph))


def test_path_failure_names_the_path_the_tool_returned(toolbox, graph):
    ev = Evidence()
    toolbox.run("find_interaction_path", {"drug_a": "Aspirin", "drug_b": "Omeprazole"}, ev)
    [f] = failures(check_answer(base(path=["Aspirin", "PTGS2", "ABCB1", "Omeprazole"]), ev, graph))
    assert "'HUB1'" in f.reason


def test_mislabelled_graph_claim_gets_a_hint(graph):
    a = base(claims=[{"statement": "s", "source": "literature", "doc_ids": ["TWOSIDES"]}])
    [f] = failures(check_answer(a, Evidence(), graph))
    assert 'source is "graph"' in f.reason


def test_claim_verdict_without_any_retrieval_fails(graph):
    [f] = failures(check_answer(base(verdict="supported"), Evidence(), graph))
    assert f.target == "verdict" and "yes/no" in f.reason


def test_insufficient_verdict_after_a_definite_lookup_fails(toolbox, graph):
    ev = Evidence()
    toolbox.run("regimen_risk", {"drugs": ["Aspirin", "Simvastatin"], "side_effect": "hypotension"}, ev)
    [f] = failures(check_answer(base(verdict="insufficient_evidence"), ev, graph))
    assert "the verdict is no" in f.reason
    ev = Evidence()  # a pair with no records at all: insufficient is accepted
    toolbox.run("regimen_risk", {"drugs": ["Aspirin", "Lonelyzine"], "side_effect": "hypotension"}, ev)
    assert not failures(check_answer(base(verdict="insufficient_evidence"), ev, graph))


def test_lookup_that_skips_the_named_side_effect_fails(toolbox, graph):
    q = "A patient takes Aspirin and Omeprazole. Which combinations are associated with hypotension?"
    ev = Evidence()
    toolbox.run("regimen_risk", {"drugs": ["Aspirin", "Omeprazole"]}, ev)  # side_effect dropped
    [f] = failures(check_answer(base(), ev, graph, question=q))
    assert f.target == "lookup" and "'hypotension'" in f.reason
    toolbox.run("regimen_risk", {"drugs": ["Aspirin", "Omeprazole"], "side_effect": "Hypotension"}, ev)
    assert not [f for f in failures(check_answer(base(pairs=[["Aspirin", "Omeprazole"]]), ev, graph, question=q))]


def test_side_effect_words_in_a_literature_question_need_no_lookup(graph):
    q = "Is the claim 'nausea is reduced by ginger' supported?"
    assert not failures(check_answer(base(), Evidence(), graph, question=q))


def test_pair_without_records_feedback_says_remove(graph):
    [f] = failures(check_answer(base(pairs=[["Aspirin", "Lonelyzine"]]), Evidence(), graph))
    assert "remove it from pairs" in f.reason

import json

from bioagent.tools import Evidence


def run(toolbox, name, **args):
    ev = Evidence()
    return json.loads(toolbox.run(name, args, ev)), ev


def test_regimen_risk_flags_pairs_with_the_side_effect(toolbox):
    r, ev = run(toolbox, "regimen_risk", drugs=["Aspirin", "Omeprazole", "Simvastatin"], side_effect="hypotension")
    assert r["pairs_with_side_effect"] == [["Aspirin", "Omeprazole"]]
    assert {(p["drug_a"], p["drug_b"]) for p in r["pairs_with_records"]} == {
        ("Aspirin", "Omeprazole"), ("Aspirin", "Simvastatin"), ("Omeprazole", "Simvastatin")}
    assert ev.tools_used == ["regimen_risk"]


def test_regimen_risk_reports_unknown_drug_instead_of_failing(toolbox):
    r, _ = run(toolbox, "regimen_risk", drugs=["semaglutide", "Aspirin"], side_effect="nausea")
    assert any("semaglutide" in e for e in r["errors"])
    assert r["pairs_with_records"] == [] and r["pairs_with_side_effect"] == []


def test_regimen_risk_lists_pairs_without_records(toolbox):
    r, _ = run(toolbox, "regimen_risk", drugs=["Aspirin", "Lonelyzine"])
    assert r["pairs_without_records"] == [["Aspirin", "Lonelyzine"]]
    assert "not that the combination is safe" in r["note"]


def test_regimen_risk_accepts_comma_string(toolbox):
    r, _ = run(toolbox, "regimen_risk", drugs="Aspirin, Omeprazole")
    assert len(r["pairs_with_records"]) == 1


def test_search_records_papers_as_evidence(toolbox):
    r, ev = run(toolbox, "search_literature", query="aspirin colorectal cancer", k=2)
    assert r["results"][0]["doc_id"] == "101"
    assert set(ev.papers) == {p["doc_id"] for p in r["results"]}


def test_search_rejects_empty_query(toolbox):
    r, ev = run(toolbox, "search_literature", query="  ")
    assert "error" in r and not ev.papers


def test_path_tool_returns_named_route(toolbox):
    r, _ = run(toolbox, "find_interaction_path", drug_a="Aspirin", drug_b="Omeprazole")
    assert r["path"] == ["Aspirin", "PTGS2", "HUB1", "ABCB1", "Omeprazole"]
    assert r["n_proteins_on_path"] == 3


def test_path_tool_explains_missing_targets(toolbox):
    r, _ = run(toolbox, "find_interaction_path", drug_a="Aspirin", drug_b="Notargetol")
    assert r["path"] is None and "Notargetol" in r["error"]


def test_unknown_tool_and_bad_arguments_become_results(toolbox):
    r, ev = run(toolbox, "delete_database")
    assert "unknown tool" in r["error"]
    assert ev.tools_used == []  # an invented tool is not counted as a tool selection
    r, _ = run(toolbox, "find_interaction_path", drug_a="Aspirin")
    assert "bad arguments" in r["error"]

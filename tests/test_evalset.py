import json
from pathlib import Path

from bioagent.evalset import load_claims, read_cases
from bioagent.tools import TOOL_NAMES

CASES = Path(__file__).resolve().parents[1] / "eval" / "cases.jsonl"


def test_load_claims_keeps_single_label_claims_only(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    rows = [
        {"id": 1, "claim": "A", "evidence": {"11": [{"sentences": [0], "label": "SUPPORT"}]}},
        {"id": 2, "claim": "B", "evidence": {"12": [{"label": "SUPPORT"}], "13": [{"label": "CONTRADICT"}]}},
        {"id": 3, "claim": "C", "evidence": {}},
    ]
    (d / "claims_dev.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    assert load_claims(tmp_path) == [{"id": 1, "claim": "A", "label": "SUPPORT", "docs": ["11"]}]


def test_committed_eval_set_is_well_formed():
    cases = read_cases(CASES)
    assert len(cases) == 50
    assert len({c["id"] for c in cases}) == 50 and len({c["question"] for c in cases}) == 50
    counts = {}
    for c in cases:
        counts[c["kind"]] = counts.get(c["kind"], 0) + 1
        assert set(c["expected_tools"]) <= TOOL_NAMES and c["expected_tools"]
        g = c["gold"]
        if c["kind"] in ("literature", "pair_check", "negative"):
            assert g["verdict"] in ("supported", "contradicted", "yes", "no", "insufficient_evidence")
        if "docs" in g:
            assert g["docs"] and "search_literature" in c["expected_tools"]
        if "path_len" in g:
            assert len(g["example_path"]) == g["path_len"] + 2
    assert counts == {"literature": 14, "pair_check": 8, "regimen": 8, "path": 8, "compositional": 7,
                      "negative": 5}
    # balanced known answers, so a constant verdict cannot score well
    lit = [c["gold"]["verdict"] for c in cases if c["kind"] == "literature"]
    assert lit.count("supported") == lit.count("contradicted") == 7
    yes_no = [c["gold"]["verdict"] for c in cases if c["kind"] == "pair_check"]
    assert yes_no.count("yes") == yes_no.count("no") == 4
